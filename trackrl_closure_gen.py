# trackrl

"""Generate RL tracks with integrated closure heuristics."""

import os
import copy
import time
import argparse
import traceback
from pathlib import Path
from functools import partial
from contextlib import ExitStack

import numpy as np

import generation_rollout
from track.track_io import *
from generation_cli import *
from generation_log import *
from generation_bridge import *
from model_checkpoints import *
from generation_rollout import *
from generation_reports import *
from generation_scheduler import *
from generation_run import run_generation

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_NAME = "RLClosureGen2"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "models" / MODEL_NAME / "training_runs"
SHOTS_DIR = PROJECT_ROOT / "shots"
DEFAULT_PARK_PATH = PROJECT_ROOT / "scenarios" / "My new scenario-money.park"
WORKER_STATE = {}

TARGET_FIELDS = CLOSURE_TARGET_FIELDS
BACKTRACK_PHASE_FIELDS = CLOSURE_BACKTRACK_PHASE_FIELDS
ATTEMPT_FIELDS = CLOSURE_ATTEMPT_FIELDS
SUMMARY_FIELDS = CLOSURE_SUMMARY_FIELDS
TERMINAL_REASON_NAMES = CLOSURE_TERMINAL_REASON_NAMES
value_row = closure_value_row
failed_attempt_counts = closure_failed_attempt_counts
failure_counts_for_rows = closure_failure_counts_for_rows
generation_postfix = closure_generation_postfix
failure_stats_rows = closure_failure_stats_rows
write_generation_failure_stats = write_closure_failure_stats
write_summary = write_closure_summary
load_bridge_track = load_completed_bridge_track

read_progress_rows_with_reward = progress_rows_with_reward
select_best_checkpoint_in_latest_run = find_best_reward_checkpoint_in_latest_run

def generation_config_for_model(model_name=MODEL_NAME):
    from env_config import trackrl_closure_generation_env_config

    assert model_name == MODEL_NAME, model_name
    return dict(trackrl_closure_generation_env_config)

def generation_config():
    return generation_config_for_model(MODEL_NAME)

def default_runs_dir_for_model(model_name):
    assert model_name == MODEL_NAME, model_name
    return PROJECT_ROOT / "models" / model_name / "training_runs"

def default_output_dir(checkpoint_path, model_name=MODEL_NAME):
    generation_config = generation_config_for_model(model_name)
    return checkpoint_output_dir(SHOTS_DIR, checkpoint_path, generation_config, model_name)

def progress_rows_with_reward(progress_csv, reward_metric):
    return read_progress_rows_with_reward(progress_csv, reward_metric, default_iteration=-1, require_finite_reward=False)

def find_best_reward_checkpoint_in_latest_run(runs_dir, reward_metric="env_runners/episode_return_mean", model_name=MODEL_NAME):
    return select_best_checkpoint_in_latest_run(
        runs_dir,
        reward_metric=reward_metric,
        run_label=model_name,
        use_training_iteration_tiebreaker=True,
        default_iteration=-1,
        require_finite_reward=False
    )

def target_ranges(model_name=MODEL_NAME):
    ranges = generation_config_for_model(model_name).get("target_ranges") or {}
    if not ranges:
        raise ValueError(f"{model_name} generation environment config has no target_ranges")
    return ranges

def target_at_position(position, model_name=MODEL_NAME):
    targets = {}
    for name, bounds in target_ranges(model_name).items():
        lo, hi = bounds
        value = lo + float(position) * (hi - lo)
        targets[name] = int(round(value))
    return targets

def save_generated_track(env, track_template, track_dir, track_name, rl_generation_time_s, model_name=MODEL_NAME, stage_for_generation=False):
    track = copy.copy(track_template)
    track.elements = list(env.track_elements_inv)
    track.name = "X"
    track.num_backtracks = env.num_backtracks
    track.backtrack_units_removed = env.backtrack_units_removed
    track.rl_generation_time_s = float(rl_generation_time_s)
    track.completion_time_s = None
    track.num_pieces_gen = len(track.elements)
    track.rltg6_generated = True
    track.rltg7_generated = True
    track.closed_by_policy = not env.astar_assisted
    track.closed_with_astar = bool(env.astar_assisted)
    if hasattr(env, "targets"):
        track.targets = dict(env.targets)
    if hasattr(env, "cur_values"):
        track.cur_values = dict(env.cur_values)

    if not track.add_entrance_exit(list(env.col_datas[-1].points.values())):
        return ""
    track.reached_station = True
    track.rltg6_completed = True
    track.rltg7_completed = True

    os.makedirs(track_dir, exist_ok=True)
    path = save_track(track, track_dir=track_dir, name=track_name, stage_for_generation=stage_for_generation)
    return path

def random_valid_action(env, observation, rng):
    masks = observation["action_mask"]
    valid_modes = np.flatnonzero(masks["mode"])
    assert len(valid_modes), "Random closure policy has no valid modes"
    mode = int(rng.choice(valid_modes))
    if mode == env.MODE_IDS["backtrack"]:
        piece = 0
    else:
        mask_name = (
            "track_piece_towards_station"
            if mode == env.MODE_IDS.get("build_towards_station")
            else "track_type")
        valid_pieces = np.flatnonzero(masks[mask_name])
        assert len(valid_pieces), f"Random closure mode {mode} has no valid pieces"
        piece = int(rng.choice(valid_pieces))
    return {"mode": mode, "track_type": piece}

run_random_episode = partial(generation_rollout.run_random_episode, select_action=random_valid_action, progress_desc="Random closure steps")
run_episode = partial(generation_rollout.run_episode, random_episode=run_random_episode)

def generate_for_track_ids(algo, env, track_template, preset_name, targets, track_ids, ckpt_id, track_dir, explore, correlate_targets=False, model_name=MODEL_NAME, random_actions=False, seed=0, attempt_log=None):
    rows = []
    for track_num in track_ids:
        generation_start = time.perf_counter()
        episode_seed = random_episode_seed(seed, preset_name, track_num) if random_actions else None
        reward, terminated, truncated, info = run_episode(algo, env, targets, explore, seed=episode_seed, correlate_targets=correlate_targets)
        rl_generation_time_s = time.perf_counter() - generation_start
        track_name = f"{ckpt_id}-{preset_name}-track{track_num}"
        closed = bool(env.reached_station and info.get("closed", 0.0) >= 0.5)
        closed_by_policy = bool(closed and info.get("closed_by_policy", 0.0) >= 0.5)
        closed_with_astar = bool(closed and info.get("closed_with_astar", 0.0) >= 0.5)
        track_path = ""
        num_backtracks = int(env.num_backtracks)
        failure_reason = ""
        failed_not_closed = 0
        if closed:
            try:
                track_path = save_generated_track(env, track_template, track_dir, track_name, rl_generation_time_s, model_name, stage_for_generation=attempt_log is not None)
            except Exception:
                failure_reason = "save_exception"
                print(f"Error saving closed {track_name}:", traceback.format_exc())
            if not track_path and not failure_reason:
                failure_reason = "save_failed"
        else:
            failure_reason = f"not_closed_{terminal_reason_name(env, info)}"
            failed_not_closed = 1

        row = attempt_row(
            preset_name, track_num, reward, terminated, truncated, info,
            action_selection="random" if random_actions else "policy", episode_seed=episode_seed,
            track_path=track_path, failure_reason=failure_reason, rl_generation_time_s=rl_generation_time_s,
            completion_time_s="", num_backtracks=num_backtracks, backtrack_units_removed=env.backtrack_units_removed)
        row.update({
            "closed": int(closed),
            "closed_by_policy": int(closed_by_policy),
            "closed_with_astar": int(closed_with_astar),
            "astar_assisted": int(info.get("astar_assisted", 0.0) >= 0.5),
            "failed_not_closed": failed_not_closed,
        })
        row.update({f"target_{name}": env.initial_targets.get(name, "") for name in TARGET_FIELDS})
        row.update({field: info.get(field, "") for field in BACKTRACK_PHASE_FIELDS})
        row.update(value_row(env))
        if attempt_log is not None:
            attempt_log.write(row)
        rows.append(row)
    return rows

def init_generation_worker(checkpoint, track_dir, explore, env_overrides=None, correlate_targets=False, model_name=MODEL_NAME, random_actions=False, seed=0, attempt_log=None):
    configure_worker_threads()

    from track.track_dataset import load_generated_track_template

    config = generation_config_for_model(model_name)
    if env_overrides:
        config.update(env_overrides)

    algo = None
    if random_actions:
        config["training_seed"] = seed
    else:
        from model_checkpoints import load_algo_cpu

        algo = load_algo_cpu(checkpoint)
    env = create_generation_env(config, checkpoint, track_dir, random_actions)
    track_template = load_generated_track_template()

    WORKER_STATE.update({
        "algo": algo,
        "env": env,
        "track_template": track_template,
        "ckpt_id": "closure_random" if random_actions else checkpoint_id(checkpoint),
        "track_dir": track_dir,
        "explore": bool(explore),
        "correlate_targets": bool(correlate_targets),
        "model_name": model_name,
        "random_actions": bool(random_actions),
        "seed": int(seed),
        "attempt_log": attempt_log,
    })

def generate_chunk_in_worker(preset_name, targets, track_ids):
    return generate_for_track_ids(preset_name=preset_name, targets=targets, track_ids=track_ids, **WORKER_STATE)

def cleanup_generation_worker():
    algo = WORKER_STATE.get("algo")
    try:
        if algo is not None and "stop" in dir(algo):
            algo.stop()
    finally:
        WORKER_STATE.clear()

def generate_random_attempts(args, presets, track_dir, attempts_csv, existing_rows, model_name, *, attempt_log=None):
    jobs = random_attempt_jobs(args, presets, existing_rows, "random", reject_duplicates=False)
    if attempt_log is None:
        attempt_log = AttemptLog(attempts_csv, ATTEMPT_FIELDS, track_dir=track_dir)
    initargs = (
        None, str(track_dir), True, env_flag_overrides(args),
        args.correlate_targets, model_name, True, args.seed, attempt_log)
    return run_random_attempt_jobs(
        jobs, args.num_workers, init_generation_worker, initargs, generate_chunk_in_worker,
        cleanup_generation_worker, generation_postfix, "Random closure attempts")

generate_closed_current_worker = partial(
    generate_quota_serial, generate_chunk=generate_chunk_in_worker, postfix=generation_postfix, desc_suffix="closed"
)
generate_closed_with_executor = partial(
    generate_quota_parallel, generate_chunk=generate_chunk_in_worker, cleanup=cleanup_generation_worker,
    postfix=generation_postfix, desc_suffix="closed"
)

def write_attempts(csv_path, rows):
    write_rows_csv(csv_path, rows, ATTEMPT_FIELDS)

def closure_bridge_goal(track, preset_name):
    fields = vars(track)
    return fields.get("targets") or fields.get("cur_values")

def measure_track_with_bridge(track_path, track_dir, bridge, screenshots, headless, use_colors, model_name=MODEL_NAME):
    return measure_generated_track(
        track_path, track_dir, bridge, screenshots, headless, use_colors, model_name,
        load_bridge_track, None, closure_bridge_goal
    )

def closure_bridge_measurement(training_size, model_name):
    return partial(measure_track_with_bridge, model_name=model_name)

def bridge_measurement_worker(worker_index, port, track_dir, park_path, work_queue, result_queue, screenshots, headless, use_colors, training_size=None, model_name=MODEL_NAME):
    return run_bridge_worker(
        worker_index, port, track_dir, park_path, work_queue, result_queue, screenshots,
        headless, use_colors, closure_bridge_measurement, training_size, model_name
    )

def measure_tracks_with_bridge(track_dir, park_path, port, headless, stats_csv, stats_jsonl, screenshots, retest, use_colors=False, bridge_workers=1, model_name=MODEL_NAME, skip_failed=False):
    stats_csv = resolve_output_path(stats_csv, track_dir)
    stats_jsonl = resolve_output_path(stats_jsonl, track_dir)
    return measure_bridge_directory(
        track_dir, park_path, port, headless, stats_csv, stats_jsonl, screenshots, retest,
        use_colors, bridge_workers, None, model_name, skip_failed, closure_bridge_measurement, bridge_measurement_worker
    )

def add_env_bool_override(parser, flag_name, enabled_help, disabled_help):
    dest_name = flag_name.replace("-", "_")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{flag_name}", dest=dest_name, action="store_true", default=None, help=enabled_help)
    group.add_argument(f"--no-{flag_name}", dest=dest_name, action="store_false", help=disabled_help)

def env_flag_overrides(args):
    overrides = {}
    if args.chain_lift_flat_continuation is not None:
        overrides["chain_lift_flat_continuation"] = args.chain_lift_flat_continuation
    if args.validate_speed_preview_transitions is not None:
        overrides["validate_speed_preview_transitions"] = (args.validate_speed_preview_transitions)
    if args.use_openrct_vehicle_physics is not None:
        overrides["use_openrct_vehicle_physics"] = args.use_openrct_vehicle_physics
    return overrides

def parse_args(argv=None, model_name=MODEL_NAME):
    assert model_name == MODEL_NAME, model_name
    parser = argparse.ArgumentParser(description=(f"Generate policy-closed tracks from an {model_name} PPO checkpoint."))
    parser.add_argument("checkpoint", nargs="?", help=f"Path to an RLlib checkpoint directory. Defaults to the checkpoint with highest env_runners/episode_return_mean in the latest {model_name} run.")
    add_generation_arguments(parser, num_tracks=100, num_workers=DEFAULT_NUM_WORKERS,num_tracks_help="Number of policy-closed tracks to generate per target preset (default: %(default)s).")
    add_output_arguments(parser, runs_dir=default_runs_dir_for_model(model_name), csv_prefix="trackrl7")
    add_bridge_arguments(parser, park_path=DEFAULT_PARK_PATH, enabled_by_default=False)
    add_env_bool_override(parser, "chain-lift-flat-continuation", f"Enable chain lift flags on flat continuation pieces in the {model_name} env.",f"Disable chain lift flags on flat continuation pieces in the {model_name} env.")
    add_env_bool_override(parser, "validate-speed-preview-transitions", "Validate angle and bank transitions in speed preview blocks.","Skip angle and bank transition validation in speed preview blocks.")
    add_env_bool_override(parser, "use-openrct-vehicle-physics", f"Use OpenRCT vehicle physics in the {model_name} env.",f"Use the legacy vehicle physics path in the {model_name} env.")
    return parser.parse_args(argv)

def main(argv=None):
    with ExitStack() as resources:
        return _main(MODEL_NAME, argv, resources)

def _main(model_name, argv, resources):
    assert model_name == MODEL_NAME, model_name
    args = parse_args(model_name=model_name, argv=argv)
    validate_generation_args(args)

    checkpoint = None
    if not args.random_actions and (args.checkpoint or not (args.bridge_only and args.track_dir)):
        checkpoint = (
            Path(args.checkpoint)
            if args.checkpoint
            else find_best_reward_checkpoint_in_latest_run(args.runs_dir, model_name=model_name))
        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint}")

    generation_config = generation_config_for_model(model_name)
    env_max_only = generation_uses_max_only(generation_config)
    effective_max_targets = bool(args.max_targets or (env_max_only and not args.sample_targets))

    if args.track_dir:
        track_dir = Path(args.track_dir).expanduser()
    elif args.random_actions:
        label = output_config_label(generation_config)
        track_dir = SHOTS_DIR / f"closure_random_seed{args.seed}_{label}"
    elif checkpoint is not None:
        track_dir = checkpoint_output_dir(
            SHOTS_DIR, checkpoint, generation_config, model_name,
            max_targets=effective_max_targets, correlate_targets=args.correlate_targets)
    else:
        raise ValueError("--track-dir is required when using --bridge-only without a checkpoint")
    if not track_dir.is_absolute():
        track_dir = PROJECT_ROOT / track_dir
    paths = GenerationPaths.from_args(args, track_dir)
    track_dir.mkdir(parents=True, exist_ok=True)

    attempt_log = AttemptLog(paths.attempts_csv, ATTEMPT_FIELDS, paths.astar_stats_csv, track_dir=track_dir)
    resources.enter_context(attempt_log.locked_run())

    initialize = partial(
        init_generation_worker, str(checkpoint), str(track_dir), not args.no_explore,
        env_flag_overrides(args), args.correlate_targets, model_name, attempt_log=attempt_log
    )
    generate_random = partial(generate_random_attempts, model_name=model_name, attempt_log=attempt_log)
    generate_quotas = partial(
        run_track_quotas, initialize=initialize, cleanup=cleanup_generation_worker,
        generate_local=generate_closed_current_worker, generate_parallel=generate_closed_with_executor
    )
    run_generation(
        args, model_name, checkpoint, track_dir, paths, generation_config,
        max_targets=effective_max_targets, num_tracks=args.num_tracks,
        generate_random=generate_random, generate_quotas=generate_quotas,
        measure_tracks=measure_tracks_with_bridge,
        summary_fields=SUMMARY_FIELDS, failure_counts_func=failure_counts_for_rows, track_label="closed"
    )

if __name__ == "__main__":
    main()
