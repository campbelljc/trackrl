# trackrl

"""Generate RL tracks with post-generation A* closure."""

import math
import json
import time
import signal
import os, sys
import argparse
import traceback
import faulthandler
from pathlib import Path
from functools import partial
from contextlib import ExitStack

import numpy as np

from utils import *
import generation_rollout
from track.track_io import *
from generation_cli import *
from generation_log import *
from model_checkpoints import *
from generation_bridge import *
from generation_rollout import *
from generation_reports import *
from generation_scheduler import *
from generation_run import run_generation

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_NAME = "RLTrackGen3"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "models" / MODEL_NAME / "training_runs"
SHOTS_DIR = PROJECT_ROOT / "shots"
DEFAULT_PARK_PATH = PROJECT_ROOT / "scenarios" / "My new scenario-money.park"
DEFAULT_NUM_TRACKS_PER_PRESET = 1000
DEFAULT_MAX_ONLY_NUM_TRACKS = 500
WORKER_STATE = {}

def generation_config_for_size(size=None, *, model_name=MODEL_NAME):
    from env_config import generation_config_for_size as generation_config
    return generation_config(size, model_name=model_name)

def default_runs_dir_for_model(model_name):
    assert model_name == MODEL_NAME, model_name
    return PROJECT_ROOT / "models" / model_name / "training_runs"

def default_output_dir(checkpoint_path, env_config=None, model_name=MODEL_NAME):
    if env_config is None:
        env_config = generation_config_for_size(model_name=model_name)
    return checkpoint_output_dir(SHOTS_DIR, checkpoint_path, env_config, model_name)

def save_completed_generated_track(finalizer, env, track_num, track_name, track_dir, rl_generation_time_s, stage_for_generation=False):
    from gen_envs.heuristic_closure import complete_generated_track

    result = complete_generated_track(finalizer, env, track_num)
    if result.track is None:
        return "", result.elapsed_s, result.failure_reason, result.astar_stats
    track = result.track
    astar_stats = result.astar_stats
    track.name = "X"
    track.goal = env.current_goal if hasattr(env, "current_goal") else None
    track.targets = dict(env.targets)
    track.cur_values = dict(env.cur_values)
    completion_time_s = result.elapsed_s
    track.rl_generation_time_s = float(rl_generation_time_s)
    track.completion_time_s = float(completion_time_s)
    track.num_backtracks = int(env.num_backtracks)
    track.backtrack_units_removed = int(env.backtrack_units_removed)

    os.makedirs(track_dir, exist_ok=True)
    path = save_track(track, track_dir=track_dir, name=track_name, stage_for_generation=stage_for_generation)
    return str(path), completion_time_s, "", astar_stats

def random_valid_action(env, observation, rng):
    masks = observation["action_mask"]
    valid_modes = np.flatnonzero(masks["mode"])
    assert len(valid_modes), "Random RL3 policy has no valid modes"
    mode = int(rng.choice(valid_modes))
    piece = 0
    if mode == env.MODE_IDS["build"]:
        valid_pieces = np.flatnonzero(masks["track_type"])
        assert len(valid_pieces), "Random RL3 build mode has no valid pieces"
        piece = int(rng.choice(valid_pieces))
    return {"mode": mode, "track_type": piece}

run_random_episode = partial(generation_rollout.run_random_episode, select_action=random_valid_action, progress_desc="Random RL3 steps")
run_episode = partial(generation_rollout.run_episode, random_episode=run_random_episode)

def arm_generation_traceback_timeout(timeout_s, preset_name, track_num, phase):
    if timeout_s <= 0:
        return None
    message = f"Generation watchdog timeout for {preset_name} track {track_num} {phase} after {timeout_s:.1f}s"
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)
    def timeout_handler(_signum, _frame):
        print(message, file=sys.stderr, flush=True)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        raise TimeoutError(message)

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    return previous_handler, previous_timer

def cancel_generation_traceback_timeout(watchdog_state):
    if watchdog_state is None:
        return
    previous_handler, previous_timer = watchdog_state
    signal.setitimer(signal.ITIMER_REAL, 0.0)
    signal.signal(signal.SIGALRM, previous_handler)
    if previous_timer[0] > 0:
        signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])

def terminal_failure_flags(env):
    return {
        "failed_no_valid_actions": int(np.sum(env.valid_actions) == 0),
        "failed_consecutive_backtracks": int(env.num_consecutive_backtracks > 100),
        "failed_max_backtracks": int(env.num_backtracks > env.max_backtracks),
    }

def empty_terminal_failure_flags():
    return {
        "failed_no_valid_actions": 0,
        "failed_consecutive_backtracks": 0,
        "failed_max_backtracks": 0,
    }

def terminal_failure_reason(flags):
    if flags["failed_no_valid_actions"]:
        return "no_valid_actions"
    if flags["failed_consecutive_backtracks"]:
        return "excessive_consecutive_backtracks"
    if flags["failed_max_backtracks"]:
        return "excessive_backtracks"
    return ""

def generate_for_track_ids(algo, env, finalizer, preset_name, targets, track_ids, ckpt_id, track_dir, explore, traceback_timeout_s, correlate_targets=False, random_actions=False, seed=0, attempt_log=None):
    rows = []
    for track_num in track_ids:
        episode_seed = random_episode_seed(seed, preset_name, track_num) if random_actions else None
        #print("Starting generation of ", preset_name, track_num)
        generation_start = time.perf_counter()
        watchdog_state = arm_generation_traceback_timeout(traceback_timeout_s, preset_name, track_num, "rollout")
        rollout_timeout = False
        try:
            reward, terminated, truncated, info = run_episode(algo, env, targets, explore, seed=episode_seed, correlate_targets=correlate_targets)
        except TimeoutError:
            rollout_timeout = True
            reward = math.nan
            terminated = False
            truncated = False
            info = {}
        finally:
            cancel_generation_traceback_timeout(watchdog_state)
        rl_generation_time_s = time.perf_counter() - generation_start
        track_name = f"{ckpt_id}-{preset_name}-track{track_num}"
        track_path = ""
        completion_time_s = ""
        if hasattr(env, "num_backtracks"):
            num_backtracks = int(env.num_backtracks)
        else:
            num_backtracks = 0
        stopped_by_policy = float(info.get("stopped_by_policy", 0.0))
        if rollout_timeout:
            failure_flags = empty_terminal_failure_flags()
            failure_reason = "generation_timeout_rollout"
        elif stopped_by_policy:
            failure_flags = empty_terminal_failure_flags()
            failure_reason = ""
        else:
            failure_flags = terminal_failure_flags(env)
            failure_reason = terminal_failure_reason(failure_flags)
        if not failure_reason:
            completion_watchdog_start = time.perf_counter()
            watchdog_state = arm_generation_traceback_timeout(traceback_timeout_s, preset_name, track_num, "completion")
            try:
                track_path, completion_time_s, completion_failure_reason, astar_stats = save_completed_generated_track(
                    finalizer,
                    env,
                    track_num,
                    track_name,
                    track_dir,
                    rl_generation_time_s,
                    stage_for_generation=attempt_log is not None)
                if not track_path:
                    failure_reason = completion_failure_reason or "track completion failed"
            except TimeoutError:
                completion_time_s = time.perf_counter() - completion_watchdog_start
                failure_reason = "generation_timeout_completion"
                astar_stats = {}
            except Exception:
                print(f"Error saving completed {track_name}:", traceback.format_exc())
                failure_reason = "track completion error"
                astar_stats = {}
            finally:
                cancel_generation_traceback_timeout(watchdog_state)
        else:
            astar_stats = {}

        row = attempt_row(
            preset_name, track_num, reward, terminated, truncated, info,
            action_selection="random_full_length" if random_actions else "policy", episode_seed=episode_seed,
            track_path=track_path, failure_reason=failure_reason, rl_generation_time_s=rl_generation_time_s,
            completion_time_s=completion_time_s, num_backtracks=num_backtracks,
            backtrack_units_removed=env.backtrack_units_removed)
        row.update({
            "stopped_by_policy": stopped_by_policy,
            "astar_stats": astar_stats,
            "has_astar_stats": int(bool(astar_stats)),
            "target_terminal_reward": info.get("target_terminal_reward", ""),
        })
        row.update(failure_flags)
        row.update(target_row(targets, env))
        if rollout_timeout:
            row.update(empty_value_row())
        else:
            row.update(value_row(env))
        if attempt_log is not None:
            attempt_log.write(row)
        rows.append(row)

    return rows

def checkpoint_env_config(algo, checkpoint):
    cfg = algo.config if hasattr(algo, "config") else None
    if hasattr(cfg, "to_dict"):
        cfg = cfg.to_dict()
    if isinstance(cfg, dict):
        env_config = cfg.get("env_config")
    else:
        env_config = cfg.env_config if hasattr(cfg, "env_config") else None
    if env_config:
        return dict(env_config)
    # A standalone RLModule has no Algorithm env_config. Tune records it beside the checkpoint.
    params_path = Path(checkpoint).parent / "params.json"
    if params_path.is_file():
        with params_path.open() as f:
            return dict(json.load(f).get("env_config") or {})
    return {}

def init_generation_worker(checkpoint, track_dir, explore, traceback_timeout_s, correlate_targets=False, training_size=None, model_name=MODEL_NAME, random_actions=False, seed=0, attempt_log=None):
    configure_worker_threads()

    from gen_envs.heuristic_closure import create_completion_finalizer
    from model_checkpoints import load_algo_cpu

    algo = None if random_actions else load_algo_cpu(checkpoint)
    loaded_env_config = {} if random_actions else checkpoint_env_config(algo, checkpoint)
    if loaded_env_config.get("time_linear_reward", False):
        raise ValueError("trackrl_gen does not support checkpoints with time_linear_reward enabled")
    if loaded_env_config.get("max_objective_reward", False) and training_size is None:
        training_size = loaded_env_config["size"]
    config = generation_config_for_size(training_size, model_name=model_name)
    if random_actions:
        # Disable the early STOP option. RL3 terminates automatically when
        # built length plus estimated return distance reaches its budget.
        config["min_track_coords"] = config["max_track_coords"]

    if "learned_end" in loaded_env_config:
        config["learned_end"] = bool(loaded_env_config["learned_end"])
    if loaded_env_config.get("max_objective_reward", False):
        from gen_envs.max_objective_rl import MaxObjectiveRLTrackGen3
        config.update(env=MaxObjectiveRLTrackGen3, max_objective_reward=True)
    env = create_generation_env(config, checkpoint, track_dir, random_actions)
    finalizer = create_completion_finalizer(config)

    WORKER_STATE.update({
        "algo": algo,
        "env": env,
        "finalizer": finalizer,
        "ckpt_id": "rl3-random" if random_actions else checkpoint_id(checkpoint),
        "track_dir": track_dir,
        "explore": bool(explore),
        "traceback_timeout_s": float(traceback_timeout_s),
        "correlate_targets": bool(correlate_targets),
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
        from model_checkpoints import shutdown_ray_runtime

        shutdown_ray_runtime()
        WORKER_STATE.clear()

def generate_random_attempts(args, presets, track_dir, attempts_csv, astar_stats_csv, existing_rows, training_size, model_name, *, attempt_log=None):
    jobs = random_attempt_jobs(args, presets, existing_rows, "random_full_length", reject_duplicates=True)
    if attempt_log is None:
        attempt_log = AttemptLog(attempts_csv, ATTEMPT_FIELDS, astar_stats_csv, track_dir=track_dir)
    initargs = (
        None, str(track_dir), True, args.generation_traceback_timeout,
        args.correlate_targets, training_size, model_name, True, args.seed, attempt_log)
    return run_random_attempt_jobs(
        jobs, args.num_workers, init_generation_worker, initargs, generate_chunk_in_worker,
        cleanup_generation_worker, generation_postfix, "Random RL3 attempts"
    )

generate_closed_current_worker = partial(generate_quota_serial, generate_chunk=generate_chunk_in_worker, postfix=generation_postfix, desc_suffix="completed")
generate_closed_with_executor = partial(
    generate_quota_parallel, generate_chunk=generate_chunk_in_worker, cleanup=cleanup_generation_worker,
    postfix=generation_postfix, desc_suffix="completed")

def write_attempts(csv_path, rows):
    write_rows_csv(csv_path, rows, ATTEMPT_FIELDS)

def prepare_bridge_track(track, track_path, track_dir, finalizer):
    track = complete_raw_track_for_bridge(track, finalizer)
    save_track(track, track_dir=str(track_dir), name=track_path.stem)
    track.name = "X"
    preset_name, track_num = parse_generated_track_name(track_path)
    rct_export_name = f"X_completed_{preset_name}_{track_num}"
    save_track(track, rct_export_name)
    return track

def bridge_goal(track, preset_name):
    goal = track.goal if hasattr(track, "goal") else None
    if goal is None:
        goal = track.targets if hasattr(track, "targets") else None
    if goal is None:
        goal = preset_name
    return goal

def measure_track_with_bridge(track_path, track_dir, finalizer, bridge, screenshots, headless, use_colors, model_name=MODEL_NAME):
    return measure_generated_track(
        track_path, track_dir, bridge, screenshots, headless, use_colors, model_name,
        load_bridge_track, partial(prepare_bridge_track, finalizer=finalizer), bridge_goal
    )

def bridge_measurement(training_size, model_name):
    from gen_envs.heuristic_closure import create_completion_finalizer

    config = generation_config_for_size(training_size, model_name=model_name)
    config["raw_norm_log_interval"] = 0
    finalizer = create_completion_finalizer(config)

    def measure(track_path, track_dir, bridge, screenshots, headless, use_colors):
        return measure_track_with_bridge(track_path, track_dir, finalizer, bridge, screenshots, headless, use_colors, model_name)

    return measure

def bridge_measurement_worker(worker_index, port, track_dir, park_path, work_queue, result_queue, screenshots, headless, use_colors, training_size=None, model_name=MODEL_NAME):
    return run_bridge_worker(
        worker_index, port, track_dir, park_path, work_queue, result_queue, screenshots,
        headless, use_colors, bridge_measurement, training_size, model_name
    )

def measure_tracks_with_bridge(track_dir, park_path, port, headless, stats_csv, stats_jsonl, screenshots, retest, use_colors=False, bridge_workers=1, training_size=None, model_name=MODEL_NAME, skip_failed=False):
    return measure_bridge_directory(
        track_dir, park_path, port, headless, stats_csv, stats_jsonl, screenshots, retest,
        use_colors, bridge_workers, training_size, model_name, skip_failed, bridge_measurement, bridge_measurement_worker
    )

def parse_args(argv=None, model_name=MODEL_NAME):
    assert model_name == MODEL_NAME, model_name
    parser = argparse.ArgumentParser(description=f"Generate tracks from an {model_name} PPO checkpoint.")
    parser.add_argument("checkpoint", nargs="?", help="Path to an RLlib checkpoint directory, or to a model/run directory containing progress.csv and checkpoint_* directories.")
    add_generation_arguments(parser, num_tracks=None, num_workers=DEFAULT_NUM_WORKERS, num_tracks_help="Number of completed tracks to generate per target preset.")
    add_output_arguments(parser, runs_dir=default_runs_dir_for_model(model_name), csv_prefix="trackrl3")
    add_bridge_arguments(parser, park_path=DEFAULT_PARK_PATH, enabled_by_default=True)
    parser.add_argument("--astar-stats-csv", default="astar_stats.csv", help="A* completion diagnostics CSV filename/path.")
    parser.add_argument("--summary-only", action="store_true", help="Skip generation and bridge measurement; rebuild summaries from existing CSV logs in --track-dir.")
    parser.add_argument("--generation-traceback-timeout", type=float, default=120.0, help="Dump a worker traceback and fail the current attempt if one rollout or completion phase exceeds this many seconds.")
    return parser.parse_args(argv)

def main(argv=None):
    with ExitStack() as resources:
        return _main(MODEL_NAME, argv, resources)

def _main(model_name, argv, resources):
    assert model_name == MODEL_NAME, model_name
    args = parse_args(model_name=model_name, argv=argv)
    validate_generation_args(args)
    if args.random_actions and args.num_tracks is not None:
        raise ValueError("Use --num-attempts-per-preset with --random-actions")
    if args.bridge_only and args.summary_only:
        raise ValueError("--bridge-only and --summary-only cannot be used together")

    checkpoint = None
    training_size = None
    if args.bridge_only or args.summary_only:
        if not args.track_dir:
            raise ValueError("--track-dir is required when using --bridge-only or --summary-only; checkpoint loading is skipped")
        if args.checkpoint:
            print(f"Ignoring checkpoint argument in non-generation mode: {args.checkpoint}")
        if args.bridge_only:
            training_size = parse_size_from_path(args.track_dir)
            if training_size is not None:
                print(f"Using {model_name} bridge size from track directory: {training_size}")
    elif args.random_actions:
        training_size = parse_size_from_path(args.track_dir) if args.track_dir else None
    else:
        if args.checkpoint:
            checkpoint = resolve_checkpoint_path(args.checkpoint, run_label=model_name)
        else:
            checkpoint = find_best_reward_checkpoint_in_latest_run(args.runs_dir, run_label=model_name)
        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint}")
        training_size = parse_size_from_path(checkpoint)
        if training_size is not None:
            print(f"Using {model_name} generation size from model path: {training_size}")

    generation_env_config = generation_config_for_size(training_size, model_name=model_name)
    env_max_only = generation_uses_max_only(generation_env_config)
    effective_max_targets = bool(args.max_targets or (env_max_only and not args.sample_targets))
    if args.num_tracks is None:
        num_tracks = DEFAULT_MAX_ONLY_NUM_TRACKS if effective_max_targets else DEFAULT_NUM_TRACKS_PER_PRESET
    else:
        num_tracks = int(args.num_tracks)
    if num_tracks < 1:
        raise ValueError("--num-tracks must be at least 1")

    if args.track_dir:
        track_dir = Path(args.track_dir).expanduser()
    elif checkpoint is not None:
        track_dir = checkpoint_output_dir(
            SHOTS_DIR, checkpoint, generation_env_config, model_name,
            max_targets=effective_max_targets, correlate_targets=args.correlate_targets)
    else:
        raise ValueError("--track-dir is required when using non-generation mode without a checkpoint")
    if not track_dir.is_absolute():
        track_dir = PROJECT_ROOT / track_dir
    paths = GenerationPaths.from_args(args, track_dir, astar_stats_csv=args.astar_stats_csv)
    if args.summary_only:
        if not track_dir.is_dir():
            raise FileNotFoundError(f"Track directory does not exist: {track_dir}")
    else:
        track_dir.mkdir(parents=True, exist_ok=True)

    attempt_log = AttemptLog(paths.attempts_csv, ATTEMPT_FIELDS, paths.astar_stats_csv, track_dir=track_dir)
    resources.enter_context(attempt_log.locked_run())

    if args.summary_only:
        rebuild_summaries_from_existing_logs(
            attempts_csv=paths.attempts_csv,
            summary_csv=paths.summary_csv,
            bridge_stats_csv=paths.bridge_stats_csv,
            measured_summary_csv=paths.measured_summary_csv
        )
        return

    initialize = partial(
        init_generation_worker, str(checkpoint), str(track_dir), not args.no_explore,
        args.generation_traceback_timeout, args.correlate_targets, training_size, model_name, attempt_log=attempt_log
    )
    generate_random = partial(
        generate_random_attempts, astar_stats_csv=paths.astar_stats_csv, training_size=training_size,
        model_name=model_name, attempt_log=attempt_log
    )
    generate_quotas = partial(
        run_track_quotas, initialize=initialize, cleanup=cleanup_generation_worker,
        generate_local=generate_closed_current_worker, generate_parallel=generate_closed_with_executor
    )
    run_generation(
        args, model_name, checkpoint, track_dir, paths, generation_env_config,
        max_targets=effective_max_targets, num_tracks=num_tracks,
        generate_random=generate_random, generate_quotas=generate_quotas,
        measure_tracks=partial(measure_tracks_with_bridge, training_size=training_size),
        summary_fields=SUMMARY_FIELDS, failure_counts_func=failure_counts_for_rows, track_label="completed"
    )

if __name__ == "__main__":
    main()
