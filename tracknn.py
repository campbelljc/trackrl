# trackrl

import json
import traceback
from glob import glob
from functools import partial
import copy, os, sys, random, dill

import numpy as np

from utils import to_jsonable
from model_checkpoints import *
from openrct2 import BLOCK_PIECES
from track.track_dataset import *
from track.track_encoding import *
from paths import RCT2_TRACKS_DIR, TRACKS_TRAINING_DIR
from gen_envs.prob import MarkovCoasterEnv
from generation_cli import tracknn_output_dir
from generation_scheduler import run_tracknn_generation
from track.grid_track_cache import load_or_build_ml_grid_cache
from track_generators import HierarchicalMarkovTrackGen, MLTrackGen
from model_supervised_training import ml_training_split, train_ml_model
from generation_bridge import resolve_bridge_track_dir, run_tracknn_bridge_pass
from env_config import DEFAULT_MODEL, DEFAULT_MODES, build_run_config, env_config, trackrl_generation_env_config

def _has_cli_flag(*names):
    return any(arg in names for arg in sys.argv[1:])

TEST_MODE = _has_cli_flag("test", "--test")
TEST_TRAIN_FRACTION = 0.1
TEST_NUM_EPOCHS = 1

def _seed_training_run(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def _seed_generation_job(seed):
    random.seed(seed)
    np.random.seed(seed)

def _save_run_config(save_dir, run_config):
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "run_config.json"), "w") as f:
        json.dump(to_jsonable(run_config), f, indent=2, sort_keys=True)

def _copy_generator_config(config):
    copied = {}
    for key, value in config.items():
        if key == "markov_chains":
            copied[key] = value
        else:
            copied[key] = copy.deepcopy(value)
    return copied

MODEL_CLASS_BY_NAME = {
    HierarchicalMarkovTrackGen.__name__: HierarchicalMarkovTrackGen,
    MLTrackGen.__name__: MLTrackGen,
}

def _run_generation_process_job(payload, *, runner):
    try:
        runner(dill.loads(payload))
        return {}
    except Exception as exc:
        return {
            "failure_reason": f"exception in generation process: {type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

def run_tracknn(run_config=None):
    if run_config is None:
        run_config = build_run_config(DEFAULT_MODEL, DEFAULT_MODES, test_mode=TEST_MODE)
    model_class_name = run_config["model_class_name"]

    if model_class_name not in MODEL_CLASS_BY_NAME:
        raise KeyError(f"Unsupported model class: {model_class_name}")
    active_modes = run_config["modes"]
    if not active_modes:
        raise ValueError("At least one execution mode must be enabled")
    invalid_modes = sorted(set(active_modes) - {"generate", "train", "bridge"})
    if invalid_modes:
        raise ValueError(f"Unsupported execution modes: {invalid_modes}")
    train_enabled = "train" in active_modes
    generate_enabled = "generate" in active_modes
    bridge_enabled = "bridge" in active_modes
    runtime_args = run_config.get("runtime_args", {})
    if runtime_args.get("evaluation_only"):
        raise ValueError("Use the TrackNN launcher for evaluation_only runs")
    if train_enabled and model_class_name == "HierarchicalMarkovTrackGen":
        raise ValueError("Use the TrackNN launcher for Hierarchical Markov training")
    test_mode = bool(runtime_args.get("test_mode", False))
    smoke_example_limits = {
        "train": runtime_args.get("max_train_examples"),
        "validation": runtime_args.get("max_val_examples"),
        "test": runtime_args.get("max_test_examples"),
    }
    if any(value is not None for value in smoke_example_limits.values()):
        if not test_mode:
            raise ValueError("max_train_examples, max_val_examples, and max_test_examples require test_mode=True")
        for split_name, value in smoke_example_limits.items():
            if value is not None and int(value) < 1:
                raise ValueError(f"Maximum {split_name} examples must be positive, got {value}")
    model_artifact_suffix = runtime_args.get("model_artifact_suffix")
    skip_save_run_config = bool(runtime_args.get("skip_save_run_config", False))
    bridge_track_dir = resolve_bridge_track_dir(runtime_args, active_modes)

    gen_class_type = MODEL_CLASS_BY_NAME[model_class_name]
    hierarchical_markov_cache_path = runtime_args.get("hierarchical_markov_cache_path")
    if hierarchical_markov_cache_path is not None:
        hierarchical_markov_cache_path = os.path.abspath(os.path.expanduser(str(hierarchical_markov_cache_path)))
        if gen_class_type != HierarchicalMarkovTrackGen:
            raise ValueError("hierarchical_markov_cache_path is only valid for HierarchicalMarkovTrackGen")
        if not os.path.isfile(hierarchical_markov_cache_path):
            raise FileNotFoundError(f"Hierarchical Markov chain cache does not exist: {hierarchical_markov_cache_path}")
    use_fitted_markov_cache = hierarchical_markov_cache_path is not None
    current_env_config = copy.deepcopy(run_config.get("env_config", env_config))
    current_rl_generation_env_config = copy.deepcopy(run_config.get("rl_generation_env_config", trackrl_generation_env_config))
    is_ml = gen_class_type == MLTrackGen
    args = copy.deepcopy(run_config.get("training_args", run_config.get("model_training_config")))
    generation_args = copy.deepcopy(run_config.get("generation_args", run_config.get("model_generation_config")))
    if args is None:
        raise KeyError("Missing training config: expected 'training_args' or 'model_training_config'")
    if generation_args is None:
        raise KeyError("Missing generation config: expected 'generation_args' or 'model_generation_config'")
    if is_ml:
        from mltrackgen_config import resolve_mltrackgen_config
        args = resolve_mltrackgen_config(args)
        generation_args = resolve_mltrackgen_config(generation_args)
    GRID_WINDOW_SIZE = args["crop_window"] if is_ml else None
    SEQUENCE_WINDOW_SIZE = args["window_size"] if is_ml or gen_class_type == HierarchicalMarkovTrackGen else None
    WINDOW_SIZE = GRID_WINDOW_SIZE if is_ml else SEQUENCE_WINDOW_SIZE
    learned_end = args.get("learned_end", False)
    occupancy_channel_only = args.get("occupancy_channel_only", False)
    min_track_len = args["min_dataset_track_len"]
    max_track_len = args["max_dataset_track_len"]
    track_loading_threads = int(args.get("track_loading_threads", 1))
    assert track_loading_threads >= 1, track_loading_threads
    max_track_segments = generation_args["max_track_coords"]
    num_epochs = args.get("num_epochs")
    if train_enabled and num_epochs is None:
        raise KeyError(f"Missing required training arg 'num_epochs' for {gen_class_type.__name__}")
    effective_num_epochs = TEST_NUM_EPOCHS if (test_mode and num_epochs is not None) else num_epochs
    effective_train_fraction = TEST_TRAIN_FRACTION if test_mode else 1.0

    if test_mode:
        print(f"tracknn test mode enabled: training for {effective_num_epochs} epoch with {effective_train_fraction:.0%} of the normal training split")
    limit_flats = generation_args["limit_flats"]
    limit_intensity = generation_args["limit_intensity"]
    bounded = generation_args.get("bounded", False)

    elmt_mapping = get_elmt_mapping()
    num_elmts = len(BLOCK_PIECES) if args['piece_based'] else len(elmt_mapping)

    class_weights = None
    if train_enabled:
        tracks, class_weights, constraint_dict = load_or_build_ml_grid_cache(
            TRACKS_TRAINING_DIR, args, elmt_mapping, shared_dir=runtime_args.get("shared_training_cache_dir"),
            require_constraints=generate_enabled or bridge_enabled,
        )
        class_weights = class_weights[1:num_elmts+1]
    elif generate_enabled or bridge_enabled or use_fitted_markov_cache:
        if (
            is_ml
            or use_fitted_markov_cache
            or (gen_class_type == HierarchicalMarkovTrackGen and bridge_enabled and not generate_enabled)
        ):
            print("Loading template track and cached constraint dict")
            tracks = [load_generated_track_template()]
            try:
                constraint_dict = load_or_build_constraint_dict()
            except AssertionError as exc:
                if not use_fitted_markov_cache:
                    raise
                raise FileNotFoundError("Direct Hierarchical Markov cache loading requires either the source TD9 directory or a portable tracks_training/constraint_dict_*.dill cache") from exc
        else:
            print("Loading default tracks")
            tracks, constraint_dict = load_tracks(min_track_len, max_track_len, elmt_mapping=elmt_mapping, check_collisions=False, grid_model=is_ml, grid_bound=GRID_WINDOW_SIZE, piece_based=args['piece_based'], verbose=True)
    else:
        raise ValueError("No runnable execution mode enabled")
    assert len(tracks) > 0
    assert len(constraint_dict) > 0

    base_generator_config = copy.deepcopy(generation_args)
    if gen_class_type == HierarchicalMarkovTrackGen:
        if use_fitted_markov_cache:
            base_generator_config["markov_chains"] = MarkovCoasterEnv.load_chains_cache(hierarchical_markov_cache_path, WINDOW_SIZE, args["piece_based"])
        elif bridge_enabled and not train_enabled and not generate_enabled:
            base_generator_config["markov_chains"] = {}
        else:
            base_generator_config["markov_chains"] = MarkovCoasterEnv.load_or_build_chains(tracks, WINDOW_SIZE, args["piece_based"], elmt_mapping)

    if train_enabled and runtime_args.get("training_seed") is not None:
        _seed_training_run(int(runtime_args["training_seed"]))
    gen_class = gen_class_type(tracks, constraint_dict, elmt_mapping, _copy_generator_config(base_generator_config))
    if train_enabled or generate_enabled:
        gen_class.build_model(num_elmts, WINDOW_SIZE, class_weights)

    env_name = type(gen_class).__name__

    def build_resolved_run_config():
        generator_config = _copy_generator_config(base_generator_config)
        generator_config.pop("markov_chains", None)
        generator_env_config = {
            "size": gen_class.size,
            "bounded": bounded,
            "elmt_mapping": elmt_mapping,
            "limit_flats": limit_flats,
            "limit_intensity": limit_intensity,
            "max_track_coords": max_track_segments,
            "piece_based": args.get("piece_based"),
            "learned_end": learned_end,
            "validate_speed_preview_transitions": bool(generation_args.get("validate_speed_preview_transitions", False)),
            "use_openrct_vehicle_physics": bool(generation_args.get("use_openrct_vehicle_physics", False)),
            "prefer_no_chain_lift": False,
        }

        run_config = {
            "modes": list(active_modes),
            "model_class_name": gen_class_type.__name__,
            "model_training_config": copy.deepcopy(args),
            "effective_num_epochs": effective_num_epochs,
            "effective_train_fraction": effective_train_fraction,
            "model_generation_config": copy.deepcopy(generation_args),
            "generator_config": generator_config,
            "generator_env_config": generator_env_config,
            "env_config": copy.deepcopy(current_env_config),
            "rl_generation_env_config": copy.deepcopy(current_rl_generation_env_config),
            "runtime_args": {
                key: copy.deepcopy(value) for key, value in runtime_args.items()
                if key not in {"generation_work_queue", "generation_progress_queue"}
            },
        }
        if is_ml:
            run_config["crop_window"] = GRID_WINDOW_SIZE
            run_config["window_size"] = SEQUENCE_WINDOW_SIZE
        return run_config

    def get_model_weights_name():
        weights_prefix = gen_class.get_weights_prefix(WINDOW_SIZE)
        if test_mode:
            weights_prefix += "_test"
        return with_model_artifact_suffix(weights_prefix, model_artifact_suffix)

    def instantiate_generator(load_model=True):
        worker = gen_class_type(tracks, constraint_dict, elmt_mapping, _copy_generator_config(base_generator_config))
        worker.build_model(num_elmts, WINDOW_SIZE, class_weights)
        if load_model:
            if worker.model is not None:
                load_model_weights(worker.model, get_model_weights_name())
            else:
                worker.load_model(WINDOW_SIZE)
        return worker

    save_dir = bridge_track_dir
    if save_dir is None:
        save_dir = tracknn_output_dir(env_name, args, generation_args, test_mode=test_mode)
        os.makedirs(save_dir, exist_ok=True)
        if not skip_save_run_config:
            _save_run_config(save_dir, build_resolved_run_config())

    if train_enabled:
        weights_name = get_model_weights_name()
        model_dir = model_artifact_dir(weights_name, create=True)
        _save_run_config(model_dir, build_resolved_run_config())
        weights_prefix = model_artifact_prefix(weights_name, model_dir)
        weights_target = f"{weights_prefix}_TEST"
        if weights_exist(weights_target):
            raise FileExistsError(f"Refusing to train because model weights already exist: {weights_target}")
        
        (train_xs, train_ys, val_xs, val_ys, test_xs, test_ys, *_,
         train_weights, val_weights, test_weights) = get_train_test_split(
            tracks, WINDOW_SIZE, grid_model=True, skip_padding_targets=True,
            shift_piece_targets=True, sequence_window_size=SEQUENCE_WINDOW_SIZE, continuation_weighting=True,
        )
        untruncated_test_size = len(test_ys)
        train = (train_xs, train_ys, train_weights)
        validation = (val_xs, val_ys, val_weights)
        test = (test_xs, test_ys, test_weights)
        if test_mode:
            train, truncated_train_size = truncate_training_split(*train, fraction=effective_train_fraction)
            print(f"Test mode truncated training split to {truncated_train_size} examples")
            train, limited_train_size = truncate_training_split(*train, max_examples=smoke_example_limits["train"])
            validation, limited_val_size = truncate_training_split(*validation, max_examples=smoke_example_limits["validation"])
            test, limited_test_size = truncate_training_split(*test, max_examples=smoke_example_limits["test"])
            print(f"Smoke-test sSplit sizes: train={limited_train_size}, validation={limited_val_size}, test={limited_test_size}")
        class_weights = balanced_class_weights_from_training_labels(train[1], num_elmts)
        gen_class.model.set_class_weights(class_weights)
        retained_test_limit = len(test[1]) if len(test[1]) < untruncated_test_size else None
        metric_weight_totals = grid_test_unfiltered_metric_weight_totals(tracks, class_weights, shift_piece_targets=True, max_retained_examples=retained_test_limit)
        train_ml_model(
            gen_class.model, weights_prefix, model_dir, effective_num_epochs, args["batch_size"],
            ml_training_split(*train, occupancy_channel_only),
            ml_training_split(*validation, occupancy_channel_only),
            ml_training_split(*test, occupancy_channel_only),
            metric_weight_totals,
        )

    return _run_output_modes(
        save_dir, active_modes, gen_class, env_name, generation_args, runtime_args,
        instantiate_generator, build_resolved_run_config, _seed_generation_job, run_tracknn,
    )

def _run_output_modes(save_dir, active_modes, gen_class, env_name, generation_args,
                      runtime_args, instantiate_generator, build_resolved_run_config,
                      seed_generation_job, worker_runner):
    generate_enabled = "generate" in active_modes
    train_enabled = "train" in active_modes
    bridge_enabled = "bridge" in active_modes

    generation_result = None
    if generate_enabled:
        generation_result = run_tracknn_generation(
            save_dir, type(gen_class).__name__, env_name, generation_args, runtime_args,
            instantiate_generator=instantiate_generator, build_resolved_run_config=build_resolved_run_config,
            finalize_generated_track=gen_class.finalize_generated_track, seed_generation_job=seed_generation_job,
            run_process_job=partial(_run_generation_process_job, runner=worker_runner),
        )
        generation_result["save_dir"] = save_dir
    if bridge_enabled and (generation_args["rct_bridge"] or not (train_enabled or generate_enabled)):
        run_tracknn_bridge_pass(save_dir, type(gen_class).__name__, generation_args["num_generation_threads"], runtime_args)
    return generation_result

def _run_cli(runner):
    config_path = os.environ.get("TRACKNN_RUN_CONFIG_PATH")
    config_json = os.environ.get("TRACKNN_RUN_CONFIG_JSON")
    run_config = None
    if config_path is not None:
        with open(config_path, "rb") as f:
            run_config = dill.load(f)
    elif config_json is not None:
        run_config = json.loads(config_json)
    elif glob("exportX_*.td9", root_dir=RCT2_TRACKS_DIR):
        input("Tracks already exist in the track folder. Continue?")
    result = runner(run_config)
    output_dir_file = os.environ.get("TRACKNN_OUTPUT_DIR_FILE")
    if output_dir_file and result is not None:
        with open(output_dir_file, "w") as f:
            f.write(os.path.abspath(result["save_dir"]))

def main():
    _run_cli(run_tracknn)

if __name__ == '__main__':
    main()
