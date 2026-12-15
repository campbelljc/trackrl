# trackrl

import sys
import platform
from copy import deepcopy

from gen_envs.closure import RLClosureGen2
from gen_envs.targets import TARGET_RANGES
from gen_envs.target_rl import StepwiseTargetGridCoasterEnv3
from mltrackgen_config import resolve_mltrackgen_config

if 'macOS' in platform.platform() and 'cluster' not in sys.argv:
    NUM_GPUS = 0
else:
    print("Using GPU")
    NUM_GPUS = 1

NUM_ROLLOUT_WORKERS = 12

# Defaults for python -m tracknn. Combine modes as needed, e.g. ["generate", "bridge"].
DEFAULT_MODEL = "HierarchicalMarkovTrackGen"
DEFAULT_MODES = ["bridge"]

env_config = {
    "verbose": False,
    "render": False,
    "visualize": False,
}

INTENSITY_TARGET_BUCKETS = {
    "low": {
        "intensity_ratio": (400, 450),
        "max_speed": (30, 40),
        "avg_speed": (15, 20),
        "drops": (6, 8),
        "highest_drop_height": (6, 8),
        "airtime": (60, 90),
    },
    "high": {
        "intensity_ratio": (650, 700),
        "max_speed": (40, 50),
        "avg_speed": (20, 25),
        "drops": (8, 10),
        "highest_drop_height": (12, 16),
        "airtime": (90, 120),
    },
    "max": {
        "intensity_ratio": (700, 700),
        "max_speed": (50, 50),
        "avg_speed": (30, 30),
        "drops": (30, 30),
        "highest_drop_height": (12, 12),
        "airtime": (150, 150),
        "excitement_ratio": (800, 800),
    },
}

MAX_MODE_TARGET_LOSS_SCALES = {
    "10x10x20": {
        "max_speed": 50.0 - 15.68,
        "avg_speed": 30.0 - 7.1607,
        "drops": 30.0 - 1.38,
        "highest_drop_height": 12.0 - 2.06,
        "airtime": 150.0 - 0.26,
        "excitement_ratio": 800.0 - 27.42,
        "intensity_ratio": 700.0 - 27.8,
        "ride_length_penalty_progress": 1.0,
    },
    "20x20x20": {
        "max_speed": 50.0 - 21.9203,
        "avg_speed": 30.0 - 11.5412,
        "drops": 30.0 - 14.9974,
        "highest_drop_height": 12.0 - 8.00398406374502,
        "airtime": 150.0 - 4.9057,
        "excitement_ratio": 800.0 - 162.9738,
        "intensity_ratio": 700.0 - 193.2348,
        "ride_length_penalty_progress": 1.0,
    },
    "30x30x20": {
        "max_speed": 50.0 - 26.8,
        "avg_speed": 30.0 - 11.975,
        "drops": 30.0 - 5.22,
        "highest_drop_height": 12.0 - 6.65,
        "airtime": 150.0 - 7.39,
        "excitement_ratio": 800.0 - 239.67,
        "intensity_ratio": 700.0 - 264.86,
        "ride_length_penalty_progress": 1.0,
    },
    "40x18x35": {
        "max_speed": 50.0 - 27.79,
        "avg_speed": 30.0 - 11.9108,
        "drops": 30.0 - 5.26,
        "highest_drop_height": 12.0 - 7.47,
        "airtime": 150.0 - 6.63,
        "excitement_ratio": 800.0 - 266.53,
        "intensity_ratio": 700.0 - 294.96,
        "ride_length_penalty_progress": 1.0,
    },
}

MAX_MODE_TARGET_LOSS_SCALES["10x10x30"] = dict(MAX_MODE_TARGET_LOSS_SCALES["10x10x20"])
MAX_MODE_TARGET_LOSS_SCALES["20x20x30"] = dict(MAX_MODE_TARGET_LOSS_SCALES["20x20x20"])

def _training_size(min_coords, max_coords, **overrides):
    return {
        "min_track_coords": min_coords,
        "max_track_coords": max_coords,
        "target_weights": {"intensity_ratio": 1.0},
        "target_intensity_bucket_sampling": "max_only",
        **overrides,
    }

RL_TRAINING_CONFIG_BY_SIZE = {
    (40, 18, 35): _training_size(150, 262, window_size=150, target_intensity_bucket_sampling="alternating"),
    (10, 10, 20): _training_size(125, 150),
    (10, 10, 30): _training_size(125, 150),
    (20, 20, 20): _training_size(100, 150),
    (30, 30, 20): _training_size(150, 200),
    (20, 20, 30): _training_size(150, 200),
}

def apply_rl_training_size_overrides(config, size=None):
    """Resolve a preset's defaults, or resize an already resolved preset."""
    if size is None:
        size = tuple(config["size"])
    else:
        size = tuple(size)
        if size == tuple(config["size"]):
            return config
        config = {**config, "size": size}
    if size not in RL_TRAINING_CONFIG_BY_SIZE:
        return config
    return {**config, **deepcopy(RL_TRAINING_CONFIG_BY_SIZE[size])}

rl_training_config = {
    "piece_based": True,
    "learned_end": False,
    "limit_intensity": True,
    "occupancy_channel_only": True,
    "window_size": 150,
    "crop_size": (11, 11, 11),
    "max_backtracks": 400,
    "target_ranges": TARGET_RANGES,
    "active_target_names": tuple(target.name for target in TARGET_RANGES if target.active),
    "target_intensity_buckets": INTENSITY_TARGET_BUCKETS,
    "max_mode_target_loss_scales": MAX_MODE_TARGET_LOSS_SCALES,
    "closure_terminal_bonus": 10.0,
    "target_quality_reward_weight": 1.0,
    "target_quality_closure_power": 6.0,
    "target_quality_min_closure_multiplier": 0.0,
    "target_terminal_reward_quality_power": 6.0,
    "target_low_intensity_terminal_success_bonus": 5.0,
    "target_high_intensity_terminal_success_bonus": 5.0,
    "backtrack_action_penalty": 0.005,
    "sparse_observation_only": True,
    "max_sparse_coords": 500,
}

trackrl_training_config = apply_rl_training_size_overrides({
    **rl_training_config,
    "size": StepwiseTargetGridCoasterEnv3.GRID_SIZE,
    "occupancy_channel_only": False,
    "linear_reward": True,
    "env": StepwiseTargetGridCoasterEnv3,
    "dist_to_station": False,
})

model_training_config = {
    "default": {
        "min_dataset_track_len": 50,
        "max_dataset_track_len": 500,
        "piece_based": True,
        "learned_end": False,
        "track_loading_threads": 8,
    },
    "HierarchicalMarkovTrackGen": {
        "window_size": 32,
    },
    "MLTrackGen": {
        "num_epochs": 100,
        "window_size": 150,
        "batch_size": 128,
        "dropout": 0.1,
        "crop_window": (30, 30, 30),
        "architecture": "all_components",
        "occupancy_channel_only": False,
        "sequence_final_token": True,
        "spatial_mean_pooling": False,
    },
    "RLTrackGen3": trackrl_training_config,
    "RLClosureGen2": {
        **rl_training_config,
        "dist_to_station": True,
        "strict_station_return": True,
        "station_mode_min_length_ratio": 0.5,
        "raw_norm_log_interval": 0,
        "target_quality_closure_power": 2.0,
        "target_terminal_reward_quality_power": 2.0,
        "target_length_reward_power": 2.0,
        "sparse_coord_overflow_penalty": 10.0,
        "astar_completion_bounds_margin": 64.0,
        "astar_completion_max_expansions": 700,
        "astar_completion_heuristic_weight": 1.5,
        "closure_phase_start_ratio": 0.75,
        "force_station_mode_in_closure_phase": True,
        "build_requires_astar_in_closure_phase": True,
        "size": RLClosureGen2.GRID_SIZE,
        "window_size": trackrl_training_config["window_size"],
        "min_track_coords": trackrl_training_config["min_track_coords"],
        "max_track_coords": 200,
        "num_tracks_to_generate": 1000,
        "target_weights": {"intensity_ratio": 5.0},
        "target_intensity_bucket_sampling": trackrl_training_config["target_intensity_bucket_sampling"],
        "occupancy_channel_only": False,
        "env": RLClosureGen2,
    }
}

model_generation_config = {
    "default": {
        "size": (40, 18, 35),
        "max_track_coords": 262,
        #"min_track_coords": 120, #150,
        "num_tracks_to_generate": 500, #1000,
        "scenery": False,
        "num_generation_threads": 8,
        "rct_bridge": True,
        "limit_flats": False,
        "random_invalid_pieces": False,
        "chain_lift_flat_continuation": True,
        "validate_speed_preview_transitions": True,
        "use_openrct_vehicle_physics": True,
        "split_forced_descent_drops": True,
        "limit_intensity": True,
    },
    "HierarchicalMarkovTrackGen": {
        "bounded": True,
    },
    "MLTrackGen": {
        "bounded": True,
        "sampling_config": {"temperature": 1, "top_k": 0},
    },
    "RLTrackGen3": {},
    "RLClosureGen2": {},
}

for model_name, generation_config in model_generation_config.items():
    generation_config.update(model_training_config["default"])
    if model_name != "default":
        generation_config.update(model_training_config.get(model_name, {}))

trackrl_training_env_config = {
    **env_config,
    **model_generation_config["default"],
    **model_training_config["RLTrackGen3"],
}

trackrl_generation_env_config = {
    **trackrl_training_env_config,
    **model_generation_config["RLTrackGen3"],
}

def generation_config_for_size(size=None, *, model_name="RLTrackGen3"):
    assert model_name == "RLTrackGen3", model_name
    config = deepcopy(trackrl_generation_env_config)
    if size is None:
        return config
    return apply_rl_training_size_overrides(config, size)

trackrl_closure_training_env_config = {
    **env_config,
    **model_generation_config["default"],
    **model_training_config["RLClosureGen2"],
}

trackrl_closure_generation_env_config = {
    **trackrl_closure_training_env_config,
    **model_generation_config["RLClosureGen2"],
}


def build_run_config(model_class_name, mode, *, overrides=None, presets=None, pending_track_ids=None, skip_metrics=False, test_mode=False):
    overrides = overrides or {}
    if model_class_name == "default":
        training_model, generation_model = {}, {}
    elif presets is not None:
        training_model, generation_model = presets
    else:
        training_model = model_training_config.get(model_class_name, {})
        generation_model = model_generation_config.get(model_class_name, {})
    model_overrides = overrides.get("training_model", {})
    training_args = {
        **model_training_config["default"], **overrides.get("training_default", {}),
        **training_model, **model_overrides,
    }
    generation_args = {}
    for settings in (
        model_generation_config["default"], overrides.get("generation_default", {}),
        generation_model, overrides.get("generation_model", {}),
    ):
        sampling = generation_args.get("sampling_config")
        generation_args.update(settings)
        if isinstance(sampling, dict) and isinstance(settings.get("sampling_config"), dict):
            generation_args["sampling_config"] = {**sampling, **settings["sampling_config"]}
    generation_args.update(training_args)

    if model_class_name == "MLTrackGen":
        training_args = resolve_mltrackgen_config(training_args)
        generation_args = resolve_mltrackgen_config(generation_args)

    return {
        "model_class_name": model_class_name,
        "modes": [mode] if isinstance(mode, str) else list(mode),
        "training_args": deepcopy(training_args),
        "generation_args": deepcopy(generation_args),
        "env_config": deepcopy({**env_config, **overrides.get("env_config", {})}),
        "rl_generation_env_config": deepcopy({
            **trackrl_generation_env_config, **overrides.get("rl_generation_env_config", {}),
        }),
        "runtime_args": {
            "pending_track_ids": deepcopy(pending_track_ids),
            "skip_metrics": skip_metrics,
            "test_mode": test_mode,
        },
    }
