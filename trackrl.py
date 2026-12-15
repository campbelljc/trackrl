# trackrl

import os
import sys

from trackrl_training import *
from env_config import *
from env_config import trackrl_training_env_config as base_trackrl_training_env_config
from env_config import trackrl_closure_training_env_config as base_trackrl_closure_training_env_config
from rl_rcpo_closure import RCPO_DEFAULTS, RCPOClosurePPOLearner, validate_rcpo_config

def make_closure_training_env_config(base_training_env_config, raw_norm_log_dir):
    training_env_config = make_training_env_config(
        {**base_trackrl_closure_training_env_config, **base_training_env_config},
        raw_norm_log_dir,
        apply_size_defaults=False)
    for key, default in RCPO_DEFAULTS.items():
        value = os.environ.get(f"TRACKRL_CLOSURE_{key.upper()}")
        if value is None:
            training_env_config.setdefault(key, default)
        elif key == "rcpo_closure_enabled":
            normalized = value.strip().lower()
            if normalized not in {"0", "1", "false", "true", "no", "yes", "off", "on"}:
                raise ValueError(f"Invalid boolean for TRACKRL_CLOSURE_{key.upper()}: {value}")
            training_env_config[key] = normalized in {"1", "true", "yes", "on"}
        else:
            training_env_config[key] = float(value)
    training_env_config.update(validate_rcpo_config(training_env_config))
    assert tuple(training_env_config["size"]) == training_env_config["env"].GRID_SIZE
    return training_env_config

def build_trackrl_closure_ppo_config(training_env_config, num_rollout_workers, *, sequence_self_attention_layers=4, condition_spatial_query=False):
    if (
        not isinstance(sequence_self_attention_layers, int)
        or isinstance(sequence_self_attention_layers, bool)
        or sequence_self_attention_layers < 0):
        raise ValueError("sequence_self_attention_layers must be a nonnegative integer")
    rl_env_class = training_env_config["env"]
    assert hasattr(rl_env_class, "closure_feature_dim"), f"{rl_env_class.__name__} must define closure_feature_dim"
    rcpo_config = validate_rcpo_config(training_env_config)
    model_config_overrides = {
        "stop_mode_index": -1,
        "use_station_action_mode": True,
        "closure_feature_dim": rl_env_class.closure_feature_dim,
        "condition_spatial_query": condition_spatial_query,
    }
    model_config_overrides["ml_model_config"] = {
        "sequence_self_attention_layers": sequence_self_attention_layers,
    }
    config = build_trackrl_ppo_config(
        training_env_config,
        num_rollout_workers,
        model_config_overrides=model_config_overrides)
    if rcpo_config["rcpo_closure_enabled"]:
        config.learners(learner_class=RCPOClosurePPOLearner)
    return config

def default_closure_config(raw_norm_log_dir=None):
    if raw_norm_log_dir is None:
        _, _, raw_norm_log_dir = make_training_paths("RLClosureGen2")
    env = make_closure_training_env_config(base_trackrl_closure_training_env_config, raw_norm_log_dir)
    return build_trackrl_closure_ppo_config(env, NUM_ROLLOUT_WORKERS)

def make_tune_run_name(run_stamp, *, closure=False, rcpo=False):
    suffix_key = "TRACKRL_CLOSURE_RUN_SUFFIX" if closure else "TRACKRL_RUN_SUFFIX"
    run_suffix = os.environ.get(suffix_key, "").strip()
    if rcpo:
        run_suffix = f"rcpo_{run_suffix}" if run_suffix else "rcpo"
    if not run_suffix:
        return None
    return f"PPO_{run_stamp}_{run_suffix}"

closure_run = __name__ == "__main__" and "--closure" in sys.argv[1:]
MODEL_NAME = "RLClosureGen2" if closure_run else "RLTrackGen3"
TRAINING_RUNS_DIR, RUN_STAMP, RAW_NORM_LOG_DIR = make_training_paths(MODEL_NAME)
if closure_run:
    config = default_closure_config(RAW_NORM_LOG_DIR)
else:
    trackrl_training_env_config = make_training_env_config(base_trackrl_training_env_config, RAW_NORM_LOG_DIR)
    config = build_trackrl_ppo_config(trackrl_training_env_config, NUM_ROLLOUT_WORKERS)

if __name__ == "__main__":
    results = launch_training(
        MODEL_NAME, config, TRAINING_RUNS_DIR, RAW_NORM_LOG_DIR,
        run_name=make_tune_run_name(RUN_STAMP, closure=closure_run, rcpo=config.env_config.get("rcpo_closure_enabled", False)),
    )
