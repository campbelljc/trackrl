# trackrl

import os
import sys
import platform
from pathlib import Path
from copy import deepcopy
from datetime import datetime

os.environ.setdefault("RAY_DEDUP_LOGS_SKIP_REGEX", r"Not importing TensorFlow( Probability)? for test purposes")

if "macOS" in platform.platform() and "cluster" not in sys.argv:
    os.environ.setdefault("TRACKRL_TORCH_DEVICE", "cpu")

import torch
from ray import tune
from ray.tune import Stopper
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from openrct2 import BLOCK_PIECES
from callbacks import MyCallback
from rl_module import TrackRLTorchRLModule
from rl_learner import TrackRLTorchPPOLearner
from model_checkpoints import latest_ppo_experiment_dir
from target_features import TARGET_INTENSITY_FEATURE_INDEX
from env_config import NUM_GPUS, apply_rl_training_size_overrides
from rl_policy import RL_LAST_PIECE_PROJECTION_DIM, default_ml_model_config
from gen_envs.targets import normalized_intensity_bucket_threshold

PROJECT_ROOT = Path(__file__).resolve().parent
TENSORBOARD_LINK_ROOT = Path.home() / "ray_results_trackrl"
TARGET_INTENSITY_BUCKET_SAMPLING_ENV = "TRACKRL_TARGET_INTENSITY_BUCKET_SAMPLING"

def parse_size_env(value):
    parts = str(value).lower().replace(",", "x").split("x")
    assert len(parts) == 3, "TRACKRL_SIZE must have three dimensions, for example 20x20x20"
    size = tuple(int(part.strip()) for part in parts)
    assert all(part > 0 for part in size), f"TRACKRL_SIZE must be positive: {size}"
    return size

def make_training_env_config(base_training_env_config, raw_norm_log_dir, *, apply_size_defaults=True):
    training_env_config = {
        **deepcopy(base_training_env_config),
        "log_dir": str(raw_norm_log_dir),
        "raw_norm_log_interval": 0,
    }
    size_override = os.environ.get("TRACKRL_SIZE")
    if size_override:
        size = parse_size_env(size_override)
        if apply_size_defaults:
            training_env_config = apply_rl_training_size_overrides(training_env_config, size)
        else:
            training_env_config["size"] = size

    target_intensity_bucket_sampling = os.environ.get(TARGET_INTENSITY_BUCKET_SAMPLING_ENV)
    if target_intensity_bucket_sampling:
        training_env_config["target_intensity_bucket_sampling"] = target_intensity_bucket_sampling

    assert len(tuple(training_env_config["size"])) == 3
    return training_env_config

def make_training_paths(model_name):
    training_runs_dir = PROJECT_ROOT / "models" / model_name / "training_runs"
    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    raw_norm_log_dir = training_runs_dir / "raw_norm_logs" / run_stamp
    return training_runs_dir, run_stamp, raw_norm_log_dir

def ensure_training_log_dirs(model_name, training_runs_dir, raw_norm_log_dir):
    training_runs_dir.mkdir(parents=True, exist_ok=True)
    raw_norm_log_dir.mkdir(parents=True, exist_ok=True)
    TENSORBOARD_LINK_ROOT.mkdir(parents=True, exist_ok=True)

    link_path = TENSORBOARD_LINK_ROOT / model_name
    if link_path.is_symlink():
        if link_path.resolve() == training_runs_dir.resolve():
            return
        return
    if link_path.exists():
        return
    try:
        os.symlink(training_runs_dir, link_path)
    except OSError:
        pass

def candidate_restore_dirs(training_runs_dir):
    return [training_runs_dir, TENSORBOARD_LINK_ROOT]

def _print_torch_runtime_report():
    requested = str(os.environ.get("TRACKRL_TORCH_DEVICE", "") or "").strip().lower() or "<unset>"
    mps_built = False
    mps_available = False
    if hasattr(torch.backends, "mps"):
        mps_built = bool(torch.backends.mps.is_built())
        mps_available = bool(torch.backends.mps.is_available())
    print(
        "Torch runtime preflight: "
        f"TRACKRL_TORCH_DEVICE={requested}, "
        f"torch.backends.mps.is_built()={mps_built}, "
        f"torch.backends.mps.is_available()={mps_available}, "
        f"RLlib num_gpus={NUM_GPUS}")
    if requested == "mps":
        print(
            "Torch runtime preflight note: TrackRL's custom Ray 2.56 Learner will "
            "place its training module and learner batches on MPS; EnvRunner "
            "inference modules remain on CPU")

def build_custom_model_config(training_env_config, model_config_overrides=None, learned_end=None):
    rl_env_class = training_env_config["env"]
    if learned_end is None:
        learned_end = training_env_config.get("learned_end", False)
    assert not bool(learned_end), "TrackRL config does not support learned_end; use action modes for stopping"
    assert hasattr(rl_env_class, "MODE_IDS"), f"{rl_env_class.__name__} must define MODE_IDS for TrackRL"
    mode_ids = rl_env_class.MODE_IDS
    stop_mode_index = mode_ids.get("stop", -1)
    use_station_action_mode = "build_towards_station" in mode_ids
    assert not (use_station_action_mode and stop_mode_index >= 0), f"{rl_env_class.__name__} cannot use both station action mode and stop mode"

    intensity_bucket_threshold = normalized_intensity_bucket_threshold(
        training_env_config["target_intensity_buckets"],
        feature_ranges=training_env_config.get("target_feature_ranges")
    )

    custom_model_config = {
        "num_actions": rl_env_class.num_actions,
        "num_grid_channels": rl_env_class.num_grid_channels,
        "grid_size": tuple(training_env_config["size"]),
        "crop_size": tuple(training_env_config["crop_size"]),
        "window_size": training_env_config["window_size"],
        "action_feat_matrix_source": str(rl_env_class.ENV_LABEL),
        "learned_end": False,
        "occupancy_channel_only": training_env_config.get("occupancy_channel_only", True),
        "num_modes": len(mode_ids),
        "stop_mode_index": stop_mode_index,
        "use_station_action_mode": use_station_action_mode,
        "use_intensity_bucket_value_heads": True,
        "intensity_bucket_flat_index": TARGET_INTENSITY_FEATURE_INDEX,
        "intensity_bucket_threshold": intensity_bucket_threshold,
        "use_intensity_bucket_policy_heads": True,
    }
    if model_config_overrides is not None:
        custom_model_config.update(model_config_overrides)
    assert not (
        bool(custom_model_config["use_station_action_mode"])
        and int(custom_model_config["stop_mode_index"]) >= 0), "TrackRL config cannot use both station action mode and stop mode"
    return custom_model_config

def build_ppo_config(training_env_config, num_rollout_workers, model_config_overrides=None, learned_end=None, *, module_class):
    rl_env_class = training_env_config["env"]
    torch_compile_learner = str(os.environ.get("TRACKRL_TORCH_COMPILE_LEARNER", "1")).strip().lower() not in {"0", "false", "no", "off"}
    if training_env_config.get("time_linear_reward", False):
        assert training_env_config.get("time_linear_shaping_gamma", 1.0) == 1.0, "Elapsed-time reward shaping must match PPO gamma=1.0"
    custom_model_config = build_custom_model_config(training_env_config, model_config_overrides=model_config_overrides, learned_end=learned_end)
    
    return (
        PPOConfig()
        .training(
            gamma=1.0,
            lambda_=0.95,
            clip_param=0.3,
            lr=0.0003,
            num_epochs=7,
            minibatch_size=1000,
            train_batch_size_per_learner=24000,
            entropy_coeff=0.005,
            vf_loss_coeff=1.2,
            vf_clip_param=100,
            kl_coeff=0.16,
            kl_target=0.02)
        .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
        .environment(rl_env_class, env_config=training_env_config, disable_env_checking=True)
        .framework(
            "torch",
            torch_compile_learner=torch_compile_learner,
            torch_compile_learner_what_to_compile="forward_train",
            torch_compile_learner_dynamo_backend="inductor",
            torch_compile_learner_dynamo_mode="reduce-overhead")
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=module_class,
                model_config={
                    "custom_model_config": custom_model_config,
                }))
        .env_runners(
            num_env_runners=num_rollout_workers,
            num_envs_per_env_runner=1,
            num_cpus_per_env_runner=0.5,
            batch_mode="truncate_episodes",
            rollout_fragment_length="auto",
            sample_timeout_s=300)
        .callbacks(MyCallback)
        .learners(num_learners=0, num_gpus_per_learner=NUM_GPUS, learner_class=TrackRLTorchPPOLearner)
        .fault_tolerance(
            restart_failed_env_runners=False,
            max_num_env_runner_restarts=0,
            restart_failed_sub_environments=False))

def build_trackrl_custom_model_config(training_env_config, model_config_overrides=None):
    action_mode_overrides = {
        "stop_mode_index": 2,
        "use_station_action_mode": False,
        "last_piece_projection_dim": RL_LAST_PIECE_PROJECTION_DIM,
        "condition_spatial_query": False,
    }
    if model_config_overrides is not None:
        action_mode_overrides.update(model_config_overrides)
    custom_model_config = build_custom_model_config(training_env_config, model_config_overrides=action_mode_overrides)
    ml_model_config = default_ml_model_config()
    if training_env_config["occupancy_channel_only"]:
        raise ValueError("The thesis RL encoder requires the full occupied-voxel features")
    if model_config_overrides is not None:
        for key, value in model_config_overrides.get("ml_model_config", {}).items():
            if key not in ml_model_config or value != ml_model_config[key]:
                raise ValueError(f"Unsupported thesis RL encoder setting: {key}={value!r}")

    custom_model_config.update({
        "num_piece_actions": len(BLOCK_PIECES),
        "grid_size": tuple(training_env_config["size"]),
        "ml_model_config": ml_model_config,
    })
    return custom_model_config

def build_trackrl_ppo_config(training_env_config, num_rollout_workers, model_config_overrides=None, module_class=TrackRLTorchRLModule):
    custom_model_config = build_trackrl_custom_model_config(training_env_config, model_config_overrides=model_config_overrides)
    return build_ppo_config(training_env_config, num_rollout_workers, model_config_overrides=custom_model_config, module_class=module_class)

class TrackRLTrainingStopper(Stopper):
    """Stop TrackRL runs without requiring every metric in every result."""

    def __init__(self, max_training_iterations=120000, max_sampled_env_steps=2400000, target_episode_return=60000.0):
        self.max_training_iterations = int(max_training_iterations)
        self.max_sampled_env_steps = int(max_sampled_env_steps)
        self.target_episode_return = float(target_episode_return)

    @staticmethod
    def _result_value(result, path):
        if path in result:
            return result[path]
        value = result
        for component in path.split("/"):
            if not isinstance(value, dict) or component not in value:
                return None
            value = value[component]
        return value

    def __call__(self, trial_id, result):
        del trial_id
        criteria = (
            ("training_iteration", self.max_training_iterations),
            ("env_runners/num_env_steps_sampled_lifetime", self.max_sampled_env_steps),
            ("env_runners/episode_return_mean", self.target_episode_return))
        for metric_name, threshold in criteria:
            value = self._result_value(result, metric_name)
            if value is not None and float(value) >= threshold:
                return True
        return False

    def stop_all(self):
        return False

def run_training(config, training_runs_dir, restore_dirs, run_name=None):
    if not any("restore" in arg for arg in sys.argv) and not any("test_run" in arg for arg in sys.argv):
        tuner = tune.Tuner(
            PPO,
            param_space=config.to_dict(),
            run_config=tune.RunConfig(
                name=run_name,
                stop=TrackRLTrainingStopper(),
                verbose=2,
                storage_path=str(training_runs_dir),
                checkpoint_config=tune.CheckpointConfig(checkpoint_frequency=5, checkpoint_at_end=True)),
            tune_config=tune.TuneConfig(reuse_actors=True))
        return tuner.fit()

    folder = latest_ppo_experiment_dir(restore_dirs)
    if folder is None:
        print("No folders found.")
        raise SystemExit(1)
    print("Restoring from folder:", folder)
    restored = tune.Tuner.restore(
        path=str(folder),
        trainable=PPO,
        resume_unfinished=True,
        resume_errored=True)
    print(f"Loaded Ray Tune checkpoint from {folder}")
    return restored.fit()

def launch_training(model_name, config, training_runs_dir, raw_norm_log_dir, run_name=None):
    ensure_training_log_dirs(model_name, training_runs_dir, raw_norm_log_dir)
    _print_torch_runtime_report()
    return run_training(config, training_runs_dir, candidate_restore_dirs(training_runs_dir), run_name=run_name)
