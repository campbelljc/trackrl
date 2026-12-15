# trackrl

"""Weight filenames, checkpoint selection, and loading for supervised and RL models."""

import os
import re
import sys
import csv
import math
import hashlib
from pathlib import Path

MAX_MODEL_ARTIFACT_COMPONENT_LENGTH = 220

def weights_exist(prefix):
    candidates = (
        prefix,
        prefix + ".index",
        prefix + ".weights.h5",
    )
    return any(os.path.exists(path) for path in candidates)

def load_weights_with_fallback(model, *prefixes):
    for prefix in prefixes:
        if weights_exist(prefix):
            status = model.load_weights(prefix)
            if hasattr(status, "expect_partial"):
                status.expect_partial()
            print(f"Loaded model weights from {prefix}")
            return
    raise FileNotFoundError(f"Could not find weights for any of: {prefixes}")

def with_model_artifact_suffix(weights_name, suffix):
    if suffix is None:
        return weights_name
    suffix = str(suffix).strip()
    if not suffix:
        raise ValueError("model_artifact_suffix must not be empty")
    if re.fullmatch(r"[A-Za-z0-9_.=-]+", suffix) is None:
        raise ValueError(
            "model_artifact_suffix may contain only letters, numbers, "
            "underscore, period, equals, and hyphen"
        )
    return f"{weights_name}_{suffix}"

def model_artifact_dir(weights_name, *, create=False):
    directory = os.path.join("models", weights_name)
    if create:
        os.makedirs(directory, exist_ok=True)
    return directory

def model_artifact_prefix(weights_name, model_dir=None):
    if model_dir is None:
        model_dir = model_artifact_dir(weights_name)
    return os.path.join(model_dir, weights_name)

def load_model_weights(model, weights_name, model_prefix=None):
    if model_prefix is None:
        model_prefix = model_artifact_prefix(weights_name)
    load_weights_with_fallback(
        model,
        model_prefix,
        model_prefix + "_TEST",
        weights_name,
        weights_name + "_TEST",
    )

def training_report_artifact_name(prefix):
    artifact_name = os.path.basename(prefix)
    max_base_chars = 220
    if len(artifact_name) <= max_base_chars:
        return artifact_name
    digest = hashlib.sha256(artifact_name.encode("utf-8")).hexdigest()[:12]
    retained_chars = max_base_chars - len(digest) - 1
    return f"{artifact_name[:retained_chars]}_{digest}"

def safe_model_artifact_name(weights_name):
    weights_name = str(weights_name)
    if len(weights_name.encode("utf-8")) <= MAX_MODEL_ARTIFACT_COMPONENT_LENGTH:
        return weights_name
    digest = hashlib.sha256(weights_name.encode("utf-8")).hexdigest()[:12]
    shortened = f"{weights_name[:120]}_{digest}_{weights_name[-85:]}"
    assert len(shortened.encode("utf-8")) <= MAX_MODEL_ARTIFACT_COMPONENT_LENGTH, shortened
    return shortened

def mltrackgen_weights_name(generator):
    crop_label = "x".join(str(value) for value in generator.grid_bound)
    architecture = generator.architecture
    legacy_name = "global_sequence_last_piece" if architecture == "all_components" else architecture
    prefix = (
        f"MLTrackGen_weights_seq{generator.sequence_window_size}_crop{crop_label}"
        "_learned_end=False_speed=False_physics_output=False_predict_targets=False"
        f"_occupancy_channel_only={generator.occupancy_channel_only}"
        f"_architecture={legacy_name}_action_head=linear_action_head_cw=1"
    )
    if not generator.piece_based:
        prefix += "_targets=segments"
    prefix += "_de=1_loss=continuation_only"
    labels = []
    if architecture in ("all_components", "global_only"):
        labels.append("attaniso")
    if architecture in ("all_components", "last_piece_identity_only"):
        labels.append("lastid")
    if architecture in ("all_components", "global_only"):
        labels.extend(("tipctx", "endxyzctx"))
    if generator.sequence_final_token:
        labels.append("finaltoken")
    if generator.spatial_mean_pooling:
        labels.append("spmean")
    if generator.condition_spatial_query:
        labels.append("seqquery")
    if labels:
        prefix += "_sp=" + "-".join(labels)
    if architecture in ("all_components", "sequence_only"):
        prefix += "_sa=4"
    return safe_model_artifact_name(prefix)

def latest_ppo_experiment_dir(restore_dirs):
    experiments = (
        path
        for root in restore_dirs
        for path in root.glob("PPO_*")
        if path.is_dir()
    )
    return max(experiments, key=lambda path: path.stat().st_mtime, default=None)

def find_latest_checkpoint(runs_dir):
    checkpoints = [path for path in Path(runs_dir).rglob("checkpoint_*") if path.is_dir()]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint_* directories found under {runs_dir}")
    return max(checkpoints, key=lambda path: path.stat().st_mtime)

def checkpoint_id(checkpoint_path):
    checkpoint = Path(checkpoint_path)
    return f"{checkpoint.parent.name}-{checkpoint.name}"

def checkpoint_sort_key(checkpoint_path):
    suffix = Path(checkpoint_path).name.rsplit("_", 1)[-1]
    if suffix.isdigit():
        return int(suffix)
    return -1

def _trial_progress_files(runs_dir):
    runs_path = Path(runs_dir).expanduser()
    progress_paths = [
        path
        for path in runs_path.rglob("progress.csv")
        if list(path.parent.glob("checkpoint_*"))
    ]
    if not progress_paths:
        raise FileNotFoundError(f"No progress.csv files with checkpoint_* directories found under {runs_dir}")
    return progress_paths

def latest_trial_dir_with_checkpoints(runs_dir):
    def trial_mtime(progress_path):
        checkpoint_mtimes = [
            checkpoint.stat().st_mtime
            for checkpoint in progress_path.parent.glob("checkpoint_*")
            if checkpoint.is_dir()
        ]
        checkpoint_mtimes.append(progress_path.stat().st_mtime)
        return max(checkpoint_mtimes)

    return max(_trial_progress_files(runs_dir), key=trial_mtime).parent

def progress_rows_with_reward(progress_csv, reward_metric, default_iteration=0, require_finite_reward=True):
    rows = []
    with open(progress_csv, newline="") as f:
        for row in csv.DictReader(f):
            reward_raw = row.get(reward_metric)
            timestamp_raw = row.get("timestamp")
            iteration_raw = row.get("training_iteration")
            if reward_raw in (None, "") or timestamp_raw in (None, ""):
                continue
            try:
                reward = float(reward_raw)
                timestamp = float(timestamp_raw)
                iteration = (
                    int(float(iteration_raw))
                    if iteration_raw not in (None, "")
                    else int(default_iteration)
                )
            except (TypeError, ValueError):
                continue
            if require_finite_reward and not math.isfinite(reward):
                continue
            rows.append({"reward": reward, "timestamp": timestamp, "training_iteration": iteration})
    if not rows:
        raise ValueError(f"No usable {reward_metric} rows found in {progress_csv}")
    return rows

def progress_row_for_checkpoint(checkpoint, progress_rows):
    checkpoint_time = checkpoint.stat().st_mtime
    eligible_rows = [row for row in progress_rows if row["timestamp"] <= checkpoint_time + 1.0]
    if eligible_rows:
        return max(eligible_rows, key=lambda row: row["timestamp"])
    return min(progress_rows, key=lambda row: abs(row["timestamp"] - checkpoint_time))

def _best_reward_checkpoint(progress_files, reward_metric, use_training_iteration_tiebreaker, default_iteration, require_finite_reward, search_label, search_dir):
    candidates = []
    for progress_csv in progress_files:
        rows = progress_rows_with_reward(
            progress_csv, reward_metric, default_iteration, require_finite_reward,
        )
        for checkpoint in progress_csv.parent.glob("checkpoint_*"):
            if checkpoint.is_dir():
                row = progress_row_for_checkpoint(checkpoint, rows)
                candidates.append((checkpoint, row))

    if not candidates:
        raise FileNotFoundError(f"No checkpoint_* directories found under {search_dir}")

    def rank(candidate):
        checkpoint, row = candidate
        iteration = row["training_iteration"] if use_training_iteration_tiebreaker else 0
        return row["reward"], iteration, checkpoint_sort_key(checkpoint)

    checkpoint, row = max(candidates, key=rank)
    print(
        f"Selected checkpoint with highest reward in {search_label}: "
        f"{checkpoint} ({reward_metric}={row['reward']:.6g}, "
        f"training_iteration={row['training_iteration']})"
    )
    return checkpoint

def find_best_reward_checkpoint_in_latest_run(runs_dir, reward_metric="env_runners/episode_return_mean", run_label="RLTrackGen3", use_training_iteration_tiebreaker=False, default_iteration=0, require_finite_reward=True):
    trial_dir = latest_trial_dir_with_checkpoints(runs_dir)
    return _best_reward_checkpoint(
        [trial_dir / "progress.csv"], reward_metric, use_training_iteration_tiebreaker,
        default_iteration, require_finite_reward, f"latest {run_label} run", trial_dir,
    )

def find_best_reward_checkpoint_in_dir(model_dir, reward_metric="env_runners/episode_return_mean", run_label="RLTrackGen3", use_training_iteration_tiebreaker=False, default_iteration=0, require_finite_reward=True):
    return _best_reward_checkpoint(
        _trial_progress_files(model_dir), reward_metric, use_training_iteration_tiebreaker,
        default_iteration, require_finite_reward, f"{run_label} directory", model_dir,
    )

def resolve_checkpoint_path(checkpoint_or_model_dir, run_label="RLTrackGen3"):
    checkpoint_path = Path(checkpoint_or_model_dir).expanduser().resolve()
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"Checkpoint or model directory does not exist: {checkpoint_path}")
    if checkpoint_path.name.startswith("checkpoint_"):
        return checkpoint_path
    return find_best_reward_checkpoint_in_dir(
        checkpoint_path,
        run_label=run_label,
    ).expanduser().resolve()

def _checkpoint_python_versions(checkpoint_dir):
    state_path = os.path.join(checkpoint_dir, "algorithm_state.pkl")
    if not os.path.exists(state_path):
        return set()

    with open(state_path, "rb") as state_file:
        state_bytes = state_file.read()

    versions = set()
    patterns = [
        rb"python(?P<major>\d+)\.(?P<minor>\d+)",
        rb"Python (?P<major>\d+)\.(?P<minor>\d+)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, state_bytes, flags=re.IGNORECASE):
            versions.add((int(match.group("major")), int(match.group("minor"))))
    return versions

def _checkpoint_python_version_error(checkpoint_dir, versions):
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    saved = ", ".join(f"{major}.{minor}" for major, minor in sorted(versions))
    return (
        f"RLlib checkpoint {checkpoint_dir} appears to have been written with "
        f"Python {saved}, but this process is running Python {current}. "
        "RLlib checkpoints contain pickled Python code objects and must be "
        "loaded with the same Python minor version used during training. "
        "Use a Python/Ray environment matching the checkpoint, or recreate the "
        "checkpoint from the original environment in a version-neutral format."
    )

def validate_checkpoint_python_version(checkpoint_dir):
    versions = _checkpoint_python_versions(checkpoint_dir)
    current = (sys.version_info.major, sys.version_info.minor)
    if versions and current not in versions:
        raise RuntimeError(_checkpoint_python_version_error(checkpoint_dir, versions))

def shutdown_ray_runtime():
    import ray

    if ray.is_initialized():
        ray.shutdown()

def load_algo_cpu(checkpoint_dir: str):
    checkpoint_dir = os.path.abspath(os.path.expanduser(checkpoint_dir))
    validate_checkpoint_python_version(checkpoint_dir)
    from rl_module import TrackRLTorchRLModule

    module_dir = os.path.join(
        checkpoint_dir,
        "learner_group",
        "learner",
        "rl_module",
        "default_policy",
    )
    assert os.path.isdir(module_dir), (
        "Expected a Ray 2.56 default-policy RLModule checkpoint at "
        f"{module_dir}"
    )
    module = TrackRLTorchRLModule.from_checkpoint(module_dir)
    module.to("cpu")
    module.eval()
    print(f"Loaded Ray 2.56 RLModule checkpoint from {module_dir}")
    return module
