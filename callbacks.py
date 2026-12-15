# trackrl

import math

import torch
import numpy as np
from ray.rllib.algorithms.callbacks import DefaultCallbacks

from gen_envs.targets import INTENSITY_BUCKETS

class MyCallback(DefaultCallbacks):
    def on_episode_end(self, *, episode, env_index, env=None, env_runner=None, metrics_logger=None, **kwargs):
        if hasattr(env, "envs") and env.envs:
            env = env.envs[min(env_index, len(env.envs) - 1)]
        if hasattr(env, "unwrapped"):
            env = env.unwrapped
        metrics = {}
        self._collect_episode_info(episode.get_infos(-1), env, metrics)
        self._add_episode_metrics(env, metrics)
        if metrics_logger is not None:
            window = self._episode_metric_window(env_runner)
            for name, value in metrics.items():
                metrics_logger.log_value(name, value, window=window)
                metrics_logger.log_value(f"{name}_min", value, reduce="min", window=window)
                metrics_logger.log_value(f"{name}_max", value, reduce="max", window=window)

    @staticmethod
    def _collect_episode_info(values, env, metrics):
        if not values and hasattr(env, "_get_info"):
            values = env._get_info()
        for name, val in (values or {}).items():
            if name == "matrix" or "action_mask" in name:
                continue
            try:
                arr = np.asarray(val)
                if arr.size == 1 and np.issubdtype(arr.dtype, np.number):
                    metrics[name] = float(arr.item())
            except (TypeError, ValueError):
                continue

    def _add_episode_metrics(self, env, metrics):
        closed_by_policy = metrics.get("closed_by_policy", 0.0) >= 0.5
        closed = metrics.get("closed", float(closed_by_policy)) >= 0.5
        if closed and "target_quality" in metrics:
            metrics["closed_target_quality"] = metrics["target_quality"]
        if "low_intensity_episode_count" not in metrics:
            return

        bucket = next((name for name in INTENSITY_BUCKETS if metrics[f"{name}_intensity_episode_count"]), None)
        for name in INTENSITY_BUCKETS:
            prefix = f"{name}_intensity"
            in_bucket = bucket == name
            closed_in_bucket = closed and in_bucket
            metrics[f"{prefix}_closed_count"] = float(closed_in_bucket)
            for suffix in ("target_quality", "bucket_success", "bucket_score"):
                metrics[f"closed_{prefix}_{suffix}_sum"] = metrics[f"{prefix}_{suffix}_sum"] if closed_in_bucket else 0.0

        target_ranges = env.target_ranges if hasattr(env, "target_ranges") else ()
        for target in target_ranges:
            key = target.name
            if closed and key in metrics:
                metrics[f"closed_{key}"] = metrics[key]
            if f"{key}_error" not in metrics:
                continue
            error = metrics[f"{key}_error"]
            for name in INTENSITY_BUCKETS:
                prefix = f"closed_{name}_intensity"
                in_closed_bucket = closed and name == bucket
                metrics[f"{prefix}_{key}_error_sum"] = error if in_closed_bucket else 0.0
                metrics[f"{prefix}_{key}_sum"] = metrics.get(key, 0.0) if in_closed_bucket else 0.0
            if bucket in INTENSITY_BUCKETS:
                metrics[f"{bucket}_intensity_{key}_error"] = error
                if closed:
                    metrics[f"closed_{bucket}_intensity_{key}_error"] = error
                    if key in metrics:
                        metrics[f"closed_{bucket}_intensity_{key}"] = metrics[key]
        if bucket in INTENSITY_BUCKETS:
            prefix = f"{bucket}_intensity"
            metrics[f"{prefix}_target_quality"] = metrics.get("target_quality", 0.0)
            metrics[f"{prefix}_closed_by_policy"] = float(closed_by_policy)
            metrics[f"{prefix}_closed_with_astar"] = float(metrics.get("closed_with_astar", 0.0) >= 0.5)
            if closed and "target_quality" in metrics:
                metrics[f"closed_{prefix}_target_quality"] = metrics["target_quality"]

    @staticmethod
    def _episode_metric_window(env_runner):
        if env_runner is None:
            return 100
        runner_config = env_runner.config
        smoothing_episodes = int(runner_config.metrics_num_episodes_for_smoothing)
        num_env_runners = int(runner_config.num_env_runners or 1)
        return max(1, math.ceil(smoothing_episodes / num_env_runners))

    def on_train_result(self, *, algorithm, result: dict, **kwargs):
        if "env_runners" in result:
            self._add_intensity_bucket_metrics(result["env_runners"])
        self._report_gpu_memory(result)
        self._check_parameters(algorithm.get_module().network)

    @staticmethod
    def _check_parameters(model):
        for name, param in model.named_parameters():
            if torch.isnan(param.detach()).any().item():
                raise ValueError(f"NaN detected in {name}")

    @staticmethod
    def _report_gpu_memory(result: dict):
        if not torch.cuda.is_initialized():
            return

        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        gib = 1024 ** 3
        allocated = torch.cuda.max_memory_allocated(device) / gib
        reserved = torch.cuda.max_memory_reserved(device) / gib

        metrics = result.setdefault("gpu_memory", {})
        metrics["peak_allocated_gib"] = allocated
        metrics["peak_reserved_gib"] = reserved
        print(f"GPU memory peak since process start: allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB", flush=True)

    @staticmethod
    def _add_intensity_bucket_metrics(metrics, mean_suffix=""):
        def add_ratio(output, numerator, denominator):
            total = metrics.get(numerator + mean_suffix)
            count = metrics.get(denominator + mean_suffix)
            if total is not None and count is not None and count > 0:
                metrics[output] = float(total) / float(count)

        for bucket in INTENSITY_BUCKETS:
            prefix = f"{bucket}_intensity"
            episodes = f"{prefix}_episode_count"
            add_ratio(f"{prefix}_mean", f"{prefix}_intensity_ratio_sum", episodes)
            for group, count in ((prefix, episodes), (f"closed_{prefix}", f"{prefix}_closed_count")):
                add_ratio(f"{group}_bucket_success_rate", f"{group}_bucket_success_sum", count)
                add_ratio(f"{group}_bucket_score_mean", f"{group}_bucket_score_sum", count)

        high_intensity = metrics.get(f"closed_high_intensity_intensity_ratio{mean_suffix}")
        low_intensity = metrics.get(f"closed_low_intensity_intensity_ratio{mean_suffix}")
        if high_intensity is not None and low_intensity is not None:
            metrics["closed_high_low_intensity_ratio_separation"] = float(high_intensity) - float(low_intensity)
