# trackrl

import random
from collections.abc import Mapping
from typing import NamedTuple

from target_features import TARGET_FEATURE_NAMES, TARGET_FEATURE_RANGES, ride_target_values


class Target(NamedTuple):
    name: str
    min_val: float
    max_val: float
    active: bool
    weight: float
    uncapped: bool = False

    def max_mode_loss_scale(self, max_bucket, loss_scales):
        if not (max_bucket and self.active and loss_scales):
            return None
        assert self.name in loss_scales, f"Missing max_mode_target_loss_scales entry for {self.name}"
        scale = loss_scales[self.name]
        assert scale > 0.0, f"max_mode_target_loss_scales entry must be positive for {self.name}: {scale}"
        return scale

    def normalized_values(self, targets, actual_value, *, max_bucket, loss_scale):
        if loss_scale is not None:
            assert self.name in targets, f"Missing target value for {self.name}"
            return float(targets[self.name]) / loss_scale, float(actual_value) / loss_scale
        if self.min_val == self.max_val:
            reference = float(targets.get(self.name, self.max_val) if max_bucket else self.max_val)
            if reference == 0.0:
                return 1.0, 1.0 - float(actual_value)
            return 1.0, float(actual_value) / reference
        width = self.max_val - self.min_val
        return (targets[self.name] - self.min_val) / width, (actual_value - self.min_val) / width

    def scaled_range(self, length_proportion, scaling_range):
        if self.name == "dist_to_station":
            return self
        a, b = scaling_range
        return self._replace(
            min_val=a + (self.min_val * length_proportion) * (b - a),
            max_val=a + (self.max_val * length_proportion) * (b - a),
        )

def resolve_max_mode_target_loss_scales(mapping, size):
    if not mapping:
        return {}
    if any(name in mapping for name in TARGET_FEATURE_NAMES):
        return mapping

    if size is not None:
        size_tuple = tuple(int(part) for part in size)
        if size_tuple in mapping:
            return mapping[size_tuple]
        size_key = "x".join(map(str, size_tuple))
        if size_key in mapping:
            return mapping[size_key]
    return mapping.get("default", {})

def normalized_intensity_bucket_threshold(target_intensity_buckets, feature_ranges=None):
    assert "low" in target_intensity_buckets, "target_intensity_buckets must include low"
    assert "high" in target_intensity_buckets, "target_intensity_buckets must include high"
    low_bucket = target_intensity_buckets["low"]
    high_bucket = target_intensity_buckets["high"]
    assert "intensity_ratio" in low_bucket, "low bucket must include intensity_ratio"
    assert "intensity_ratio" in high_bucket, "high bucket must include intensity_ratio"

    low_intensity_max = float(low_bucket["intensity_ratio"][1])
    high_intensity_min = float(high_bucket["intensity_ratio"][0])
    midpoint = (low_intensity_max + high_intensity_min) / 2.0

    selected_feature_ranges = TARGET_FEATURE_RANGES if feature_ranges is None else feature_ranges
    feature_min, feature_max = selected_feature_ranges["intensity_ratio"]
    feature_denom = float(feature_max) - float(feature_min)
    assert feature_denom > 0.0, "intensity_ratio feature range must be positive"
    return ((midpoint / 100.0) - float(feature_min)) / feature_denom

def target_intensity_position(target_ranges, targets):
    intensity_range = next((target for target in target_ranges if target.name == "intensity_ratio"), None)
    if intensity_range is None or "intensity_ratio" not in targets:
        return 0.5
    intensity_target = targets["intensity_ratio"]
    if intensity_range.min_val == intensity_range.max_val:
        return 0.5
    return max(
        0.0,
        min(
            1.0,
            float(intensity_target - intensity_range.min_val)
            / float(intensity_range.max_val - intensity_range.min_val),
        ),
    )

INTENSITY_BUCKETS = ("low", "high", "max")


def add_intensity_bucket_sums(info, bucket, target_ranges, errors, intensity_ratio):
    sums = {
        "target_quality": info.get("target_quality", 0.0),
        "bucket_score": info.get("target_intensity_bucket_score", 0.0),
        "bucket_success": info.get("target_intensity_bucket_success", 0.0),
        "intensity_ratio": intensity_ratio,
    }
    for target in target_ranges:
        if target.name in errors:
            key = f"{target.name}_error"
            info[key] = float(errors[target.name])
            sums[key] = info[key]

    for name in INTENSITY_BUCKETS:
        prefix = f"{name}_intensity"
        in_bucket = name == bucket
        info[f"{prefix}_episode_count"] = float(in_bucket)
        info[f"{prefix}_closed_count"] = 0.0
        for key, value in sums.items():
            info[f"{prefix}_{key}_sum"] = value if in_bucket else 0.0


def intensity_bucket_code(target_intensity_bucket):
    codes = {"low": 0.0, "mid": 1.0, "high": 2.0, "max": 3.0}
    if target_intensity_bucket in codes:
        return codes[target_intensity_bucket]
    return -1.0

class TargetSampler:
    def __init__(self, target_range_overrides=None, target_weight_overrides=None, active_target_names=None, target_intensity_buckets=None, target_intensity_bucket_sampling="random", bucket_cycle_index=0):
        self.target_range_overrides = target_range_overrides or {}
        self.target_weight_overrides = target_weight_overrides or {}
        self.active_target_names = (
            {str(name) for name in active_target_names}
            if active_target_names is not None
            else None
        )
        self.target_intensity_buckets = {
            str(name): dict(ranges)
            for name, ranges in (target_intensity_buckets or {}).items()
        }
        self.target_intensity_bucket_sampling = str(target_intensity_bucket_sampling)
        self.bucket_cycle_index = int(bucket_cycle_index)

    @classmethod
    def from_config(cls, config):
        worker_index = int(config.get("worker_index", 0) or 0)
        vector_index = int(config.get("vector_index", 0) or 0)
        return cls(
            target_range_overrides=cls.target_range_overrides_from_config(config.get("target_ranges")),
            target_weight_overrides={str(k): float(v) for k, v in config.get("target_weights", {}).items()},
            active_target_names=config.get("active_target_names"),
            target_intensity_buckets=config.get("target_intensity_buckets"),
            target_intensity_bucket_sampling=config.get("target_intensity_bucket_sampling", "random"),
            bucket_cycle_index=worker_index + vector_index,
        )

    @staticmethod
    def sample_reset_targets(target_ranges, overrides=None):
        if overrides is None:
            overrides = {}
        # Draw even for supplied targets to preserve the episode RNG sequence.
        return {
            target.name: overrides.get(target.name, random.randint(target.min_val, target.max_val))
            for target in target_ranges
        }

    @staticmethod
    def target_range_overrides_from_config(target_ranges):
        if target_ranges is None:
            return {}
        if isinstance(target_ranges, Mapping):
            return {
                str(name): tuple(bounds)
                for name, bounds in target_ranges.items()
            }

        overrides = {}
        for target in target_ranges:
            if isinstance(target, Target):
                overrides[str(target.name)] = (target.min_val, target.max_val)
            else:
                target_tuple = tuple(target)
                if len(target_tuple) >= 3:
                    name, min_val, max_val = target_tuple[:3]
                    overrides[str(name)] = (min_val, max_val)
                else:
                    name, bounds = target_tuple
                    overrides[str(name)] = tuple(bounds)
        return overrides

    def configured_ranges(self, starting_target_ranges):
        target_ranges = []
        for target in starting_target_ranges:
            active = target.active
            if self.active_target_names is not None:
                active = target.name in self.active_target_names
            min_val, max_val = self.target_range_overrides.get(target.name, (target.min_val, target.max_val))
            weight = self.target_weight_overrides.get(target.name, target.weight)
            target_ranges.append(Target(target.name, min_val, max_val, active, weight, target.uncapped))
        return target_ranges

    @staticmethod
    def sample_target_from_bounds(bounds):
        min_val, max_val = bounds
        if min_val == max_val:
            return min_val
        return random.randint(int(min_val), int(max_val))

    def sample_target_intensity_bucket_name(self):
        bucket_names = sorted(self.target_intensity_buckets)
        if not bucket_names:
            return None

        if self.target_intensity_bucket_sampling == "max_only":
            return "max" if "max" in self.target_intensity_buckets else bucket_names[-1]

        if self.target_intensity_bucket_sampling == "high_only":
            return "high" if "high" in self.target_intensity_buckets else bucket_names[-1]

        if self.target_intensity_bucket_sampling == "low_only":
            return "low" if "low" in self.target_intensity_buckets else bucket_names[0]

        if self.target_intensity_bucket_sampling == "alternating":
            alternating_bucket_names = [
                name for name in ("low", "high") if name in self.target_intensity_buckets
            ]
            if not alternating_bucket_names:
                alternating_bucket_names = bucket_names
            bucket_name = alternating_bucket_names[
                self.bucket_cycle_index % len(alternating_bucket_names)
            ]
            self.bucket_cycle_index += 1
            return bucket_name

        return random.choice(bucket_names)

    def sample_correlated_targets(self, target_ranges):
        targets = {
            target.name: self.sample_target_from_bounds((target.min_val, target.max_val))
            for target in target_ranges
        }

        bucket_name = self.sample_target_intensity_bucket_name()
        if bucket_name is None:
            return targets, "mid"
        targets.update(self.sample_bucket_targets(bucket_name, targets))
        return targets, bucket_name

    def sample_bucket_targets(self, bucket_name, target_names):
        return {
            name: self.sample_target_from_bounds(bounds)
            for name, bounds in self.target_intensity_buckets[bucket_name].items()
            if name in target_names
        }

    def target_intensity_bucket_from_targets(self, targets):
        intensity_value = targets.get("intensity_ratio")
        if intensity_value is None or not self.target_intensity_buckets:
            return "mid"

        intensity_value = float(intensity_value)
        matching_buckets = []
        for bucket_name in sorted(self.target_intensity_buckets):
            bounds = self.target_intensity_buckets[bucket_name].get("intensity_ratio")
            if bounds is None:
                continue
            min_val, max_val = bounds
            if float(min_val) <= intensity_value <= float(max_val):
                width = float(max_val) - float(min_val)
                matching_buckets.append((width, bucket_name))
        if matching_buckets:
            return min(matching_buckets)[1]
        return "mid"

    @staticmethod
    def has_intensity_bucket_target(target_intensity_bucket):
        return target_intensity_bucket in ("low", "high", "max")

    def target_intensity_bucket_bounds(self, target_intensity_bucket):
        bucket_ranges = self.target_intensity_buckets[target_intensity_bucket]
        min_intensity, max_intensity = bucket_ranges["intensity_ratio"]
        return float(min_intensity), float(max_intensity)

    def target_intensity_bucket_score(self, target_intensity_bucket, cur_values, score_margin):
        if not self.has_intensity_bucket_target(target_intensity_bucket):
            return 0.0

        actual = float(cur_values["intensity_ratio"])
        min_intensity, max_intensity = self.target_intensity_bucket_bounds(target_intensity_bucket)
        if target_intensity_bucket == "max" and actual >= min_intensity:
            return 1.0
        if min_intensity <= actual <= max_intensity:
            return 1.0

        margin = max(1.0, float(score_margin))
        if actual < min_intensity:
            distance = min_intensity - actual
        else:
            distance = actual - max_intensity
        return max(0.0, 1.0 - distance / margin)

    def intensity_bucket_success(self, target_intensity_bucket, cur_values):
        if not self.has_intensity_bucket_target(target_intensity_bucket):
            return False

        actual = float(cur_values["intensity_ratio"])
        min_intensity, max_intensity = self.target_intensity_bucket_bounds(target_intensity_bucket)
        if target_intensity_bucket == "low":
            return actual <= max_intensity
        if target_intensity_bucket == "high":
            return actual >= min_intensity
        if target_intensity_bucket == "max":
            return actual >= min_intensity
        return False

TARGET_RANGES = [
    Target("max_speed", 30, 50, True, 1.0),
    Target("avg_speed", 15, 25, True, 1.0),
    Target("drops", 6, 10, True, 1.0),
    Target("highest_drop_height", 6, 12, True, 1.0),
    Target("airtime", 60, 120, True, 1.0),
    Target("excitement_ratio", 550, 550, True, 1.0, True),
    Target("intensity_ratio", 400, 700, True, 1.0),
    Target("nausea", 0, 1600, False, 1.0),
    Target("ride_time", 0, 300, False, 1.0),
    Target("ride_length", 0, 6000, False, 1.0),
    Target("ride_length_penalty_progress", 1, 1, True, 1.0, True),
    Target("max_positive_vertical_g", 0, 600, False, 1.0),
    Target("max_negative_vertical_g", -300, 300, False, 1.0),
    Target("max_lateral_g", 0, 500, False, 1.0),
    #Target("dist_to_station", 1, 1, True, 1.0, True),
    #Target("reached_station", 1, 1, True, 1.0),
]

assert [target.name for target in TARGET_RANGES] == list(TARGET_FEATURE_NAMES)

## for 15x15
'''
TARGET_RANGES = [
    Target("max_speed", 30, 40, True, 1.0),
    Target("avg_speed", 15, 20, True, 1.0),
    Target("drops", 6, 10, True, 1.0),
    Target("airtime", 0, 60, True, 1.0),
    Target("excitement_ratio", 600, 600, True, 1.0, True),
    Target("intensity_ratio", 300, 550, True, 1.0),
    Target("dist_to_station", 1, 1, True, 1.0, True),
    #Target("reached_station", 1, 1, True, 1.0),
]
'''
