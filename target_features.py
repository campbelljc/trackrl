# trackrl

TARGET_FEATURE_NAMES = (
    "max_speed",
    "avg_speed",
    "drops",
    "highest_drop_height",
    "airtime",
    "excitement_ratio",
    "intensity_ratio",
    "nausea",
    "ride_time",
    "ride_length",
    "ride_length_penalty_progress",
    "max_positive_vertical_g",
    "max_negative_vertical_g",
    "max_lateral_g",
    #"dist_to_station",
)

TARGET_FEATURE_RANGES = {
    "max_speed": (0.0, 100.0),
    "avg_speed": (0.0, 50.0),
    "drops": (0.0, 50.0),
    "highest_drop_height": (0.0, 100.0),
    "airtime": (0.0, 750.0),
    "excitement_ratio": (0.0, 10.0),
    "intensity_ratio": (0.0, 16.0),
    "nausea": (0.0, 16.0),
    "ride_time": (0.0, 2000.0),
    "ride_length": (0.0, 6000.0),
    "ride_length_penalty_progress": (0.0, 1.0),
    "max_positive_vertical_g": (0.0, 6.0),
    "max_negative_vertical_g": (-3.0, 3.0),
    "max_lateral_g": (0.0, 5.0),
    #"dist_to_station": (0.0, 1.0),
}

TARGET_FEATURE_DIM = len(TARGET_FEATURE_NAMES)
TARGET_INTENSITY_FEATURE_INDEX = TARGET_FEATURE_NAMES.index("intensity_ratio")
TARGET_FIXED_2DP_FEATURE_NAMES = {
    "excitement_ratio",
    "intensity_ratio",
    "nausea",
    "max_positive_vertical_g",
    "max_negative_vertical_g",
    "max_lateral_g",
}
_CLIP_WARNING_COUNTS = {}
_MAX_CLIP_WARNINGS_PER_KEY = 5

def _warn_limited(key, message):
    #count = _CLIP_WARNING_COUNTS.get(key, 0)
    #if count >= _MAX_CLIP_WARNINGS_PER_KEY:
    #    return
    print(message, flush=True)
    #count += 1
    #_CLIP_WARNING_COUNTS[key] = count
    #if count == _MAX_CLIP_WARNINGS_PER_KEY:
    #    print(
    #        f"WARNING target feature clipping: suppressing further warnings for {key}",
    #        flush=True,
    #    )

def _safe_average(values):
    if not values:
        return 0.0
    return float(sum(values)) / float(len(values))

def _dist_to_station_value(col_data, size, max_track_coords, start_point=None):
    if size is None or max_track_coords is None:
        return 0.0

    if start_point is None:
        start_x = start_y = start_z = 0
    else:
        start_x = int(start_point.x)
        start_y = int(start_point.y)
        start_z = int(start_point.z)

    cur_num_pts = len(col_data.points)
    end_pt = col_data.v.pt
    remaining_dist = (
        abs(int(end_pt.x) - start_x)
        + abs(int(end_pt.y) - start_y)
        + abs(int(end_pt.z) - start_z)
    )
    size_sum = max(1.0, float(size[0] + size[1] + size[2]))
    dist_ratio = remaining_dist / size_sum
    num_starting_pts = 20
    denom = max(1.0, float(max_track_coords - num_starting_pts))
    raw_pts_ratio = (float(cur_num_pts) - float(num_starting_pts)) / denom
    pts_ratio = max(0.0, raw_pts_ratio)
    '''
    if pts_ratio != raw_pts_ratio:
        _warn_limited(
            ("dist_to_station", "pts_ratio"),
            (
                "WARNING target feature scalar value capped: "
                f"context=dist_to_station name=pts_ratio "
                f"value={float(raw_pts_ratio)} capped={float(pts_ratio)} "
                "range=(0.0, inf)"
            ),
        )
    '''
    return float(1.0 - (dist_ratio * pts_ratio))

def ride_target_values(col_data, *, allow_incomplete=False, allow_empty_speeds=False):
    """Read simulator units. Attempt logs allow empty speeds, feature observations allow partial snapshots."""
    snapshot = col_data._vars

    def read(name, default=0):
        return snapshot.get(name, default) if allow_incomplete else snapshot[name]

    ride_length = int(read("SegmentLength")) >> 16
    max_speed = read("max_speed_mph")
    speeds_mph = read("speeds_mph", ())
    if allow_incomplete:
        avg_speed = _safe_average(speeds_mph)
    else:
        count = len(speeds_mph)
        avg_speed = sum(speeds_mph) / (max(1, count) if allow_empty_speeds else count)
    return {
        "max_speed": max_speed,
        "avg_speed": avg_speed,
        "drops": read("drops") & 0x3F,
        "highest_drop_height": read("highest_drop_height"),
        "airtime": read("total_air_time"),
        "excitement_ratio": read("excitement"),
        "intensity_ratio": read("intensity"),
        "nausea": read("nausea"),
        "ride_time": read("SegmentTime"),
        "ride_length": ride_length,
        "ride_length_penalty_progress": min(1.0, float(ride_length) / 370.0),
        "max_positive_vertical_g": read("max_positive_vertical_g"),
        "max_negative_vertical_g": read("max_negative_vertical_g"),
        "max_lateral_g": read("max_lateral_g"),
    }

def compute_target_feature_values(col_data, size=None, max_track_coords=None, start_point=None):
    values = ride_target_values(col_data, allow_incomplete=True)
    for name, raw_value in values.items():
        value = float(raw_value)
        values[name] = value / 100.0 if name in TARGET_FIXED_2DP_FEATURE_NAMES else value
    values["dist_to_station"] = _dist_to_station_value(
        col_data,
        size=size,
        max_track_coords=max_track_coords,
        start_point=start_point,
    )
    return values

def normalize_target_feature_vector(values, context="target_feature", feature_ranges=None):
    import numpy as np

    if isinstance(values, dict):
        values = [values[name] for name in TARGET_FEATURE_NAMES]

    selected_ranges = TARGET_FEATURE_RANGES if feature_ranges is None else feature_ranges
    arr = np.asarray(values, dtype=np.float32).reshape((TARGET_FEATURE_DIM,))
    normalized = np.empty_like(arr)
    for index, name in enumerate(TARGET_FEATURE_NAMES):
        min_val, max_val = selected_ranges[name]
        denom = max_val - min_val
        if denom <= 0:
            normalized[index] = 0.0
        else:
            raw_normalized = (arr[index] - min_val) / denom
            # Keep scalar arithmetic so range overrides retain their NumPy
            # promotion rules, without paying for a scalar np.clip call.
            if raw_normalized <= 0.0:
                clipped = 0.0
            elif raw_normalized >= 1.0:
                clipped = 1.0
            else:
                clipped = raw_normalized
            if raw_normalized < 0.0 or raw_normalized > 1.0:
                _warn_limited(
                    (context, name),
                    (
                        "WARNING target feature clipping: "
                        f"context={context} name={name} value={float(arr[index])} "
                        f"range=({min_val}, {max_val}) normalized={float(raw_normalized)} "
                        f"clipped={clipped}"
                    ),
                )
            normalized[index] = clipped
    return normalized

def normalize_target_config_vector(targets, context="target_inputs", feature_ranges=None):
    values = {}
    for name in TARGET_FEATURE_NAMES:
        value = float(targets.get(name, 0.0))
        if name in TARGET_FIXED_2DP_FEATURE_NAMES:
            value /= 100.0
        values[name] = value
    return normalize_target_feature_vector(values, context=context, feature_ranges=feature_ranges)

def compute_normalized_target_feature_vector(col_data, size=None, max_track_coords=None, start_point=None, context="current_inputs", feature_ranges=None):
    return normalize_target_feature_vector(
        compute_target_feature_values(col_data, size=size, max_track_coords=max_track_coords, start_point=start_point),
        context=context,
        feature_ranges=feature_ranges,
    )
