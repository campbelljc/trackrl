# trackrl

"""Supported MLTrackGen configuration and output naming."""

MODEL_SWITCHES = (
    "piece_based", "occupancy_channel_only", "sequence_final_token",
    "spatial_mean_pooling", "condition_spatial_query",
)

SUPPORTED_SETTINGS = {
    "architecture", *MODEL_SWITCHES,
    "min_dataset_track_len", "max_dataset_track_len", "track_loading_threads",
    "num_epochs", "batch_size", "window_size", "sequence_window_size", "crop_window", "dropout",
    "size", "max_track_coords", "bounded", "sampling_config", "scenery", "limit_flats",
    "limit_intensity", "random_invalid_pieces", "chain_lift_flat_continuation",
    "validate_speed_preview_transitions", "use_openrct_vehicle_physics", "split_forced_descent_drops",
    "num_tracks_to_generate", "num_generation_threads", "rct_bridge",
}

def resolve_mltrackgen_config(config):
    """Validate the model switches for the selected MLTrackGen architecture."""
    config = dict(config)
    architecture = config.setdefault("architecture", "all_components")
    if architecture not in ("all_components", "global_only", "sequence_only", "last_piece_identity_only"):
        raise ValueError(f"Unknown MLTrackGen architecture: {architecture}")
    # Saved run configs may include disabled switches from older experiments.
    for key in sorted(config.keys() - SUPPORTED_SETTINGS):
        if config.pop(key):
            raise ValueError(f"Unsupported MLTrackGen setting {key}")
    uses_sequence = architecture in ("all_components", "sequence_only")
    config.setdefault("piece_based", True)
    config.setdefault("occupancy_channel_only", False)
    config.setdefault("sequence_final_token", uses_sequence)
    config.setdefault("spatial_mean_pooling", False)
    config.setdefault("condition_spatial_query", False)
    for key in MODEL_SWITCHES:
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if not uses_sequence:
        config["sequence_final_token"] = False
    if config["spatial_mean_pooling"] and architecture not in ("all_components", "global_only"):
        raise ValueError("spatial_mean_pooling requires a spatial branch")
    if config["condition_spatial_query"] and (architecture != "all_components" or config["spatial_mean_pooling"]):
        raise ValueError("condition_spatial_query requires both the sequence and spatial attention branches")
    return config

def mltrackgen_feature_suffix(config):
    config = resolve_mltrackgen_config(config)
    architecture = config["architecture"]
    suffix = ""
    if architecture in ("global_only", "sequence_only"):
        suffix += f"_{architecture}=True"
    suffix += "_linear_action_head=True"
    if architecture in ("all_components", "global_only"):
        suffix += "_sp=attaniso"
    if architecture in ("all_components", "last_piece_identity_only"):
        suffix += "_sp=lastid"
    if config["sequence_final_token"]:
        suffix += "_sp=finaltoken"
    if config["spatial_mean_pooling"]:
        suffix += "_sp=spmean"
    if config["condition_spatial_query"]:
        suffix += "_sp=seqquery"
    return suffix
