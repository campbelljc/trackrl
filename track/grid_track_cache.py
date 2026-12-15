# trackrl

"""Store and load dense and sparse grid track caches."""

import os
import shutil
from functools import partial
from collections import defaultdict

import json
import numpy as np
from tqdm import tqdm

from paths import DEFAULT_TRACK_DIR, ml_grid_cache_name, shared_ml_grid_candidate
from track.track_dataset import load_tracks, training_only_constraint_dict_placeholder
from track.track_encoding import EncodedGridTrack, _build_grid_training_example_metadata, _build_segment_compatibility_indices

GRID_TRACK_CACHE_ARRAY_NAMES = (
    "grid_obs",
    "num_coords",
    "speed",
    "station_rel_height",
    "last_piece_inputs",
)
SPARSE_OCCUPANCY_GRID_NAMES = (
    "global_coords",
    "local_coords",
    "last_piece_inputs",
)
SPARSE_OCCUPANCY_AUX_ARRAY_NAMES = (
    "num_coords",
    "speed",
    "station_rel_height",
    "last_piece_inputs",
)
SPARSE_FEATURE_GRID_NAMES = (
    "global_coords",
    "global_features",
    "last_piece_inputs",
)
SPARSE_FEATURE_AUX_ARRAY_NAMES = SPARSE_OCCUPANCY_AUX_ARRAY_NAMES

def _grid_track_cache_file(cache_dir, name, part_index=None):
    if part_index is None:
        return os.path.join(cache_dir, f"{name}.npy")
    return os.path.join(cache_dir, f"part_{part_index:02d}_{name}.npy")

def _resolve_sparse_local_crop_size(grid_bound, requested_size):
    resolved = []
    for dim, requested in zip(grid_bound, requested_size):
        crop_dim = min(int(dim), int(requested))
        if crop_dim % 2 == 0:
            crop_dim -= 1
        if crop_dim <= 0:
            raise ValueError(f"Cannot derive odd local crop within grid size {grid_bound} from {requested_size}")
        resolved.append(crop_dim)
    return tuple(resolved)

def sparse_occupancy_coords_from_grid(grid_obs, grid_bound, local_crop_size):
    occupancy = np.asarray(grid_obs)[..., 0] != 0
    global_coords = np.argwhere(occupancy).astype(np.uint8, copy=False)
    starts = tuple((int(dim) - int(crop_dim)) // 2 for dim, crop_dim in zip(grid_bound, local_crop_size))
    ends = tuple(starts[axis] + int(local_crop_size[axis]) for axis in range(3))
    local_mask = (
        (global_coords[:, 0] >= starts[0]) & (global_coords[:, 0] < ends[0])
        & (global_coords[:, 1] >= starts[1]) & (global_coords[:, 1] < ends[1])
        & (global_coords[:, 2] >= starts[2]) & (global_coords[:, 2] < ends[2])
    )
    local_coords = global_coords[local_mask].astype(np.int16, copy=False)
    local_offsets = np.asarray(starts, dtype=np.int16).reshape((1, 3))
    local_coords = (local_coords - local_offsets).astype(np.uint8, copy=False)
    return global_coords, local_coords

def sparse_feature_coords_from_grid(grid_obs):
    grid_obs = np.asarray(grid_obs, dtype=np.uint8)
    assert grid_obs.ndim == 4, grid_obs.shape
    active = grid_obs[..., 0] != 0
    global_coords = np.argwhere(active).astype(np.uint8, copy=False)
    global_features = grid_obs[active].astype(np.uint8, copy=False)
    assert global_coords.shape[0] == global_features.shape[0]
    assert global_features.shape[1] == grid_obs.shape[-1]
    return global_coords, global_features

def _transform_sparse_grid(arrs, grid_bound, occupancy_channel_only, local_crop_size):
    assert "grid_obs" in arrs
    if occupancy_channel_only:
        global_coords, local_coords = sparse_occupancy_coords_from_grid(arrs["grid_obs"], grid_bound, local_crop_size)
        transformed = {
            "global_coords": global_coords,
            "local_coords": local_coords,
        }
    else:
        global_coords, global_features = sparse_feature_coords_from_grid(arrs["grid_obs"])
        transformed = {
            "global_coords": global_coords,
            "global_features": global_features,
        }
    for name in SPARSE_OCCUPANCY_AUX_ARRAY_NAMES:
        if name == "last_piece_inputs":
            continue
        if name in arrs:
            transformed[name] = arrs[name]
    return transformed

def sparse_grid_transform(grid_bound, occupancy_channel_only, local_crop_size):
    grid_bound = tuple(int(value) for value in grid_bound)
    return partial(
        _transform_sparse_grid,
        grid_bound=grid_bound,
        occupancy_channel_only=occupancy_channel_only,
        local_crop_size=_resolve_sparse_local_crop_size(grid_bound, local_crop_size),
    )

def _pack_sparse_coord_steps(coord_steps):
    counts = np.asarray([len(coords) for coords in coord_steps], dtype=np.int32)
    total_coords = int(counts.sum())
    packed = np.empty((total_coords, 3), dtype=np.uint8)
    offset = 0
    for coords in coord_steps:
        next_offset = offset + len(coords)
        if next_offset > offset:
            packed[offset:next_offset] = np.asarray(coords, dtype=np.uint8)
        offset = next_offset
    return packed, counts

def _pack_sparse_feature_steps(feature_steps):
    counts = np.asarray([len(features) for features in feature_steps], dtype=np.int32)
    total_features = int(counts.sum())
    feature_dim = 0
    for features in feature_steps:
        features_array = np.asarray(features)
        if features_array.ndim == 2:
            feature_dim = features_array.shape[1]
            break
    packed = np.empty((total_features, feature_dim), dtype=np.uint8)
    offset = 0
    for features in feature_steps:
        next_offset = offset + len(features)
        if next_offset > offset:
            packed[offset:next_offset] = np.asarray(features, dtype=np.uint8)
        offset = next_offset
    return packed, counts

def _unpack_sparse_coord_steps(packed_coords, coord_counts):
    coord_steps = []
    offset = 0
    for count in coord_counts:
        next_offset = offset + int(count)
        coord_steps.append(packed_coords[offset:next_offset])
        offset = next_offset
    return coord_steps

def _encode_grid_track_for_cache(track, elmt_mapping, piece_based, learned_end, stop_token, exclude_deterministic_training_examples, segment_continuations=None):
    encoded_grids = defaultdict(list)
    for data in track.grids:
        for name, arr in data.items():
            encoded_grids[name].append(arr)
    for arr in track.last_piece_features:
        encoded_grids["last_piece_inputs"].append(np.asarray(arr, dtype=np.float32))

    encoded_elements = []
    encoded_speeds = []
    if piece_based:
        for index, elem in enumerate(track.block_pieces):
            encoded_elements.append(elem)
            if track.speeds:
                encoded_speeds.append([track.speeds[index], track.gfv[index], track.gfl[index]])
    else:
        for index, elem in enumerate(track.elements):
            assert elem in elmt_mapping, elem
            encoded_elements.append(elmt_mapping[elem])
            if track.speeds:
                encoded_speeds.append([track.speeds[index], track.gfv[index], track.gfl[index]])

    if learned_end:
        assert stop_token is not None
        encoded_elements.append(stop_token)
        encoded_speeds.append([0, 0, 0])

    assert len(encoded_elements) > 0
    assert len(encoded_speeds) == len(encoded_elements)
    grid_steps = len(next(iter(encoded_grids.values())))
    training_example_mask, continuation_weights = _build_grid_training_example_metadata(
        encoded_elements, grid_steps, piece_based, exclude_deterministic_training_examples, segment_continuations,
    )
    return EncodedGridTrack(
        np.asarray(encoded_elements, dtype=np.int32),
        dict(encoded_grids),
        np.asarray(encoded_speeds, dtype=np.float32),
        training_example_mask=training_example_mask,
        continuation_weights=continuation_weights,
    )

def _write_sparse_grid_cache_part(cache_dir, track_subset, part_index, sparse_occupancy):
    assert track_subset
    encoded_lengths = np.asarray([len(track.encoded_elements) for track in track_subset], dtype=np.int32)
    grid_lengths = np.asarray([len(track.encoded_grids["global_coords"]) for track in track_subset], dtype=np.int32)
    total_encoded_steps = int(encoded_lengths.sum())
    total_grid_steps = int(grid_lengths.sum())
    encoded_elements = np.empty(total_encoded_steps, dtype=np.int32)
    encoded_speeds = np.empty((total_encoded_steps, 3), dtype=np.float32)
    training_example_mask = np.empty(total_encoded_steps, dtype=np.bool_)
    continuation_weights = np.empty(total_encoded_steps, dtype=np.float32)

    aux_names = SPARSE_OCCUPANCY_AUX_ARRAY_NAMES if sparse_occupancy else SPARSE_FEATURE_AUX_ARRAY_NAMES
    sample_track = next(track for track in track_subset if len(track.encoded_grids["global_coords"]) > 0)
    aux_arrays = {
        name: np.empty(
            (total_grid_steps, *np.asarray(sample_track.encoded_grids[name][0]).shape),
            dtype=np.asarray(sample_track.encoded_grids[name][0]).dtype,
        )
        for name in aux_names
    }

    global_coord_steps = []
    local_coord_steps = []
    global_feature_steps = []
    encoded_offset = 0
    grid_offset = 0
    for track in track_subset:
        next_encoded_offset = encoded_offset + len(track.encoded_elements)
        encoded_elements[encoded_offset:next_encoded_offset] = track.encoded_elements
        encoded_speeds[encoded_offset:next_encoded_offset] = track.encoded_speeds
        training_example_mask[encoded_offset:next_encoded_offset] = track.training_example_mask
        continuation_weights[encoded_offset:next_encoded_offset] = track.continuation_weights

        track_grid_len = len(track.encoded_grids["global_coords"])
        next_grid_offset = grid_offset + track_grid_len
        for name in aux_names:
            aux_arrays[name][grid_offset:next_grid_offset] = np.asarray(track.encoded_grids[name])
        global_coord_steps.extend(track.encoded_grids["global_coords"])
        if sparse_occupancy:
            local_coord_steps.extend(track.encoded_grids["local_coords"])
        else:
            global_feature_steps.extend(track.encoded_grids["global_features"])
        encoded_offset = next_encoded_offset
        grid_offset = next_grid_offset

    global_coords, global_coord_counts = _pack_sparse_coord_steps(global_coord_steps)
    arrays = {
        "encoded_lengths": encoded_lengths,
        "grid_lengths": grid_lengths,
        "encoded_elements": encoded_elements,
        "encoded_speeds": encoded_speeds,
        "training_example_mask": training_example_mask,
        "continuation_weights": continuation_weights,
        "global_coords": global_coords,
        "global_coord_counts": global_coord_counts,
    }
    if sparse_occupancy:
        local_coords, local_coord_counts = _pack_sparse_coord_steps(local_coord_steps)
        arrays["local_coords"] = local_coords
        arrays["local_coord_counts"] = local_coord_counts
    else:
        global_features, global_feature_counts = _pack_sparse_feature_steps(global_feature_steps)
        assert np.array_equal(global_feature_counts, global_coord_counts)
        arrays["global_features"] = global_features

    arrays.update(aux_arrays)
    for name, arr in arrays.items():
        np.save(_grid_track_cache_file(cache_dir, name, part_index), arr, allow_pickle=False)

class StreamingSparseGridCacheWriter:
    def __init__(self, cache_dir, elmt_mapping, piece_based, learned_end, stop_token, sparse_occupancy, grid_bound, local_crop_size, tracks_per_part=128, exclude_deterministic_training_examples=False):
        self.cache_dir = cache_dir
        self.temp_dir = f"{cache_dir}.building-{os.getpid()}"
        if os.path.isdir(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        os.makedirs(self.temp_dir, exist_ok=False)
        self.elmt_mapping = elmt_mapping
        self.piece_based = bool(piece_based)
        self.learned_end = bool(learned_end)
        self.stop_token = stop_token
        self.exclude_deterministic_training_examples = bool(exclude_deterministic_training_examples)
        self.segment_continuations = None if self.piece_based else _build_segment_compatibility_indices(self.elmt_mapping)
        self.sparse_occupancy = bool(sparse_occupancy)
        self.grid_bound = tuple(int(value) for value in grid_bound)
        self.local_crop_size = _resolve_sparse_local_crop_size(self.grid_bound, local_crop_size)
        self.tracks_per_part = int(tracks_per_part)
        assert self.tracks_per_part > 0
        self.track_buffer = []
        self.part_index = 0
        self.class_counts = np.zeros(1, dtype=np.int64)
        self.num_tracks = 0
        self.num_candidate_training_examples = 0
        self.num_retained_training_examples = 0
        self.global_feature_channels = None

    def add_track(self, track):
        encoded_track = _encode_grid_track_for_cache(
            track,
            self.elmt_mapping,
            self.piece_based,
            self.learned_end,
            self.stop_token,
            self.exclude_deterministic_training_examples,
            self.segment_continuations,
        )
        labels = encoded_track.encoded_elements[encoded_track.training_example_mask]
        if not self.sparse_occupancy and self.global_feature_channels is None:
            global_features = encoded_track.encoded_grids["global_features"]
            if global_features:
                self.global_feature_channels = int(np.asarray(global_features[0]).shape[-1])
        candidate_training_examples = min(
            len(encoded_track.encoded_elements) - 1,
            len(encoded_track.encoded_grids["global_coords"]),
        )
        self.num_candidate_training_examples += candidate_training_examples
        self.num_retained_training_examples += len(labels)
        if len(labels) > 0:
            required_size = int(labels.max()) + 1
            if required_size > len(self.class_counts):
                self.class_counts = np.pad(self.class_counts, (0, required_size - len(self.class_counts)))
            self.class_counts[:required_size] += np.bincount(labels, minlength=required_size)
        self.track_buffer.append(encoded_track)
        self.num_tracks += 1
        if len(self.track_buffer) >= self.tracks_per_part:
            self.flush()

    def flush(self):
        if not self.track_buffer:
            return
        _write_sparse_grid_cache_part(self.temp_dir, self.track_buffer, self.part_index, self.sparse_occupancy)
        self.track_buffer.clear()
        self.part_index += 1

    def finish(self):
        self.flush()
        if self.num_tracks == 0:
            raise ValueError("Cannot finish an empty streaming grid cache")
        if self.num_retained_training_examples == 0:
            raise ValueError("Grid cache contains no retained training examples")
        observed = self.class_counts > 0
        num_observed = int(observed.sum())
        total_labels = int(self.class_counts.sum())
        class_weights = np.zeros(len(self.class_counts), dtype=np.float32)
        class_weights[observed] = (
            total_labels / (num_observed * self.class_counts[observed].astype(np.float64))
        ).astype(np.float32)
        num_excluded_training_examples = self.num_candidate_training_examples - self.num_retained_training_examples
        excluded_percentage = 100.0 * num_excluded_training_examples / self.num_candidate_training_examples
        print(
            "Excluded deterministic training examples: "
            f"{num_excluded_training_examples:,} / "
            f"{self.num_candidate_training_examples:,} "
            f"({excluded_percentage:.2f}%)"
        )
        print(
            "Retained training examples: "
            f"{self.num_retained_training_examples:,} / "
            f"{self.num_candidate_training_examples:,} "
            f"({100.0 - excluded_percentage:.2f}%)"
        )
        np.save(_grid_track_cache_file(self.temp_dir, "class_weights"), class_weights, allow_pickle=False)
        metadata = {
            "num_parts": self.part_index,
            "array_names": list(SPARSE_OCCUPANCY_GRID_NAMES if self.sparse_occupancy else SPARSE_FEATURE_GRID_NAMES),
            "aux_array_names": list(SPARSE_OCCUPANCY_AUX_ARRAY_NAMES if self.sparse_occupancy else SPARSE_FEATURE_AUX_ARRAY_NAMES),
            "sparse_occupancy": self.sparse_occupancy,
            "sparse_features": not self.sparse_occupancy,
            "grid_bound": list(self.grid_bound),
            "local_crop_size": list(self.local_crop_size),
            "has_training_example_mask": True,
            "has_continuation_weights": True,
            "exclude_deterministic_training_examples": self.exclude_deterministic_training_examples,
            "piece_based": self.piece_based,
            "num_candidate_training_examples": self.num_candidate_training_examples,
            "num_excluded_training_examples": num_excluded_training_examples,
            "num_retained_training_examples": self.num_retained_training_examples,
            "excluded_training_example_percentage": excluded_percentage,
            "num_tracks": self.num_tracks,
        }
        if not self.sparse_occupancy:
            assert self.global_feature_channels is not None
            metadata["global_feature_channels"] = self.global_feature_channels
        with open(os.path.join(self.temp_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)
        if os.path.isdir(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        os.replace(self.temp_dir, self.cache_dir)
        return class_weights

def convert_grid_track_cache_to_sparse_occupancy(source_cache_dir, dest_cache_dir, grid_bound, local_crop_size, *, include_targets=False, disable_progress=None):
    source_metadata_path = os.path.join(source_cache_dir, "metadata.json")
    if not os.path.exists(source_metadata_path):
        raise FileNotFoundError(f"Missing source grid cache metadata: {source_metadata_path}")
    with open(source_metadata_path, "r") as f:
        source_metadata = json.load(f)
    if bool(source_metadata.get("sparse_occupancy", False)):
        raise ValueError(f"Source cache is already sparse occupancy: {source_cache_dir}")
    source_sparse_features = bool(source_metadata.get("sparse_features", False))

    resolved_local_crop_size = _resolve_sparse_local_crop_size(grid_bound, local_crop_size)
    num_parts = int(source_metadata["num_parts"])
    has_encoded_targets = include_targets and bool(source_metadata.get("has_encoded_targets", False))
    os.makedirs(dest_cache_dir, exist_ok=True)
    metadata = {
        "num_parts": num_parts,
        "array_names": list(SPARSE_OCCUPANCY_GRID_NAMES),
        "aux_array_names": list(SPARSE_OCCUPANCY_AUX_ARRAY_NAMES),
        "sparse_occupancy": True,
        "sparse_features": False,
        "grid_bound": [int(value) for value in grid_bound],
        "local_crop_size": [int(value) for value in resolved_local_crop_size],
        "has_training_example_mask": bool(source_metadata.get("has_training_example_mask", False)),
        "has_continuation_weights": bool(source_metadata.get("has_continuation_weights", False)),
    }
    if has_encoded_targets:
        metadata["has_encoded_targets"] = True
    for metadata_name in (
        "exclude_deterministic_training_examples",
        "num_candidate_training_examples",
        "num_excluded_training_examples",
        "num_retained_training_examples",
        "excluded_training_example_percentage",
        "num_tracks",
    ):
        if metadata_name in source_metadata:
            metadata[metadata_name] = source_metadata[metadata_name]
    with open(os.path.join(dest_cache_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    np.save(
        _grid_track_cache_file(dest_cache_dir, "class_weights"),
        np.load(_grid_track_cache_file(source_cache_dir, "class_weights"), allow_pickle=False),
        allow_pickle=False,
    )

    for part_index in tqdm(range(num_parts), desc="Converting grid cache to sparse occupancy", dynamic_ncols=True, disable=disable_progress):
        copied_array_names = ["encoded_lengths", "grid_lengths", "encoded_elements", "encoded_speeds"]
        if metadata["has_training_example_mask"]:
            copied_array_names.append("training_example_mask")
        if metadata["has_continuation_weights"]:
            copied_array_names.append("continuation_weights")
        for name in copied_array_names:
            np.save(
                _grid_track_cache_file(dest_cache_dir, name, part_index),
                np.load(_grid_track_cache_file(source_cache_dir, name, part_index), allow_pickle=False),
                allow_pickle=False,
            )
        if has_encoded_targets:
            np.save(
                _grid_track_cache_file(dest_cache_dir, "encoded_target_values", part_index),
                np.load(_grid_track_cache_file(source_cache_dir, "encoded_target_values", part_index), allow_pickle=False),
                allow_pickle=False,
            )
        for name in SPARSE_OCCUPANCY_AUX_ARRAY_NAMES:
            np.save(
                _grid_track_cache_file(dest_cache_dir, name, part_index),
                np.load(_grid_track_cache_file(source_cache_dir, name, part_index), allow_pickle=False),
                allow_pickle=False,
            )

        if source_sparse_features:
            global_coords = np.load(_grid_track_cache_file(source_cache_dir, "global_coords", part_index), allow_pickle=False)
            global_coord_counts = np.load(_grid_track_cache_file(source_cache_dir, "global_coord_counts", part_index), allow_pickle=False)
            np.save(_grid_track_cache_file(dest_cache_dir, "global_coords", part_index), global_coords, allow_pickle=False)
            np.save(_grid_track_cache_file(dest_cache_dir, "global_coord_counts", part_index), global_coord_counts, allow_pickle=False)
            starts = np.asarray(
                [(int(dim) - int(crop_dim)) // 2 for dim, crop_dim in zip(grid_bound, resolved_local_crop_size)],
                dtype=np.int16,
            )
            ends = starts + np.asarray(resolved_local_crop_size, dtype=np.int16)
            local_coord_steps = []
            for coords in _unpack_sparse_coord_steps(global_coords, global_coord_counts):
                coords_i16 = np.asarray(coords, dtype=np.int16)
                mask = np.all((coords_i16 >= starts) & (coords_i16 < ends), axis=1)
                local_coord_steps.append((coords_i16[mask] - starts).astype(np.uint8, copy=False))
            local_coords, local_coord_counts = _pack_sparse_coord_steps(local_coord_steps)
            np.save(_grid_track_cache_file(dest_cache_dir, "local_coords", part_index), local_coords, allow_pickle=False)
            np.save(_grid_track_cache_file(dest_cache_dir, "local_coord_counts", part_index), local_coord_counts, allow_pickle=False)
            continue

        grid_obs = np.load(_grid_track_cache_file(source_cache_dir, "grid_obs", part_index), allow_pickle=False)
        global_coord_steps = []
        local_coord_steps = []
        for grid in tqdm(grid_obs, desc=f"Extracting sparse occupancy coords part {part_index + 1}/{num_parts}", leave=False, dynamic_ncols=True, disable=disable_progress):
            global_coords, local_coords = sparse_occupancy_coords_from_grid(grid, grid_bound, resolved_local_crop_size)
            global_coord_steps.append(global_coords)
            local_coord_steps.append(local_coords)
        global_coords, global_coord_counts = _pack_sparse_coord_steps(global_coord_steps)
        local_coords, local_coord_counts = _pack_sparse_coord_steps(local_coord_steps)
        for name, arr in (
            ("global_coords", global_coords),
            ("global_coord_counts", global_coord_counts),
            ("local_coords", local_coords),
            ("local_coord_counts", local_coord_counts),
        ):
            np.save(_grid_track_cache_file(dest_cache_dir, name, part_index), arr, allow_pickle=False)

def load_grid_track_cache(cache_dir, require_sparse_occupancy=None, require_global_feature_channels=None, *, include_targets=False):
    metadata_path = os.path.join(cache_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Missing grid cache metadata: {metadata_path}")

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    sparse_occupancy = bool(metadata.get("sparse_occupancy", False))
    sparse_features = bool(metadata.get("sparse_features", False))
    if sparse_occupancy and sparse_features:
        raise ValueError(f"Grid cache cannot be both sparse occupancy and sparse features: {cache_dir}")
    if require_sparse_occupancy is not None and sparse_occupancy != bool(require_sparse_occupancy):
        raise ValueError(f"Grid cache sparse_occupancy={sparse_occupancy}, expected {bool(require_sparse_occupancy)}")
    if require_global_feature_channels is not None:
        if sparse_occupancy:
            raise ValueError("Cannot require global feature channels from an occupancy-only cache")
        cached_global_feature_channels = metadata.get("global_feature_channels")
        if cached_global_feature_channels != int(require_global_feature_channels):
            raise ValueError(f"Grid cache global_feature_channels={cached_global_feature_channels}, expected {int(require_global_feature_channels)}")

    num_parts = int(metadata["num_parts"])
    array_names = tuple(metadata.get("array_names", GRID_TRACK_CACHE_ARRAY_NAMES))
    aux_array_names = tuple(metadata.get("aux_array_names", ()))
    has_encoded_targets = include_targets and bool(metadata.get("has_encoded_targets", False))
    has_training_example_mask = bool(metadata.get("has_training_example_mask", False))
    has_continuation_weights = bool(metadata.get("has_continuation_weights", False))
    class_weights = np.load(_grid_track_cache_file(cache_dir, "class_weights"), allow_pickle=False)

    tracks = []
    for part_index in tqdm(range(num_parts), desc="Loading grid track cache", dynamic_ncols=True, disable=None):
        encoded_lengths = np.load(_grid_track_cache_file(cache_dir, "encoded_lengths", part_index), allow_pickle=False)
        grid_lengths = np.load(_grid_track_cache_file(cache_dir, "grid_lengths", part_index), allow_pickle=False)
        encoded_elements = np.load(_grid_track_cache_file(cache_dir, "encoded_elements", part_index), allow_pickle=False)
        encoded_speeds_path = _grid_track_cache_file(cache_dir, "encoded_speeds", part_index)
        if not os.path.exists(encoded_speeds_path):
            raise ValueError(f"Grid cache part {part_index} is missing encoded_speeds; rebuild cache at {cache_dir}")
        encoded_speeds = np.load(encoded_speeds_path, allow_pickle=False)
        training_example_mask = None
        if has_training_example_mask:
            training_example_mask = np.load(_grid_track_cache_file(cache_dir, "training_example_mask", part_index), allow_pickle=False)
        continuation_weights = None
        if has_continuation_weights:
            continuation_weights = np.load(_grid_track_cache_file(cache_dir, "continuation_weights", part_index), allow_pickle=False)
        encoded_target_values = None
        if has_encoded_targets:
            encoded_target_values = np.load(_grid_track_cache_file(cache_dir, "encoded_target_values", part_index), allow_pickle=False)
        if sparse_occupancy or sparse_features:
            global_coord_steps = _unpack_sparse_coord_steps(
                np.load(_grid_track_cache_file(cache_dir, "global_coords", part_index), allow_pickle=False),
                np.load(_grid_track_cache_file(cache_dir, "global_coord_counts", part_index), allow_pickle=False),
            )
            if sparse_occupancy:
                local_coord_steps = _unpack_sparse_coord_steps(
                    np.load(_grid_track_cache_file(cache_dir, "local_coords", part_index), allow_pickle=False),
                    np.load(_grid_track_cache_file(cache_dir, "local_coord_counts", part_index), allow_pickle=False),
                )
                global_feature_steps = None
            else:
                local_coord_steps = None
                global_feature_steps = _unpack_sparse_coord_steps(
                    np.load(_grid_track_cache_file(cache_dir, "global_features", part_index), allow_pickle=False),
                    np.load(_grid_track_cache_file(cache_dir, "global_coord_counts", part_index), allow_pickle=False),
                )
            packed_arrays = {
                name: np.load(_grid_track_cache_file(cache_dir, name, part_index), allow_pickle=False)
                for name in aux_array_names
            }
        else:
            global_coord_steps = None
            local_coord_steps = None
            packed_arrays = {
                name: np.load(_grid_track_cache_file(cache_dir, name, part_index), allow_pickle=False)
                for name in array_names
            }

        encoded_offset = 0
        grid_offset = 0
        for encoded_len, grid_len in zip(encoded_lengths, grid_lengths):
            next_encoded_offset = encoded_offset + int(encoded_len)
            next_grid_offset = grid_offset + int(grid_len)
            if sparse_occupancy or sparse_features:
                encoded_grids = {
                    "global_coords": global_coord_steps[grid_offset:next_grid_offset],
                }
                if sparse_occupancy:
                    assert local_coord_steps is not None
                    encoded_grids["local_coords"] = local_coord_steps[grid_offset:next_grid_offset]
                else:
                    assert global_feature_steps is not None
                    encoded_grids["global_features"] = global_feature_steps[grid_offset:next_grid_offset]
                encoded_grids["last_piece_inputs"] = packed_arrays["last_piece_inputs"][grid_offset:next_grid_offset]
            else:
                encoded_grids = {
                    name: arr[grid_offset:next_grid_offset]
                    for name, arr in packed_arrays.items()
                }
            tracks.append(EncodedGridTrack(
                encoded_elements[encoded_offset:next_encoded_offset],
                encoded_grids,
                encoded_speeds[encoded_offset:next_encoded_offset],
                None if encoded_target_values is None else encoded_target_values[encoded_offset:next_encoded_offset],
                None if training_example_mask is None else training_example_mask[encoded_offset:next_encoded_offset],
                None if continuation_weights is None else continuation_weights[encoded_offset:next_encoded_offset],
            ))
            encoded_offset = next_encoded_offset
            grid_offset = next_grid_offset

    return tracks, class_weights

def try_load_training_grid(cache_dir, source, *, sparse_occupancy, require_constraints, track_options,
                           require_global_feature_channels=None, include_targets=False):
    if not os.path.isdir(cache_dir):
        return None
    print(f"Loading saved grid track cache ({source}): {os.path.realpath(cache_dir)}")
    try:
        tracks, weights = load_grid_track_cache(
            cache_dir, require_sparse_occupancy=sparse_occupancy,
            require_global_feature_channels=require_global_feature_channels, include_targets=include_targets,
        )
        if not tracks:
            raise ValueError("Grid cache contains no tracks")
        if require_constraints:
            _, constraints = load_tracks(**track_options, check_collisions=False, grid_model=False)
        else:
            constraints = training_only_constraint_dict_placeholder(track_options["elmt_mapping"], track_options["piece_based"])
        return tracks, weights, constraints
    except Exception as exc:
        print(f"Could not use grid track cache {os.path.realpath(cache_dir)} ({exc})")
        return None

def load_or_build_ml_grid_cache(training_dir, args, elmt_mapping, *, shared_dir, require_constraints):
    from model_sparse_ops import ML_SHARED_GRID_FEATURE_CHANNELS, RL_LOCAL_CROP_SIZE

    grid_window = args["crop_window"]
    occupancy_channel_only = args.get("occupancy_channel_only", False)
    min_track_len = args["min_dataset_track_len"]
    max_track_len = args["max_dataset_track_len"]
    track_loading_threads = int(args.get("track_loading_threads", 1))
    assert track_loading_threads >= 1, track_loading_threads
    grid_tracks_cache_dir = os.path.join(training_dir, ml_grid_cache_name(grid_window, sparse_occupancy=occupancy_channel_only, piece_based=args["piece_based"]))
    dense_grid_tracks_cache_dir = os.path.join(training_dir, ml_grid_cache_name(grid_window, piece_based=args["piece_based"]))
    required_grid_feature_channels = None if occupancy_channel_only else ML_SHARED_GRID_FEATURE_CHANNELS

    track_options = dict(
        min_track_pieces=min_track_len, max_track_pieces=max_track_len,
        grid_bound=grid_window, piece_based=args["piece_based"], elmt_mapping=elmt_mapping,
    )
    load_cached_grid = partial(
        try_load_training_grid, sparse_occupancy=occupancy_channel_only,
        require_global_feature_channels=required_grid_feature_channels,
        require_constraints=require_constraints, track_options=track_options,
    )
    cached_grid = load_cached_grid(grid_tracks_cache_dir, "run directory")
    if cached_grid is not None:
        return cached_grid

    # Older ML caches have the same inputs plus optional target arrays.
    cache_parent, cache_name = os.path.split(grid_tracks_cache_dir)
    previous_name = cache_name.replace("tracks_MLTrackGen_", "tracks_MLTrackGen_predict_targets_cnn5sparse_target_bounds_", 1)
    previous_cache = os.path.join(cache_parent, previous_name)
    cached_grid = load_cached_grid(previous_cache, "previous run directory")
    if cached_grid is not None:
        return cached_grid

    if shared_dir is not None:
        for local_cache in (grid_tracks_cache_dir, previous_cache):
            shared_cache = shared_ml_grid_candidate(local_cache, shared_dir, DEFAULT_TRACK_DIR)
            if shared_cache is not None and os.path.realpath(shared_cache) != os.path.realpath(local_cache):
                cached_grid = load_cached_grid(shared_cache, "shared directory")
                if cached_grid is not None:
                    return cached_grid

        # Old seed directories can link either the profile or its parent.
        local_target = os.path.realpath(grid_tracks_cache_dir)
        shared_target = os.path.realpath(os.path.join(shared_dir, cache_name))
        if os.path.islink(grid_tracks_cache_dir) or local_target == shared_target:
            raise ValueError(f"Cannot rebuild the linked grid cache {grid_tracks_cache_dir} at {local_target}.")
    if occupancy_channel_only and not os.path.isdir(grid_tracks_cache_dir) and os.path.isdir(dense_grid_tracks_cache_dir):
        print(f"Converting {dense_grid_tracks_cache_dir} to sparse occupancy cache {grid_tracks_cache_dir}")
        try:
            convert_grid_track_cache_to_sparse_occupancy(dense_grid_tracks_cache_dir, grid_tracks_cache_dir, grid_window, RL_LOCAL_CROP_SIZE)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Could not convert grid track cache {dense_grid_tracks_cache_dir} ({exc})")
        else:
            cached_grid = load_cached_grid(grid_tracks_cache_dir, "converted occupancy")
            if cached_grid is not None:
                return cached_grid

    print(f"Creating tracks for training with {track_loading_threads} feature-loading threads")
    os.makedirs(training_dir, exist_ok=True)
    print(f"Building grid track cache in the run directory: {os.path.abspath(grid_tracks_cache_dir)}")
    cache_writer = StreamingSparseGridCacheWriter(
        grid_tracks_cache_dir,
        elmt_mapping,
        args["piece_based"],
        False,
        None,
        occupancy_channel_only,
        grid_window,
        RL_LOCAL_CROP_SIZE,
        exclude_deterministic_training_examples=True,
    )
    transform_grid = sparse_grid_transform(
        grid_window,
        occupancy_channel_only,
        RL_LOCAL_CROP_SIZE,
    )
    _, constraint_dict = load_tracks(
        **track_options,
        check_collisions=True,
        grid_model=True,
        verbose=True,
        grid_transform=transform_grid,
        accepted_track_callback=cache_writer.add_track,
        retain_tracks=False,
        num_threads=track_loading_threads,
        extra_grid_channel="piece_identity_track_order",
    )
    cache_writer.finish()
    tracks, class_weights = load_grid_track_cache(
        grid_tracks_cache_dir,
        require_sparse_occupancy=occupancy_channel_only,
        require_global_feature_channels=required_grid_feature_channels,
    )
    return tracks, class_weights, constraint_dict
