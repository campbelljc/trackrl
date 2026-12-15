# trackrl

import numpy as np
from gymnasium.spaces import Box

from collisions import BANK_MAPPING, SPECIAL_FLAGS, VANGLE_MAPPING
from openrct2 import CHAIN_LIFT_FLAGS


def _ml_grid_feature_values(point):
    definition = point["def"]
    return (
        1,
        1 if point["seg_flags"] & CHAIN_LIFT_FLAGS else 0,
        VANGLE_MAPPING[definition.vangle_start],
        VANGLE_MAPPING[definition.vangle_end],
        BANK_MAPPING[definition.bank_start],
        BANK_MAPPING[definition.bank_end],
        SPECIAL_FLAGS.get(point["seg_name"], 0),
        point["seg_flags"] if point["seg_name"] == "ELEM_BRAKES" else 0,
    )


def ml_grid_features_for_coords(points, coords):
    """Match form_grids' eight uint8 channels at full-grid XYZ coordinates."""
    features_by_coord = {
        point["pt"].tuple(): _ml_grid_feature_values(point)
        for point in points
    }

    features = np.asarray(
        [features_by_coord[tuple(coord)] for coord in coords],
        dtype=np.int64,
    ).reshape((-1, 8))
    return features.astype(np.uint8)


class MLGridChannelsMixin:
    """Add the track endpoint and optional features to sparse grid observations."""

    def __init__(self, config):
        self.max_sparse_coords = int(config.get("max_sparse_coords", 500))
        assert self.max_sparse_coords > 0, "max_sparse_coords must be positive"
        self.occupancy_channel_only = bool(config.get("occupancy_channel_only", False))
        super().__init__(config)

    def _reset_sparse_occupancy(self):
        super()._reset_sparse_occupancy()
        self.sparse_grid_features = {}

    def _record_grid_point(self, point):
        super()._record_grid_point(point)
        # The physics stream includes partial block-piece placements that are
        # not yet present in the last completed segment's collision snapshot.
        if self.occupancy_channel_only:
            return
        self.sparse_grid_features[point["pt"].tuple()] = _ml_grid_feature_values(point)

    def get_observation_space(self):
        # Append grid fields after the environment-specific track fields.
        observation_space = self._track_observation_space()
        state_space = observation_space["observations"]
        if not self.occupancy_channel_only:
            state_space["occupied_features"] = Box(
                low=0,
                high=255,
                shape=(self.max_sparse_coords, 8),
                dtype=np.uint8,
            )
        state_space["endpoint_coord"] = Box(
            low=0,
            high=np.asarray(self.size, dtype=np.int32) - 1,
            dtype=np.int32,
        )
        return observation_space

    def _padded_sparse_coords(self, coords, name, unique=True):
        coords = np.asarray(coords, dtype=np.int32).reshape((-1, 3))
        if unique and coords.size:
            coords = np.unique(coords, axis=0).astype(np.int32, copy=False)
        count = int(coords.shape[0])
        if count > self.max_sparse_coords:
            terminal_reason = None
            if hasattr(self, "_last_terminal_reason"):
                terminal_reason = self._last_terminal_reason
            assert terminal_reason == "max_sparse_coords", (
                f"{name} has {count} coordinates, exceeding max_sparse_coords="
                f"{self.max_sparse_coords}"
            )
            coords = coords[: self.max_sparse_coords]
            count = self.max_sparse_coords
        padded = np.zeros((self.max_sparse_coords, 3), dtype=np.int32)
        if count:
            padded[:count] = coords
        return padded, np.array([count], dtype=np.int32)

    def _sparse_occupied_coords_for_observation(self):
        coords = self.sparse_occupied_coords_array()
        if self.size is None or not coords.size:
            return coords
        upper_bounds = np.asarray(self.size, dtype=np.int32).reshape((1, 3))
        in_bounds = np.all(coords >= 0, axis=1) & np.all(coords < upper_bounds, axis=1)
        return coords[in_bounds]

    def _sparse_coord_overflow(self):
        assert hasattr(self, "sparse_occupied_coords"), (
            "sparse coordinate overflow check requires sparse_occupied_coords"
        )
        occupied_count = int(len(self.sparse_occupied_coords))
        if occupied_count > self.max_sparse_coords:
            return "occupied_coords", occupied_count
        return "", 0

    def _endpoint_coord(self, occupied_coords):
        points = self.col_datas[-1].points
        assert points
        endpoint = next(reversed(points.values()))["pt"]
        coord = np.asarray(endpoint.tuple(), dtype=np.int32)
        bounds = np.asarray(self.size, dtype=np.int32)
        if np.all(coord >= 0) and np.all(coord < bounds):
            return coord
        if len(occupied_coords):
            distances = np.sum(np.abs(occupied_coords.astype(np.int64) - coord), axis=1)
            return occupied_coords[np.argmin(distances)].copy()
        return np.clip(coord, 0, bounds - 1)

    def _get_obs(self):
        observation = self._track_observation()
        state = observation["observations"]
        count = int(state["occupied_count"][0])
        occupied_coords = state["occupied_coords"][:count]
        if not self.occupancy_channel_only:
            features = np.zeros((self.max_sparse_coords, 8), dtype=np.uint8)
            feature_values = np.asarray(
                [self.sparse_grid_features[tuple(coord)] for coord in occupied_coords],
                dtype=np.int64,
            ).reshape((-1, 8))
            features[:count] = feature_values.astype(np.uint8)
            state["occupied_features"] = features
        state["endpoint_coord"] = self._endpoint_coord(occupied_coords)
        return observation
