# trackrl

import os
import copy
from collections import OrderedDict

import astar
import numpy as np
from gymnasium.spaces import Box, Dict

from geo import *
from openrct2 import *
from collisions import get_collision_for_block_piece, get_collision_for_segment
from gen_envs.target_rl import StepwiseTargetGridCoasterEnv, StepwiseTargetGridCoasterEnv3

class AStarCompletion:
    def __init__(self, env, config):
        self.env = env
        self.bounds_margin = float(config.get("astar_completion_bounds_margin", 64.0))
        self.max_expansions = int(config.get("astar_completion_max_expansions", 700))
        self.heuristic_weight = float(config.get("astar_completion_heuristic_weight", 1.5))
        self.large_turn_min_dist = float(config.get("astar_completion_large_turn_min_dist", 5.0))
        self.diagonal_transition_min_dist = float(config.get("astar_completion_diagonal_transition_min_dist", 3.0))
        self.constraint_dict = None
        self.successors = {}
        self.include_descending = False
        self.bounds = None
        self.goal = None
        self.search_reject_counts = None
        self.last_search_reject_counts = self.empty_reject_counts()

    def empty_reject_counts(self):
        return {key: 0 for key in self.env.ASTAR_REJECT_DIAGNOSTIC_KEYS}

    def bump_reject_count(self, key, amount=1):
        counts = self.search_reject_counts
        if counts is not None and key in counts:
            counts[key] += int(amount)

    def get_constraint_dict(self):
        if self.constraint_dict is None:
            from track.track_dataset import load_or_build_constraint_dict
            self.constraint_dict = load_or_build_constraint_dict()
        return self.constraint_dict

    def get_successors(self, include_descending=False):
        include_descending = bool(include_descending)
        if include_descending not in self.successors:
            constraint_dict = self.get_constraint_dict()
            completion_piece_names = [
                "ELEM_RIGHT_QUARTER_TURN_3_TILES",
                "ELEM_LEFT_QUARTER_TURN_3_TILES",
                "ELEM_RIGHT_QUARTER_TURN_5_TILES",
                "ELEM_LEFT_QUARTER_TURN_5_TILES",
                "ELEM_FLAT",
                "ELEM_S_BEND_LEFT",
                "ELEM_S_BEND_RIGHT",
                "ELEM_LEFT_BANK_TO_FLAT",
                "ELEM_RIGHT_BANK_TO_FLAT",
                "ELEM_DIAG_LEFT_BANK_TO_FLAT",
                "ELEM_DIAG_RIGHT_BANK_TO_FLAT",
                "ELEM_LEFT_EIGHTH_TO_ORTHOGONAL",
                "ELEM_RIGHT_EIGHTH_TO_ORTHOGONAL",
                "ELEM_LEFT_EIGHTH_BANK_TO_ORTHOGONAL",
                "ELEM_RIGHT_EIGHTH_BANK_TO_ORTHOGONAL",
            ]
            if include_descending:
                completion_piece_names += [
                    "ELEM_FLAT_TO_25_DEG_DOWN",
                    "ELEM_25_DEG_DOWN",
                    "ELEM_25_DEG_DOWN_TO_FLAT",
                    "ELEM_60_DEG_DOWN_TO_FLAT",
                    "ELEM_DIAG_25_DEG_DOWN_TO_FLAT",
                    "ELEM_DIAG_60_DEG_DOWN_TO_FLAT",
                ]
            completion_piece_ids = [
                SEGMENT_NUMS[name]
                for name in completion_piece_names
            ]
            completion_piece_id_set = set(completion_piece_ids)
            successors = {}
            for prev_piece, next_pieces in constraint_dict.items():
                allowed_next_piece_ids = {
                    next_piece[0]
                    for next_piece in next_pieces
                    if next_piece[0] in completion_piece_id_set
                }
                successors[prev_piece] = tuple(
                    (seg_num, 0)
                    for seg_num in completion_piece_ids
                    if seg_num in allowed_next_piece_ids
                )
            self.successors[include_descending] = successors
        return self.successors[include_descending]

    @staticmethod
    def segment_repairs_station_entry_state(prev_def, track_def, cur_direction, next_direction, goal_direction):
        cur_direction = int(cur_direction)
        next_direction = int(next_direction)
        goal_direction = int(goal_direction)
        return (
            (prev_def.bank_end != TRACK_BANK_NONE and track_def.bank_end == TRACK_BANK_NONE)
            or (prev_def.vangle_end != TRACK_SLOPE_NONE and track_def.vangle_end == TRACK_SLOPE_NONE)
            or ((cur_direction & 3) != (goal_direction & 3) and (next_direction & 3) != (cur_direction & 3))
            or ((cur_direction & 4) and not (next_direction & 4))
        )

    def piece_passes_fast_prune(self, col_data, piece):
        if self.goal is None:
            return True

        seg_num, _seg_flag = piece
        track_def = TRACK_DEFINITIONS[seg_num]
        prev_def = TRACK_DEFINITIONS[col_data.pieces[-1][0]]
        next_pt, next_direction = project_piece_endpoint(col_data.v, TRACK_COORDINATES[seg_num])
        goal_pt = self.goal.v.pt
        goal_direction = int(self.goal.v.direction)
        cur_dist = point_manhattan_dist(col_data.v.pt, goal_pt)
        next_dist = point_manhattan_dist(next_pt, goal_pt)
        repairs_entry_state = self.segment_repairs_station_entry_state(
            prev_def,
            track_def,
            col_data.v.direction,
            next_direction,
            goal_direction,
        )
        changes_direction = (int(next_direction) & 3) != (int(col_data.v.direction) & 3)
        direction_is_not_opposite_goal = not direction_is_opposite(next_direction, goal_direction)

        if next_pt == goal_pt and not (
            int(next_direction) == goal_direction
            and track_def.bank_end == TRACK_BANK_NONE
            and track_def.vangle_end == TRACK_SLOPE_NONE
        ):
            return False

        if (
            next_dist > cur_dist
            and not repairs_entry_state
            and not (changes_direction and direction_is_not_opposite_goal)
        ):
            return False

        seg_name = SEGMENTS[seg_num]
        if "QUARTER_TURN_5_TILES" in seg_name and cur_dist < self.large_turn_min_dist:
            return False
        if "EIGHTH" in seg_name and cur_dist < self.diagonal_transition_min_dist:
            return repairs_entry_state
        return True

    def neighbor_func(self, d):
        self.bump_reject_count("expanded")
        completion_successors = self.get_successors(include_descending=self.include_descending)
        neighbors = []
        successors = completion_successors.get(d.pieces[-1], ())
        if not successors:
            self.bump_reject_count("no_successor")
        for piece in successors:
            self.bump_reject_count("successor_candidate")
            seg_num, seg_flag = piece
            if not self.piece_passes_fast_prune(d, piece):
                self.bump_reject_count("pruned")
                continue
            if not piece_has_compatible_transition(d.pieces[-1][0], seg_num):
                self.bump_reject_count("pruned")
                continue
            actual_piece = completion_piece_with_flags(
                d.pieces[-1], seg_num, seg_flag, self.env.chain_lift_flat_continuation,
            )

            try:
                col_data = get_collision_for_segment(actual_piece, d, verbose=False, stop_early=True, skip_flat=True)
            except AssertionError:
                self.bump_reject_count("collision")
                continue
            if col_data.collided:
                self.bump_reject_count("collision")
                continue

            neighbors.append(col_data)
            self.bump_reject_count("successor_generated")
        return neighbors

    def bounded_out_of_bounds(self, d):
        if out_of_bounds(d, self.bounds):
            self.bump_reject_count("out_of_bounds")
            return True
        return False

    def eq_func(self, c1, c2):
        track_def1 = TRACK_DEFINITIONS[c1.pieces[-1][0]]
        track_def2 = TRACK_DEFINITIONS[c2.pieces[-1][0]]
        return (
            c1.v == c2.v
            and track_def1.vangle_end == track_def2.vangle_start
            and track_def1.bank_end == track_def2.bank_start
            and segment_ends_diagonal(c1.pieces[-1][0])
            == segment_starts_diagonal(c2.pieces[-1][0])
        )

    def segment_path(self):
        env = self.env
        if not env.track_elements_inv or not env.col_datas:
            return None, "no_track"

        start_c = env.col_datas[-1].copy()
        goal_c = env.col_datas[0].copy()
        start_c.pieces = [env.track_elements_inv[-1]]
        goal_c.pieces = [env.track_elements_inv[0]]

        self.bounds = bounds_around_points(start_c.v.pt, goal_c.v.pt, self.bounds_margin)
        self.include_descending = start_c.v.pt.z > goal_c.v.pt.z
        self.goal = goal_c
        self.search_reject_counts = self.empty_reject_counts()
        try:
            success, path = astar.astar(
                start=start_c,
                goal=goal_c,
                out_of_bounds_func=self.bounded_out_of_bounds,
                neighbor_func=self.neighbor_func,
                heuristic=manhattan_track_dist,
                eq_func=self.eq_func,
                max_iterations=self.max_expansions,
                heuristic_weight=self.heuristic_weight,
            )
        finally:
            search_counts = dict(self.search_reject_counts or {})
            self.bounds = None
            self.include_descending = False
            self.goal = None
            self.search_reject_counts = None

        self.last_search_reject_counts = {
            **self.empty_reject_counts(),
            **search_counts,
        }

        if not success:
            if self.last_search_reject_counts.get("expanded", 0) >= self.max_expansions:
                self.last_search_reject_counts["search_budget"] += 1
            else:
                self.last_search_reject_counts["frontier_exhausted"] += 1
            for key, value in self.last_search_reject_counts.items():
                env.astar_no_path_reject_counts[key] = env.astar_no_path_reject_counts.get(key, 0) + int(value)
            return None, "no_path"

        return [node.pieces[-1] for node in reversed(path)], "success"

    def station_cache_key(self, build_mask):
        env = self.env
        if not hasattr(env, "col_datas") or not env.col_datas:
            return None
        cur_v = env.col_datas[-1].v
        cur_pt = cur_v.pt
        block_pieces = env.block_pieces if hasattr(env, "block_pieces") else []
        track_elements_inv = env.track_elements_inv if hasattr(env, "track_elements_inv") else []
        return (
            env._state_key(),
            len(block_pieces),
            len(track_elements_inv),
            tuple(env.get_current_partial_block_sequence()),
            int(cur_pt.x),
            int(cur_pt.y),
            int(cur_pt.z),
            int(cur_v.direction),
            tuple(env.track_elements_inv[-3:]),
            tuple(int(v) for v in np.flatnonzero(build_mask)),
        )

    def station_action_mask(self, build_mask):
        env = self.env
        locked_mask = self.locked_station_action_mask(build_mask)
        if locked_mask is not None:
            env._last_station_mask_used_astar = True
            env._last_astar_mask_reason = "locked_path"
            return locked_mask, "locked_path"

        if not env._in_closure_phase():
            return None, "before_closure_phase"
        if not env._inside_station_completion_neighborhood():
            return None, "not_in_neighborhood"
        if env.get_current_partial_block_sequence():
            return None, "not_full_segment"

        cache_key = self.station_cache_key(build_mask)
        if cache_key is not None and cache_key in env.astar_station_cache:
            cached = env.astar_station_cache[cache_key]
            env.astar_station_cache_hits += 1
            self.last_search_reject_counts = dict(cached.get("reject_counts", self.empty_reject_counts()))
            segment_path = cached.get("segment_path")
            action = cached.get("action")
            reason = cached.get("reason", "no_path")
        else:
            env.astar_station_cache_misses += 1
            segment_path, reason = self.segment_path()
            action = None
            if segment_path:
                action = env._track_piece_action_for_completion_segment(segment_path[0], build_mask)
                if action is None:
                    reason = "no_action_mapping"
            if cache_key is not None:
                env.astar_station_cache[cache_key] = {
                    "reason": reason,
                    "action": action,
                    "segment_path": list(segment_path) if segment_path else None,
                    "reject_counts": dict(self.last_search_reject_counts),
                }
        if action is None or not segment_path or action >= len(build_mask):
            return None, reason

        env.locked_completion_segments = list(segment_path)
        env.locked_path_consumed_full_count = len(env.track_elements_inv)
        env.locked_path_started_count += 1
        if env.track_coords_at_locked_path_start is None:
            env.track_coords_at_locked_path_start = float(len(env.col_datas[-1].points))
        station_mask = np.zeros_like(build_mask, dtype=bool)
        station_mask[action] = True
        return station_mask, "success"

    def clear_locked_completion_path(self, invalidated=False):
        env = self.env
        if env.locked_completion_segments and invalidated:
            env.locked_path_invalidated_count += 1
        env.locked_completion_segments = []
        assert hasattr(env, "track_elements_inv")
        env.locked_path_consumed_full_count = len(env.track_elements_inv)

    def advance_locked_completion_path(self):
        env = self.env
        assert hasattr(env, "track_elements_inv")
        full_count = len(env.track_elements_inv)
        if full_count < env.locked_path_consumed_full_count:
            self.clear_locked_completion_path(invalidated=True)
            return

        while env.locked_completion_segments and full_count > env.locked_path_consumed_full_count:
            env.locked_completion_segments.pop(0)
            env.locked_path_consumed_full_count += 1
        if not env.locked_completion_segments and env.reached_station:
            cur_num_pts, _remaining_dist = env.estimate_final_length()
            if cur_num_pts >= max(0, int(env.min_track_coords)):
                env.locked_path_completed_count += 1

    def locked_station_action_mask(self, build_mask):
        env = self.env
        self.advance_locked_completion_path()
        if not env.locked_completion_segments:
            return None

        action = env._track_piece_action_for_completion_segment(
            env.locked_completion_segments[0],
            build_mask,
        )
        if action is None:
            self.clear_locked_completion_path(invalidated=True)
            return None

        station_mask = np.zeros_like(build_mask, dtype=bool)
        station_mask[action] = True
        return station_mask

class RLClosureGen2(StepwiseTargetGridCoasterEnv3):
    """Build tracks towards the station with closure-specific actions and rewards."""

    ENV_LABEL = "RLClosureGen2"
    backtrack_action_index = len(BLOCK_PIECES) + 1
    BASE_CLOSURE_FEATURE_DIM = 10
    closure_feature_dim = BASE_CLOSURE_FEATURE_DIM

    TERMINAL_REASON_CODES = {
        None: 0,
        "reached_station": 1,
        "no_valid_actions": 2,
        "excessive_backtracking": 3,
        "max_track_coords": 4,
        "max_sparse_coords": 5,
    }
    TERMINAL_REASON_NAMES = {
        code: name or ""
        for name, code in TERMINAL_REASON_CODES.items()
    }

    MODE_IDS = {
        "build": 0,
        "backtrack": 1,
        "build_towards_station": 2,
    }
    ASTAR_MASK_REASON_CODES = {
        "not_in_neighborhood": 0,
        "success": 1,
        "no_track": 2,
        "not_full_segment": 3,
        "no_path": 4,
        "no_action_mapping": 5,
        "locked_path": 6,
        "before_closure_phase": 7,
        "before_station_mode_min_length": 8,
        "backtrack": 9,
    }
    ASTAR_REJECT_DIAGNOSTIC_KEYS = (
        "expanded",
        "successor_candidate",
        "successor_generated",
        "no_successor",
        "pruned",
        "collision",
        "out_of_bounds",
        "search_budget",
        "frontier_exhausted",
    )
    TARGET_REWARD_COMPONENT_KEYS = (
        "target_dense_weighted_reward",
        "target_low_intensity_terminal_success_bonus",
        "target_high_intensity_terminal_success_bonus",
        "scaled_closure_reward",
        "backtrack_reward",
        "sparse_coord_overflow_penalty",
    )

    def __init__(self, config):
        config = copy.copy(config)
        config["size"] = self.GRID_SIZE
        closure_min_track_coords = int(config.get("min_track_coords", 0))
        self.closure_phase_start_ratio = float(config.get("closure_phase_start_ratio", 0.8))
        self.station_mode_min_length_ratio = float(config.get("station_mode_min_length_ratio", 0.5))
        assert 0.0 <= self.station_mode_min_length_ratio <= 1.0, "station_mode_min_length_ratio must be between 0 and 1: "f"{self.station_mode_min_length_ratio}"
        self.force_station_mode_in_closure_phase = bool(config.get("force_station_mode_in_closure_phase", True))
        self.build_requires_astar_in_closure_phase = bool(config.get("build_requires_astar_in_closure_phase", True))
        config["dist_to_station"] = True
        config["learned_end"] = False
        config["strict_station_return"] = True
        config["explicit_backtrack_action"] = True
        assert not config.get('linear_reward', False)
        config['linear_reward'] = False
        config["min_track_coords"] = 0
        self.curriculum_stage_index = 0
        self._base_closure_terminal_bonus = float(config.get("closure_terminal_bonus", 10.0))
        self.sparse_coord_overflow_penalty = float(config.get("sparse_coord_overflow_penalty", 10.0))
        self.astar_completion = self._make_astar_completion(config)
        self.closure_terminal_bonus = self._base_closure_terminal_bonus
        self._last_terminal_reason = None
        self.sparse_coord_overflow_name = ""
        self.sparse_coord_overflow_count = 0
        super().__init__(config)
        if self.target_intensity_bucket_sampling == "max_only":
            assert "max" in self.target_sampler.target_intensity_buckets, "RLClosureGen2 max_only sampling requires a max target bucket"
            assert self.max_mode_target_loss_scales, "RLClosureGen2 max_only sampling requires max_mode_target_loss_scales for its configured size"
        self._base_max_track_coords = int(config.get("max_track_coords", 262))
        self._base_max_backtracks = self.max_backtracks
        self.min_track_coords = closure_min_track_coords
        self._last_build_towards_station_mask_count = 0
        self._last_station_mask_used_astar = False
        self._last_astar_mask_reason = "not_in_neighborhood"
        self._cached_mode_action_masks_key = None
        self._cached_mode_action_masks_value = None
        self.target_length_reward_power = float(config.get("target_length_reward_power", 1.0))

    def _make_astar_completion(self, config):
        return AStarCompletion(self, config)

    def reset(self, *, seed=None, options=None, targets=None):
        self._reset_action_mode_diagnostics()
        self.astar_assisted = False
        self.backtrack_sequence_start_track_coords = -1.0
        self.backtrack_sequence_start_station_mode_eligible = -1.0
        self.locked_completion_segments = []
        if hasattr(self, "track_elements_inv"):
            self.locked_path_consumed_full_count = len(self.track_elements_inv)
        else:
            self.locked_path_consumed_full_count = 0
        self.closure_phase_steps = 0
        self.closure_phase_build_masked_steps = 0
        self.closure_phase_astar_build_allowed_steps = 0
        self.locked_path_started_count = 0
        self.locked_path_action_count = 0
        self.locked_path_completed_count = 0
        self.locked_path_invalidated_count = 0
        self.astar_station_cache = {}
        self.astar_station_cache_hits = 0
        self.astar_station_cache_misses = 0
        self.pre_closure_station_actions = 0
        self.closure_fallback_station_actions = 0
        self.closure_astar_station_actions = 0
        self.locked_station_actions = 0
        self.astar_failed_forced_backtrack_steps = 0
        self.track_coords_at_closure_phase_start = None
        self.track_coords_at_locked_path_start = None
        self.track_coords_at_reached_station = None
        self.sparse_coord_overflow_name = ""
        self.sparse_coord_overflow_count = 0
        self._cached_mode_action_masks_key = None
        self._cached_mode_action_masks_value = None
        self.max_track_coords = self._base_max_track_coords
        self.max_backtracks = self._base_max_backtracks
        self.closure_terminal_bonus = self._base_closure_terminal_bonus
        obs, info = super().reset(seed=seed, options=options, targets=targets)
        env_label = self.ENV_LABEL
        print(
            f"{env_label} starting episode: "
            f"pid={os.getpid()} "
            f"episode={self.cur_episode} "
            f"target_intensity_bucket={self.target_intensity_bucket} "
            f"target_intensity={self.targets.get('intensity_ratio', None)} "
            f"initial_actual_intensity={self.cur_values.get('intensity_ratio', None)}",
            flush=True,
        )
        self._update_min_remaining_dist_seen()
        info = self._get_info()
        return obs, info

    def _track_observation_space(self):
        space = Dict(OrderedDict(super()._track_observation_space().spaces))
        space["observations"].spaces["closure_inputs"] = Box(low=-np.inf, high=np.inf, shape=(self.BASE_CLOSURE_FEATURE_DIM,), dtype=np.float32)
        space["action_mask"] = Dict({
            "mode": Box(low=0, high=1, shape=(len(self.MODE_IDS),), dtype=bool),
            "track_type": Box(low=0, high=1, shape=(self.num_actions,), dtype=bool),
            "track_piece_towards_station": Box(low=0, high=1, shape=(self.num_actions,), dtype=bool),
        })
        return space

    def __closure_feature_vector(self):
        if not self.col_datas:
            base_features = np.zeros((self.BASE_CLOSURE_FEATURE_DIM,), dtype=np.float32)
        else:
            cur_v = self.col_datas[-1].v
            start_v = self.col_datas[0].v
            size = self.size if self.size is not None else (1, 1, 1)
            dx = (float(start_v.pt.x) - float(cur_v.pt.x)) / max(1.0, float(size[0]))
            dy = (float(start_v.pt.y) - float(cur_v.pt.y)) / max(1.0, float(size[1]))
            dz = (float(start_v.pt.z) - float(cur_v.pt.z)) / max(1.0, float(size[2]))
            remaining_dist = point_manhattan_dist(start_v.pt, cur_v.pt)
            dist_norm = float(remaining_dist) / max(1.0, float(sum(size)))
            cur_num_pts, _remaining_dist = self.estimate_final_length()
            num_starting_pts = 20
            progress_denom = max(1.0, float(self.max_track_coords - num_starting_pts))
            raw_track_progress = (float(cur_num_pts) - float(num_starting_pts)) / progress_denom
            track_progress = self._cap_scalar_with_warning(raw_track_progress, 0.0, 1.0, "closure_state", "track_progress")

            start_direction = int(start_v.direction) & 3
            cur_direction = int(cur_v.direction) & 3
            heading_delta = ((start_direction - cur_direction + 2) % 4) - 2
            heading_delta = float(heading_delta) / 2.0

            if self.track_elements_inv:
                first_seg_num = self.track_elements_inv[0][0]
                last_seg_num = self.track_elements_inv[-1][0]
                first_def = TRACK_DEFINITIONS[first_seg_num]
                last_def = TRACK_DEFINITIONS[last_seg_num]
                slope_match = float(last_def.vangle_end == first_def.vangle_start)
                bank_match = float(last_def.bank_end == first_def.bank_start)
                diagonal_match = float(segment_ends_diagonal(last_seg_num) == segment_starts_diagonal(first_seg_num))
            else:
                slope_match = bank_match = diagonal_match = 0.0
            direction_match = float(cur_direction == start_direction)

            base_features = np.asarray([
                dx,
                dy,
                dz,
                dist_norm,
                heading_delta,
                direction_match,
                slope_match,
                bank_match,
                diagonal_match,
                track_progress,
            ], dtype=np.float32)
        return base_features

    def _track_observation(self):
        obs = super()._track_observation()
        observations = OrderedDict(obs["observations"])
        observations["closure_inputs"] = self.__closure_feature_vector()
        obs["observations"] = observations
        mode_mask, build_mask, station_mask = self._mode_action_masks()
        obs["action_mask"] = {
            "mode": mode_mask,
            "track_type": build_mask,
            "track_piece_towards_station": station_mask,
        }
        self._last_build_towards_station_mask_count = int(np.sum(station_mask))
        if self.warn_observation_space_violations:
            self._warn_observation_space_violations(obs, space=self.observation_space, path="action_mode_obs")
        return obs

    def _get_info(self):
        info = super()._get_info()
        min_remaining_dist = self.min_remaining_dist_seen
        if not np.isfinite(min_remaining_dist):
            min_remaining_dist = -1.0
        info["build_actions"] = float(self.build_actions)
        info["backtrack_actions"] = float(self.backtrack_actions)
        info["station_actions"] = float(self.station_actions)
        info["station_mask_onehot_steps"] = float(self.station_mask_onehot_steps)
        info["station_mask_empty_steps"] = float(self.station_mask_empty_steps)
        info["min_remaining_dist_seen"] = float(min_remaining_dist)
        info["entered_7x7x7_count"] = float(self.entered_7x7x7_count)
        info["astar_mask_used_count"] = float(self.astar_mask_used_count)
        info["astar_assisted"] = float(self.astar_assisted)
        info["astar_attempt_count"] = float(self.astar_attempt_count)
        info["astar_success_count"] = float(self.astar_success_count)
        info["astar_no_track_count"] = float(self.astar_no_track_count)
        info["astar_not_full_segment_count"] = float(self.astar_not_full_segment_count)
        info["astar_no_path_count"] = float(self.astar_no_path_count)
        info["astar_no_action_mapping_count"] = float(self.astar_no_action_mapping_count)
        for key in self.ASTAR_REJECT_DIAGNOSTIC_KEYS:
            info[f"astar_no_path_{key}_count"] = float(self.astar_no_path_reject_counts.get(key, 0))
            info[f"last_astar_{key}_count"] = float(
                self.astar_completion.last_search_reject_counts.get(key, 0)
                if self.astar_completion is not None else 0
            )
        info["max_backtracks"] = self.max_backtracks
        info["sparse_coord_overflow"] = float(self.sparse_coord_overflow_count > self.max_sparse_coords)
        info["sparse_coord_overflow_count"] = float(self.sparse_coord_overflow_count)
        info["max_sparse_coords"] = float(self.max_sparse_coords)
        return info

    def is_done(self):
        self._last_terminal_reason = None

        overflow_name, overflow_count = self._sparse_coord_overflow()
        self.sparse_coord_overflow_name = overflow_name
        self.sparse_coord_overflow_count = overflow_count
        if overflow_name:
            self._last_terminal_reason = "max_sparse_coords"
            return True

        cur_num_pts, _remaining_dist = self.estimate_final_length()
        if self.reached_station and cur_num_pts >= max(0, int(self.min_track_coords)):
            self._last_terminal_reason = "reached_station"
            return True
        if np.sum(self.valid_actions) == 0:
            self._last_terminal_reason = "no_valid_actions"
            return True
        if self.num_consecutive_backtracks > 100 or self.num_backtracks > self.max_backtracks:
            self._last_terminal_reason = "excessive_backtracking"
            return True
        return False

    def step(self, action, seg_num=None, seg_flags=0):
        mode = int(np.asarray(action["mode"]).item())
        self._record_backtrack_sequence_start(mode)
        in_closure_phase = self._in_closure_phase()
        locked_path_before = bool(self.locked_completion_segments)
        closure_started_before = self.track_coords_at_closure_phase_start is not None
        if in_closure_phase:
            if self.track_coords_at_closure_phase_start is None:
                self.track_coords_at_closure_phase_start = float(len(self.col_datas[-1].points))
            self.closure_phase_steps += 1
            mode_mask, build_mask, station_mask = self._mode_action_masks()
            if not mode_mask[self.MODE_IDS["build"]] and np.any(station_mask):
                self.closure_phase_build_masked_steps += 1
            elif mode_mask[self.MODE_IDS["build"]] and self._last_station_mask_used_astar and np.any(build_mask):
                self.closure_phase_astar_build_allowed_steps += 1
            if (
                mode_mask[self.MODE_IDS["backtrack"]]
                and not mode_mask[self.MODE_IDS["build"]]
                and not mode_mask[self.MODE_IDS["build_towards_station"]]
                and self._inside_station_completion_neighborhood()
                and self._last_astar_mask_reason in {"no_path", "no_action_mapping"}
            ):
                self.astar_failed_forced_backtrack_steps += 1

        obs, reward, terminated, truncated, info = self._action_mode_step(action, seg_num, seg_flags)
        if (
            not closure_started_before
            and self.track_coords_at_closure_phase_start is None
            and self._in_closure_phase()
        ):
            self.track_coords_at_closure_phase_start = float(len(self.col_datas[-1].points))
        station_mask_used_astar = bool(info.get("station_mask_used_astar", 0.0) >= 0.5)
        if mode == self.MODE_IDS["build_towards_station"]:
            if not in_closure_phase:
                self.pre_closure_station_actions += 1
            else:
                if station_mask_used_astar:
                    self.closure_astar_station_actions += 1
                if locked_path_before:
                    self.locked_station_actions += 1
                if not station_mask_used_astar and not locked_path_before:
                    self.closure_fallback_station_actions += 1
        if locked_path_before:
            self.locked_path_action_count += 1
        if self.reached_station and self.track_coords_at_reached_station is None:
            self.track_coords_at_reached_station = float(len(self.col_datas[-1].points))

        closure_start_coords = self.track_coords_at_closure_phase_start
        locked_start_coords = self.track_coords_at_locked_path_start
        reached_station_coords = self.track_coords_at_reached_station
        closure_phase_extra_coords = 0.0
        if closure_start_coords is not None:
            end_coords = (
                reached_station_coords
                if reached_station_coords is not None
                else float(len(self.col_datas[-1].points))
            )
            closure_phase_extra_coords = max(0.0, float(end_coords) - float(closure_start_coords))
        info["closure_phase"] = float(in_closure_phase)
        info["locked_path_active"] = float(bool(self.locked_completion_segments))
        info["locked_path_remaining_segments"] = float(len(self.locked_completion_segments))
        info["locked_path_started_count"] = float(self.locked_path_started_count)
        info["locked_path_action_count"] = float(self.locked_path_action_count)
        info["locked_path_completed_count"] = float(self.locked_path_completed_count)
        info["locked_path_invalidated_count"] = float(self.locked_path_invalidated_count)
        info["astar_station_cache_hits"] = float(self.astar_station_cache_hits)
        info["astar_station_cache_misses"] = float(self.astar_station_cache_misses)
        info["closure_phase_steps"] = float(self.closure_phase_steps)
        info["closure_phase_build_masked_steps"] = float(self.closure_phase_build_masked_steps)
        info["closure_phase_astar_build_allowed_steps"] = float(self.closure_phase_astar_build_allowed_steps)
        info["pre_closure_station_actions"] = float(self.pre_closure_station_actions)
        info["closure_fallback_station_actions"] = float(self.closure_fallback_station_actions)
        info["closure_astar_station_actions"] = float(self.closure_astar_station_actions)
        info["locked_station_actions"] = float(self.locked_station_actions)
        info["astar_failed_forced_backtrack_steps"] = float(self.astar_failed_forced_backtrack_steps)
        info["track_coords_at_closure_phase_start"] = float(closure_start_coords if closure_start_coords is not None else -1.0)
        info["track_coords_at_locked_path_start"] = float(locked_start_coords if locked_start_coords is not None else -1.0)
        info["track_coords_at_reached_station"] = float(reached_station_coords if reached_station_coords is not None else -1.0)
        info["closure_phase_extra_coords"] = float(closure_phase_extra_coords)
        info["backtrack_sequence_start_track_coords"] = self.backtrack_sequence_start_track_coords
        info["backtrack_sequence_start_station_mode_eligible"] = self.backtrack_sequence_start_station_mode_eligible
        info["station_mode_min_track_coords"] = self._station_mode_min_track_coords()
        info["num_consecutive_backtracks"] = self.num_consecutive_backtracks
        return obs, reward, terminated, truncated, info

    def _station_mode_min_track_coords(self):
        return self.station_mode_min_length_ratio * float(max(0, int(self.min_track_coords)))

    def _record_backtrack_sequence_start(self, mode):
        if mode != self.MODE_IDS["backtrack"]:
            self.backtrack_sequence_start_track_coords = -1.0
            self.backtrack_sequence_start_station_mode_eligible = -1.0
        elif self.backtrack_sequence_start_track_coords < 0.0:
            cur_num_pts, _remaining_dist = self.estimate_final_length()
            self.backtrack_sequence_start_track_coords = float(cur_num_pts)
            self.backtrack_sequence_start_station_mode_eligible = float(cur_num_pts >= self._station_mode_min_track_coords())

    def _reset_action_mode_diagnostics(self):
        self.build_actions = 0
        self.backtrack_actions = 0
        self.station_actions = 0
        self.station_mask_onehot_steps = 0
        self.station_mask_empty_steps = 0
        self.entered_7x7x7_count = 0
        self.astar_mask_used_count = 0
        self.astar_attempt_count = 0
        self.astar_success_count = 0
        self.astar_no_track_count = 0
        self.astar_not_full_segment_count = 0
        self.astar_no_path_count = 0
        self.astar_no_action_mapping_count = 0
        self.astar_no_path_reject_counts = { key: 0 for key in self.ASTAR_REJECT_DIAGNOSTIC_KEYS }
        if self.astar_completion is not None:
            self.astar_completion.last_search_reject_counts = self.astar_completion.empty_reject_counts()
        self.min_remaining_dist_seen = float("inf")
        self.high_bucket_max_intensity_reached = None
        self.high_bucket_best_intensity_during_episode = None
        self.high_bucket_intensity_at_termination = None
        self.target_reward_component_totals = { name: 0.0 for name in self.TARGET_REWARD_COMPONENT_KEYS }
        self.target_reward_component_bucket_totals = {
            bucket: {name: 0.0 for name in self.TARGET_REWARD_COMPONENT_KEYS}
            for bucket in ("low", "high", "max")
        }
        self.target_reward_component_step_count = 0
        self.target_reward_component_bucket_step_counts = {
            "low": 0,
            "high": 0,
            "max": 0,
        }

    def _accumulate_target_reward_components(self, components):
        bucket = self.target_intensity_bucket
        bucket_totals = self.target_reward_component_bucket_totals.get(bucket)
        self.target_reward_component_step_count += 1
        if bucket_totals is not None:
            self.target_reward_component_bucket_step_counts[bucket] += 1
        for name in self.TARGET_REWARD_COMPONENT_KEYS:
            value = float(components.get(name, 0.0))
            self.target_reward_component_totals[name] += value
            if bucket_totals is not None:
                bucket_totals[name] += value

    def _add_target_reward_component_totals_to_info(self, info):
        info["episode_target_reward_component_step_count"] = float(self.target_reward_component_step_count)
        for name, value in self.target_reward_component_totals.items():
            info[f"episode_total_{name}"] = float(value)
        bucket = self.target_intensity_bucket
        bucket_totals = self.target_reward_component_bucket_totals.get(bucket)
        if bucket_totals is None:
            return
        info[f"{bucket}_episode_target_reward_component_step_count"] = float(self.target_reward_component_bucket_step_counts[bucket])
        for name, value in bucket_totals.items():
            info[f"{bucket}_episode_total_{name}"] = float(value)

    def _update_min_remaining_dist_seen(self):
        if not self.col_datas:
            return
        _cur_num_pts, remaining_dist = self.estimate_final_length()
        self.min_remaining_dist_seen = min(self.min_remaining_dist_seen, float(remaining_dist))

    def _update_high_bucket_intensity_diagnostics(self, *, terminal=False):
        if self.target_intensity_bucket != "high":
            return
        intensity = float(self.cur_values["intensity_ratio"])
        if self.high_bucket_max_intensity_reached is None:
            self.high_bucket_max_intensity_reached = intensity
        else:
            self.high_bucket_max_intensity_reached = max(float(self.high_bucket_max_intensity_reached), intensity)
        self.high_bucket_best_intensity_during_episode = self.high_bucket_max_intensity_reached
        if terminal:
            self.high_bucket_intensity_at_termination = intensity

    def _add_high_bucket_intensity_diagnostics_to_info(self, info):
        if self.target_intensity_bucket != "high":
            return
        current_max = self.high_bucket_max_intensity_reached
        current_best = self.high_bucket_best_intensity_during_episode
        if current_max is not None:
            info["high_bucket_max_intensity_reached"] = float(current_max)
        if current_best is not None:
            info["high_bucket_best_intensity_during_episode"] = float(current_best)
        if self.high_bucket_intensity_at_termination is not None:
            info["high_bucket_intensity_at_termination"] = float(self.high_bucket_intensity_at_termination)

    def _mode_action_masks_cache_key(self):
        assert hasattr(self, "locked_completion_segments")
        assert hasattr(self, "valid_actions")
        mask_bytes = np.asarray(self.valid_actions, dtype=bool).astype(np.uint8).tobytes()
        return (
            self._state_key(),
            mask_bytes,
            tuple(self.get_current_partial_block_sequence()),
            bool(self._in_closure_phase()),
        )

    def _cached_mode_action_masks(self, cache_key):
        if cache_key != self._cached_mode_action_masks_key:
            return None
        if self._cached_mode_action_masks_value is None:
            return None
        mode_mask, build_mask, station_mask, station_mask_used_astar, astar_reason = (
            self._cached_mode_action_masks_value
        )
        self._last_station_mask_used_astar = bool(station_mask_used_astar)
        self._last_astar_mask_reason = astar_reason
        return (
            np.array(mode_mask, dtype=bool, copy=True),
            np.array(build_mask, dtype=bool, copy=True),
            np.array(station_mask, dtype=bool, copy=True),
        )

    def _store_mode_action_masks_cache(self, cache_key, mode_mask, build_mask, station_mask):
        self._cached_mode_action_masks_key = cache_key
        self._cached_mode_action_masks_value = (
            np.array(mode_mask, dtype=bool, copy=True),
            np.array(build_mask, dtype=bool, copy=True),
            np.array(station_mask, dtype=bool, copy=True),
            bool(self._last_station_mask_used_astar),
            self._last_astar_mask_reason,
        )
        return (
            np.array(mode_mask, dtype=bool, copy=True),
            np.array(build_mask, dtype=bool, copy=True),
            np.array(station_mask, dtype=bool, copy=True),
        )

    def _base_build_action_mask(self, candidate_cache=None):
        mask = np.array(self.valid_actions, dtype=bool)
        if self.backtrack_action_index is not None and self.backtrack_action_index < len(mask):
            mask[self.backtrack_action_index] = False
        # mask = self._filter_bad_first_station_entry_actions(mask)
        mask = self._filter_early_station_return_actions(mask, candidate_cache=candidate_cache)
        return mask

    def _filter_early_station_return_actions(self, mask, candidate_cache=None):
        if not np.any(mask) or not self.col_datas:
            return mask

        if self.min_track_coords <= 0:
            return mask

        station_pt = self.col_datas[0].v.pt
        filtered = np.array(mask, dtype=bool, copy=True)
        for action in np.flatnonzero(mask):
            candidate = self._candidate_state_for_track_piece(int(action), candidate_cache=candidate_cache)
            if candidate is None:
                continue
            if candidate["pt"] != station_pt:
                continue
            if candidate["projected_track_coords"] < self.min_track_coords:
                filtered[int(action)] = False
        return filtered

    def _candidate_state_for_track_piece(self, action, candidate_cache=None):
        if candidate_cache is not None and action in candidate_cache:
            return candidate_cache[action]
        if action not in INDEX_TO_BLOCK_PIECE:
            if candidate_cache is not None:
                candidate_cache[action] = None
            return None
        piece_tuple = INDEX_TO_BLOCK_PIECE[action]
        block_piece = BLOCK_PIECES[piece_tuple]
        seg_flags = CHAIN_LIFT_FLAGS if self.chain_lifts[action] else 0

        if block_piece.ending_piece:
            partial_sequence = tuple(self.get_current_partial_block_sequence() + [piece_tuple])
            if partial_sequence not in BLOCK_PIECE_SEQUENCE_TO_SEGMENT:
                if candidate_cache is not None:
                    candidate_cache[action] = None
                return None
            seg_num, _seg_name = BLOCK_PIECE_SEQUENCE_TO_SEGMENT[partial_sequence]
            col_data = get_collision_for_segment(
                (seg_num, seg_flags),
                self.col_datas[-1],
                stop_early=True,
                copy=True,
                verbose=False,
                skip_flat=True,
                limit_intensity=self.limit_intensity,
            )
            if col_data.collided:
                if candidate_cache is not None:
                    candidate_cache[action] = None
                return None
            candidate_state = {
                "pt": col_data.v.pt,
                "direction": col_data.v.direction,
                "block_piece": block_piece,
                "projected_track_coords": len(col_data.points),
            }
            if candidate_cache is not None:
                candidate_cache[action] = candidate_state
            return candidate_state

        partial_sequence = tuple(self.get_current_partial_block_sequence() + [piece_tuple])
        compatible_seg_nums = SEGMENTS_BY_STARTING_PIECES.get(partial_sequence)
        if not compatible_seg_nums:
            if candidate_cache is not None:
                candidate_cache[action] = None
            return None
        seg_num = compatible_seg_nums[0]
        new_point, collided, _err_msg = get_collision_for_block_piece(
            block_piece,
            seg_num,
            seg_flags,
            self.col_datas[-1],
            verbose=False,
            skip_flat=True,
            limit_intensity=self.limit_intensity,
            ignore_z=self.dataset_test,
            start_v=self.start_point,
        )
        if collided or new_point is None:
            if candidate_cache is not None:
                candidate_cache[action] = None
            return None
        candidate_state = {
            "pt": new_point["pt"],
            "direction": new_point["v"].direction,
            "block_piece": block_piece,
            "projected_track_coords": len(self.col_datas[-1].points),
        }
        if candidate_cache is not None:
            candidate_cache[action] = candidate_state
        return candidate_state

    def _inside_station_completion_neighborhood(self):
        if not self.col_datas:
            return False

        cur_pt = self.col_datas[-1].v.pt
        station_pt = self.col_datas[0].v.pt
        return (
            abs(cur_pt.x - station_pt.x) <= 4
            and abs(cur_pt.y - station_pt.y) <= 4
            and abs(cur_pt.z - station_pt.z) <= 4
        )

    def _track_piece_action_for_completion_segment(self, segment, build_mask):
        seg_num = int(segment[0])
        block_sequence = SEGMENT_TO_BLOCK_PIECE_SEQUENCE.get(seg_num)
        if not block_sequence:
            return None

        partial_sequence = tuple(self.get_current_partial_block_sequence())
        if partial_sequence:
            if (
                len(partial_sequence) >= len(block_sequence)
                or tuple(block_sequence[:len(partial_sequence)]) != partial_sequence
            ):
                return None
            piece_tuple = block_sequence[len(partial_sequence)]
        else:
            piece_tuple = block_sequence[0]

        action = BLOCK_PIECE_TO_INDEX.get(piece_tuple)
        if action is None or action >= len(build_mask):
            return None
        if int(segment[1]) & CHAIN_LIFT_FLAGS:
            assert hasattr(self, "chain_lifts")
            self.chain_lifts[int(action)] = True
        return int(action)

    def _target_length_reward_factor(self, cur_num_pts):
        if self.min_track_coords <= 0:
            return 1.0
        raw_linear_factor = float(cur_num_pts) / float(self.min_track_coords)
        linear_factor = self._cap_scalar_with_warning(raw_linear_factor, 0.0, 1.0, "target_length_reward", "target_length_reward_factor")
        reward_power = self._cap_scalar_with_warning(self.target_length_reward_power, 0.0, float("inf"), "target_length_reward", "target_length_reward_power")
        return linear_factor ** reward_power

    def _in_closure_phase(self):
        closure_track_coords = max(float(self.max_track_coords), float(self.min_track_coords))
        if closure_track_coords <= 0:
            return False
        cur_num_pts, remaining_dist = self.estimate_final_length()
        if cur_num_pts < self.min_track_coords:
            return False
        estimated_completed_length = float(cur_num_pts) + float(remaining_dist)
        threshold = closure_track_coords * max(0.0, self.closure_phase_start_ratio)
        return estimated_completed_length >= threshold

    def _build_towards_station_action_mask(self, build_mask, candidate_cache=None):
        self._last_station_mask_used_astar = False
        min_coords = self._station_mode_min_track_coords()
        cur_num_pts, _remaining_dist = self.estimate_final_length()
        if not self.locked_completion_segments and min_coords > 0.0 and float(cur_num_pts) < min_coords:
            self._last_astar_mask_reason = "before_station_mode_min_length"
            return np.zeros_like(build_mask, dtype=bool)

        astar_mask, astar_reason = self.astar_completion.station_action_mask(build_mask)
        self._last_astar_mask_reason = astar_reason
        if astar_mask is not None:
            self._last_station_mask_used_astar = True
            return astar_mask

        station_mask = np.zeros_like(build_mask, dtype=bool)
        for action in np.flatnonzero(build_mask):
            candidate = self._candidate_state_for_track_piece(int(action), candidate_cache=candidate_cache)
            if candidate is not None:
                station_mask[action] = candidate["block_piece"].is_towards_station(
                    self.col_datas[-1].v, candidate["pt"], candidate["direction"], self.col_datas[0].v.pt,
                )
        return station_mask

    def _mode_action_masks(self):
        cache_key = self._mode_action_masks_cache_key()
        cached_masks = self._cached_mode_action_masks(cache_key)
        if cached_masks is not None:
            return cached_masks

        candidate_cache = {}
        build_mask = self._base_build_action_mask(candidate_cache=candidate_cache)
        station_mask = self._build_towards_station_action_mask(build_mask, candidate_cache=candidate_cache)
        has_build_action = bool(np.any(build_mask))
        has_station_action = bool(np.any(station_mask))
        mode_mask = np.array(
            [
                has_build_action,
                self._can_backtrack() and not (has_build_action or has_station_action),
                has_station_action,
            ],
            dtype=bool,
        )
        if not np.any(mode_mask):
            mode_mask[self.MODE_IDS["build"]] = True

        locked_path_active = bool(self.locked_completion_segments and np.any(station_mask))
        force_backtrack_after_astar_failure = (
            self._in_closure_phase()
            and self._inside_station_completion_neighborhood()
            and self._last_astar_mask_reason in {"no_path", "no_action_mapping"}
            and not locked_path_active
            and self._can_backtrack()
        )
        if force_backtrack_after_astar_failure:
            mode_mask = np.array([False, True, False], dtype=bool)
            return self._store_mode_action_masks_cache(
                cache_key,
                mode_mask,
                np.zeros_like(build_mask, dtype=bool),
                np.zeros_like(station_mask, dtype=bool),
            )
        if not self._in_closure_phase():
            if locked_path_active:
                return self._store_mode_action_masks_cache(
                    cache_key,
                    np.array([False, False, True], dtype=bool),
                    np.zeros_like(build_mask, dtype=bool),
                    station_mask,
                )
            return self._store_mode_action_masks_cache(cache_key, mode_mask, build_mask, station_mask)

        original_build_mask = build_mask
        build_mask = build_mask.copy()
        station_mask = np.array(station_mask, dtype=bool, copy=True)
        astar_station_mask = bool(self._last_station_mask_used_astar and np.any(station_mask))

        if self.build_requires_astar_in_closure_phase:
            if astar_station_mask:
                build_mask &= station_mask
            else:
                build_mask[:] = False

        if self.force_station_mode_in_closure_phase and np.any(station_mask):
            build_mask[:] = False
        has_build_action = bool(np.any(build_mask))
        has_station_action = bool(np.any(station_mask))

        mode_mask = np.array(
            [
                has_build_action,
                bool(self._can_backtrack() and not (has_build_action or has_station_action)),
                has_station_action,
            ],
            dtype=bool,
        )
        if not np.any(mode_mask):
            build_mask = original_build_mask
            mode_mask[self.MODE_IDS["build"]] = True
        if locked_path_active and np.any(station_mask):
            mode_mask[:] = False
            mode_mask[self.MODE_IDS["build_towards_station"]] = True
            build_mask[:] = False
        return self._store_mode_action_masks_cache(cache_key, mode_mask, build_mask, station_mask)

    def _action_mode_step(self, action, seg_num=None, seg_flags=0):
        mode = int(np.asarray(action["mode"]).item())
        track_piece = int(np.asarray(action["track_type"]).item())
        mode_mask, build_mask, station_mask = self._mode_action_masks()
        station_mask_count = int(np.sum(station_mask))
        station_mask_used_astar = self._last_station_mask_used_astar
        astar_mask_reason = self._last_astar_mask_reason
        astar_mask_reason_code = self.ASTAR_MASK_REASON_CODES.get(astar_mask_reason, -1)
        inside_station_neighborhood = bool(self._inside_station_completion_neighborhood())
        assert mode_mask[mode], f"Invalid RLClosureGen2 mode action: {mode}"

        self._update_min_remaining_dist_seen()
        if mode == self.MODE_IDS["build"]:
            self.build_actions += 1
        elif mode == self.MODE_IDS["backtrack"]:
            self.backtrack_actions += 1
        elif mode == self.MODE_IDS.get("build_towards_station"):
            self.station_actions += 1

        if station_mask_count == 0:
            self.station_mask_empty_steps += 1
        elif station_mask_count == 1:
            self.station_mask_onehot_steps += 1
        if inside_station_neighborhood:
            self.entered_7x7x7_count += 1
        if astar_mask_reason not in {"not_in_neighborhood","not_full_segment","before_closure_phase"}:
            self.astar_attempt_count += 1
        if astar_mask_reason == "success":
            self.astar_success_count += 1
        elif astar_mask_reason == "no_track":
            self.astar_no_track_count += 1
        elif astar_mask_reason == "not_full_segment":
            self.astar_not_full_segment_count += 1
        elif astar_mask_reason == "no_path":
            self.astar_no_path_count += 1
        elif astar_mask_reason == "no_action_mapping":
            self.astar_no_action_mapping_count += 1
        if station_mask_used_astar:
            self.astar_mask_used_count += 1

        if mode == self.MODE_IDS["backtrack"]:
            track_type = self.backtrack_action_index
            self.valid_actions[track_type] = True
        elif mode == self.MODE_IDS.get("build_towards_station"):
            assert station_mask[track_piece], f"Invalid build_towards_station track_piece action: {track_piece}"
            track_type = track_piece
            if station_mask_used_astar:
                # A* has already selected this exact completion piece. During
                # the locked sequence, its one-hot action intentionally bypasses
                # the regular action masks used for policy-selected pieces.
                self.valid_actions[track_type] = True
                self.astar_assisted = True
        else:
            assert build_mask[track_piece], f"Invalid build track_piece action: {track_piece}"
            track_type = track_piece

        obs, _base_reward, terminated, truncated, info = StepwiseTargetGridCoasterEnv.step(
            self, {"track_type": track_type}, seg_num, seg_flags
        )
        terminal_reason = self._last_terminal_reason
        info["terminal_reason_code"] = self.TERMINAL_REASON_CODES.get(terminal_reason, -1)
        closed = bool(terminated and terminal_reason == "reached_station")
        info["closed"] = float(closed)
        info["closed_by_policy"] = float(closed and not self.astar_assisted)
        info["closed_with_astar"] = float(closed and self.astar_assisted)
        info["curriculum_stage"] = self.curriculum_stage_index
        info["max_track_coords"] = self.max_track_coords
        info["min_track_coords"] = self.min_track_coords
        info["max_backtracks"] = self.max_backtracks
        if self.last_step_was_backtrack:
            assert hasattr(self, "last_backtrack_refund")
            assert hasattr(self, "last_backtrack_removed_count")
            info["backtrack_refund_reward"] = float(self.last_backtrack_refund)
            info["backtrack_removed_count"] = float(self.last_backtrack_removed_count)
        else:
            info["backtrack_refund_reward"] = 0.0
            info["backtrack_removed_count"] = 0.0

        target_dense_reward = 0.0 if self.last_step_was_backtrack else float(self.prev_loss - self.loss)
        backtrack_reward = float(self.last_backtrack_reward) if self.last_step_was_backtrack else 0.0
        reward = target_dense_reward + backtrack_reward

        cur_num_pts, _remaining_dist = self.estimate_final_length()
        target_length_factor = self._target_length_reward_factor(cur_num_pts)
        terminal_components = self._target_terminal_reward_components(
            target_length_factor=target_length_factor,
            terminal_reward_enabled=closed,
        )
        closure_multiplier = terminal_components["closure_multiplier"]
        target_terminal_quality_factor = terminal_components["target_terminal_quality_factor"]
        scaled_closure_reward = terminal_components["scaled_closure_reward"]
        low_intensity_terminal_success_bonus = terminal_components["target_low_intensity_terminal_success_bonus"]
        high_intensity_terminal_success_bonus = terminal_components["target_high_intensity_terminal_success_bonus"]
        reward += terminal_components["target_terminal_reward"]
        sparse_coord_overflow_penalty = 0.0
        if terminal_reason == "max_sparse_coords" and self.target_intensity_bucket != "max":
            sparse_coord_overflow_penalty = -max(0.0, float(self.sparse_coord_overflow_penalty))
            reward += sparse_coord_overflow_penalty
        if not self.last_step_was_backtrack:
            self.rewards[-1] = float(reward)
        self._update_min_remaining_dist_seen()
        self._update_high_bucket_intensity_diagnostics(terminal=bool(terminated or truncated))
        self._accumulate_target_reward_components(
            {
                "target_dense_weighted_reward": target_dense_reward,
                "target_low_intensity_terminal_success_bonus": low_intensity_terminal_success_bonus,
                "target_high_intensity_terminal_success_bonus": high_intensity_terminal_success_bonus,
                "scaled_closure_reward": scaled_closure_reward,
                "backtrack_reward": backtrack_reward,
                "sparse_coord_overflow_penalty": sparse_coord_overflow_penalty,
            }
        )
        info.update(self._get_info())
        info["action_mode"] = float(mode)
        info["build_towards_station_mask_count"] = float(station_mask_count)
        info["next_build_towards_station_mask_count"] = float(self._last_build_towards_station_mask_count)
        info["station_mask_used_astar"] = float(station_mask_used_astar)
        info["inside_station_7x7x7"] = float(inside_station_neighborhood)
        info["inside_station_9x9x9"] = float(inside_station_neighborhood)
        info["astar_mask_reason_code"] = float(astar_mask_reason_code)
        info["astar_feasibility_before"] = float(station_mask_used_astar)
        info["astar_feasibility_after"] = float(self._last_station_mask_used_astar)
        info["target_quality_closure_multiplier"] = float(closure_multiplier)
        info["target_dense_reward"] = float(target_dense_reward)
        info["target_dense_weighted_reward"] = float(target_dense_reward)
        info["backtrack_reward"] = float(backtrack_reward)
        info["sparse_coord_overflow_penalty"] = float(sparse_coord_overflow_penalty)
        info["target_length_reward_factor"] = float(target_length_factor)
        info["scaled_closure_reward"] = float(scaled_closure_reward)
        info["target_low_intensity_terminal_success_bonus"] = float(low_intensity_terminal_success_bonus)
        info["target_high_intensity_terminal_success_bonus"] = float(high_intensity_terminal_success_bonus)
        target_intensity_bucket_score = float(info["target_intensity_bucket_score"])
        target_intensity_bucket_success = bool(info["target_intensity_bucket_success"])
        info["closed_target_intensity_bucket_score"] = float(closed * target_intensity_bucket_score)
        info["closed_target_intensity_bucket_success"] = float(closed and target_intensity_bucket_success)
        low_intensity_bucket = bool(info["target_low_intensity_episode"])
        high_intensity_bucket = bool(info["target_high_intensity_episode"])
        max_intensity_bucket = bool(info["target_max_intensity_episode"])
        info["closed_low_intensity_bucket_success"] = float(closed and low_intensity_bucket and target_intensity_bucket_success)
        info["closed_high_intensity_bucket_success"] = float(closed and high_intensity_bucket and target_intensity_bucket_success)
        info["closed_max_intensity_bucket_success"] = float(closed and max_intensity_bucket and target_intensity_bucket_success)
        info["closed_low_intensity_bucket_score"] = float(closed * low_intensity_bucket * target_intensity_bucket_score)
        info["closed_high_intensity_bucket_score"] = float(closed * high_intensity_bucket * target_intensity_bucket_score)
        info["closed_max_intensity_bucket_score"] = float(closed * max_intensity_bucket * target_intensity_bucket_score)
        info["target_terminal_quality_factor"] = float(target_terminal_quality_factor)
        self._add_target_reward_component_totals_to_info(info)
        self._add_high_bucket_intensity_diagnostics_to_info(info)
        info.pop("max_track_coords", None)
        info.pop("max_sparse_coords", None)
        return obs, reward, terminated, truncated, info
