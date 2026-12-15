# trackrl

"""Shared descent/braking/A* completion using only the local Python simulator."""

import math
import time
from dataclasses import dataclass
from types import SimpleNamespace

import astar
from openrct2 import *
from geo import Point, manhattan_track_dist, out_of_bounds
from collisions import CollisionData, get_collision_for_segment
from track.track_dataset import load_generated_track_template, load_or_build_constraint_dict

@dataclass
class HeuristicClosureResult:
    track: object
    failure_reason: str
    astar_stats: dict
    elapsed_s: float

class PrefixClosureError(ValueError):
    """A required piece could not be placed while preparing for A*."""

def _simulate_piece(piece, col_data):
    return get_collision_for_segment(piece, col_data, verbose=False, stop_early=True, skip_flat=True)

def _collision_reason(context, piece, col_data):
    reason = f"{context}: {SEGMENTS[piece[0]]} collided"
    if hasattr(col_data, "err_msg") and col_data.err_msg:
        reason += f": {col_data.err_msg.strip()}"
    return reason

def prepare_prefix_for_closure(pieces, col_data, *, chain_lift_flat_continuation=False, split_forced_descent_drops=False, raw_track=False):
    """Extend pieces in place and return the simulation state before A*."""
    def place(piece, context, detail="", raw_context=None):
        next_state = _simulate_piece(piece, col_data)
        if next_state.collided:
            if raw_track:
                raise ValueError(f"{raw_context or context}: {next_state.err_msg}")
            raise PrefixClosureError(_collision_reason(context + detail, piece, next_state))
        pieces.append(piece)
        return next_state

    if not raw_track:
        # A rejected placement can leave a partially built final physics block.
        if col_data.collided:
            raise PrefixClosureError(_collision_reason("invalid generation prefix", pieces[-1], col_data))
        assert list(col_data.pieces) == list(pieces), "Completion track elements must match the simulated prefix"

    continuation = get_next_piece_to_flat(
        TRACK_COORDINATES[pieces[-1][0]], TRACK_DEFINITIONS[pieces[-1][0]],
        chain_lift_flat_continuation=chain_lift_flat_continuation,
    )
    for seg_name, seg_flag in continuation:
        piece = (SEGMENT_NUMS[seg_name], seg_flag)
        if not raw_track:
            previous_def = TRACK_DEFINITIONS[pieces[-1][0]]
            next_def = TRACK_DEFINITIONS[piece[0]]
            assert (previous_def.vangle_end, previous_def.bank_end) == (
                next_def.vangle_start, next_def.bank_start
            ), f"Invalid continuation: {SEGMENTS[pieces[-1][0]]} -> {seg_name}"
        col_data = place(piece, "continuation to flat failed", raw_context=f"continuation to flat failed at {seg_name}")

    if col_data.v.pt.z > 0:
        flat_to_down = (SEGMENT_NUMS["ELEM_FLAT_TO_25_DEG_DOWN"], 0)
        down = (SEGMENT_NUMS["ELEM_25_DEG_DOWN"], 0)
        down_to_flat = (SEGMENT_NUMS["ELEM_25_DEG_DOWN_TO_FLAT"], 0)
        flat = (SEGMENT_NUMS["ELEM_FLAT"], 0)
        col_data = place(flat_to_down, "descent transition to ground failed")
        last_down_start = None
        down_count = 0

        def projected_highest_drop(state):
            state = _simulate_piece(down_to_flat, state)
            if state.collided:
                return None
            state = _simulate_piece(flat, state)
            if state.collided:
                return None
            return state._vars["highest_drop_height"]

        while col_data.v.pt.z > 2:
            if split_forced_descent_drops and last_down_start is not None:
                current_drop = projected_highest_drop(col_data)
                next_down = _simulate_piece(down, col_data)
                next_drop = None if next_down.collided else projected_highest_drop(next_down)
                if current_drop is not None and next_drop is not None and current_drop < 12 <= next_drop:
                    # Replace the preceding down piece before crossing the low-drop penalty boundary.
                    pieces.pop()
                    col_data = last_down_start
                    for piece in (down_to_flat, flat, flat_to_down):
                        col_data = place(piece, "descent drop-height interruption failed")
                    last_down_start = None
                    continue

            last_down_start = col_data
            col_data = place(down, "descent to ground failed", f" after {down_count} down pieces")
            down_count += 1

        col_data = place(down_to_flat, "descent flatten-out failed")
    elif col_data.v.pt.z < 0:
        flat_to_up = (SEGMENT_NUMS["ELEM_FLAT_TO_25_DEG_UP"], CHAIN_LIFT_FLAGS)
        up = (SEGMENT_NUMS["ELEM_25_DEG_UP"], CHAIN_LIFT_FLAGS)
        up_to_flat = (SEGMENT_NUMS["ELEM_25_DEG_UP_TO_FLAT"], CHAIN_LIFT_FLAGS)
        col_data = place(flat_to_up, "ascent transition to ground failed")
        up_count = 0
        while col_data.v.pt.z < -2:
            col_data = place(up, "ascent to ground failed", f" after {up_count} up pieces")
            up_count += 1
        col_data = place(up_to_flat, "ascent flatten-out failed")

    if raw_track and col_data.v.pt.z != 0:
        raise ValueError(f"track did not return to ground before A* completion: z={col_data.v.pt.z}")
    assert col_data.v.pt.z == 0

    brake = (SEGMENT_NUMS["ELEM_BRAKES"], 6)
    while col_data.speed_mph > 20:
        next_state = _simulate_piece(brake, col_data)
        if next_state.collided:
            break
        pieces.append(brake)
        col_data = next_state
    return col_data

class HeuristicClosure:
    def __init__(self, constraint_dict, config):
        self.constraint_dict = constraint_dict
        self.max_track_length = config["size"][:2]
        self.window_size = config["window_size"]
        self.chain_lift_flat_continuation = bool(config.get("chain_lift_flat_continuation", False))
        self.use_openrct_vehicle_physics = bool(config.get("use_openrct_vehicle_physics", False))
        self.split_forced_descent_drops = bool(config.get("split_forced_descent_drops", False))
        self.last_failure_reason = None
        self.last_completion_failure_reason = None
        self.last_completion_astar_stats = None

    def track_from_prefix(self, env, num, generator_name):
        pieces = env.track_elements_inv
        num_pieces_gen = len(pieces)
        try:
            col_data = prepare_prefix_for_closure(
                pieces, env.col_datas[-1],
                chain_lift_flat_continuation=self.chain_lift_flat_continuation,
                split_forced_descent_drops=self.split_forced_descent_drops,
            )
        except PrefixClosureError as exc:
            self.last_failure_reason = str(exc)
            return None, None

        track = load_generated_track_template()
        track.elements = pieces
        track.num_backtracks = env.num_backtracks
        track.backtrack_units_removed = env.backtrack_units_removed
        track.num_pieces_gen = num_pieces_gen
        track.dist_to_station = manhattan_track_dist(col_data, env.col_datas[0])
        if hasattr(env, 'cur_values'):
            track.cur_values = env.cur_values
        if hasattr(env, 'targets'):
            track.targets = env.targets
        if hasattr(env, 'current_goal'):
            track.name = f'{generator_name}_g{env.current_goal}_ws{self.window_size}_{num}'
        else:
            track.name = f'{generator_name}_ws{self.window_size}_{num}'
        return track, col_data

    def complete_track(self, elements, start_c=None, goal_c=None, vert_down=False):
        self.last_completion_failure_reason = None
        self.last_completion_astar_stats = None
        if start_c is None:
            if self.max_track_length == math.inf:
                start_point = Point(100, 100, 0)
            else:
                start_point = Point(self.max_track_length[0] // 2, self.max_track_length[1] // 2, 0)
            goal_c = CollisionData.new(start_point, use_openrct_vehicle_physics=self.use_openrct_vehicle_physics)
            start_c = goal_c.copy()

        col_datas = []
        for segment in elements:
            start_c = _simulate_piece(segment, start_c)
            col_datas.append(start_c)
            assert not start_c.collided, start_c.err_msg

        goal_c.pieces = [elements[0]]
        start_c.pieces = [elements[-1]]
        assert elements[0] != (0, 0)

        completion_pieces = [
            "ELEM_RIGHT_QUARTER_TURN_3_TILES", "ELEM_LEFT_QUARTER_TURN_3_TILES",
            "ELEM_FLAT", "ELEM_S_BEND_LEFT", "ELEM_S_BEND_RIGHT",
        ]
        if vert_down:
            completion_pieces = [
                "ELEM_FLAT_TO_25_DEG_DOWN", "ELEM_25_DEG_DOWN_TO_FLAT", "ELEM_25_DEG_DOWN",
            ] + completion_pieces
        completion_pieces = [SEGMENT_NUMS[name] for name in completion_pieces]

        def neighbor_func(state):
            assert not state.collided
            assert self.constraint_dict
            last_piece = state.pieces[-1]
            if last_piece not in self.constraint_dict:
                print("Unrecognized piece:", last_piece, SEGMENTS[last_piece[0]])
                print("constraint dict:", self.constraint_dict)
                raise Exception

            next_pieces = self.constraint_dict[last_piece]
            neighbors = []
            for seg_num in completion_pieces:
                if any(seg_num == piece[0] for piece in next_pieces):
                    neighbor = _simulate_piece((seg_num, 0), state)
                    if not neighbor.collided:
                        neighbors.append(neighbor)
            return neighbors

        def eq_func(c1, c2):
            end = TRACK_DEFINITIONS[c1.pieces[-1][0]]
            start = TRACK_DEFINITIONS[c2.pieces[-1][0]]
            return c1.v == c2.v and end.bank_end == start.bank_start

        first_neighbors = neighbor_func(start_c)
        first_neighbors_out_of_bounds = [
            out_of_bounds(neighbor)
            for neighbor in first_neighbors
        ]
        first_neighbors_all_out_of_bounds = bool(
            first_neighbors
            and all(first_neighbors_out_of_bounds)
        )
        if first_neighbors_all_out_of_bounds:
            first_piece_names = [
                SEGMENTS[neighbor.pieces[-1][0]]
                for neighbor in first_neighbors
            ]
            self.last_completion_failure_reason = (
                "all first A* completion candidates are out of bounds "
                f"from start {start_c.v.pt} toward goal {goal_c.v.pt}; "
                f"first candidates: {first_piece_names}"
            )
        success, output, astar_stats = astar.astar(
            start=start_c,
            goal=goal_c,
            out_of_bounds_func=out_of_bounds,
            neighbor_func=neighbor_func,
            heuristic=manhattan_track_dist,
            eq_func=eq_func,
            return_stats=True,
        )
        self.last_completion_astar_stats = {
            **astar_stats,
            "start_x": start_c.v.pt.x,
            "start_y": start_c.v.pt.y,
            "start_z": start_c.v.pt.z,
            "start_direction": start_c.v.direction,
            "goal_x": goal_c.v.pt.x,
            "goal_y": goal_c.v.pt.y,
            "goal_z": goal_c.v.pt.z,
            "goal_direction": goal_c.v.direction,
            "start_piece": SEGMENTS[start_c.pieces[-1][0]],
            "goal_piece": SEGMENTS[goal_c.pieces[-1][0]],
            "first_candidate_count": len(first_neighbors),
            "first_candidate_out_of_bounds_count": sum(
                int(is_out_of_bounds)
                for is_out_of_bounds in first_neighbors_out_of_bounds
            ),
            "first_candidate_all_out_of_bounds": int(first_neighbors_all_out_of_bounds),
            "first_candidate_piece_names": "|".join(
                SEGMENTS[neighbor.pieces[-1][0]]
                for neighbor in first_neighbors
            ),
        }
        if not success:
            err_msg = output
            if self.last_completion_failure_reason is None:
                if not first_neighbors:
                    self.last_completion_failure_reason = (
                        f"no first A* completion candidates from last piece {SEGMENTS[start_c.pieces[-1][0]]}: {err_msg}"
                    )
                else:
                    self.last_completion_failure_reason = (
                        f"A* could not find a path from start {start_c.v.pt} "
                        f"toward goal {goal_c.v.pt}: {err_msg}"
                    )
            self.last_completion_astar_stats["failure_reason"] = self.last_completion_failure_reason
            return [], []

        path = output[::-1]
        col_datas.extend(path)
        return [state.pieces[-1] for state in path], col_datas

def create_completion_finalizer(config):
    return HeuristicClosure(load_or_build_constraint_dict(), config)

def complete_generated_track(finalizer, env, track_num=0):
    """Complete a copy of the prefix; never launch OpenRCT2 or write a track.

    Prefix preparation appends to track_elements_inv, so
    isolate that list and simulation state from the live training environment.
    """
    start = time.perf_counter()
    prefix = SimpleNamespace(
        col_datas=[env.col_datas[0], env.col_datas[-1].copy()],
        track_elements_inv=list(env.track_elements_inv),
        num_backtracks=env.num_backtracks,
        backtrack_units_removed=env.backtrack_units_removed,
        cur_values=dict(env.cur_values),
        targets=dict(env.targets),
    )
    track, _col_data = finalizer.track_from_prefix(prefix, track_num, "CompletedEnvTrackGen")
    if track is None:
        return HeuristicClosureResult(
            None,
            finalizer.last_failure_reason or "track generation failed after policy stop",
            {}, time.perf_counter() - start,
        )

    completion, col_datas = finalizer.complete_track(track.elements)
    stats = dict(finalizer.last_completion_astar_stats or {})
    if not completion:
        return HeuristicClosureResult(
            None,
            finalizer.last_completion_failure_reason or "track completion failed",
            stats, time.perf_counter() - start,
        )
    track.elements += completion
    final_col_data = col_datas[-1]
    if not track.add_entrance_exit(list(final_col_data.points.values())):
        return HeuristicClosureResult(
            None, "could not add entrance/exit", stats,
            time.perf_counter() - start,
        )
    track.rltg2_completed = True
    return HeuristicClosureResult(track, "", stats, time.perf_counter() - start)
