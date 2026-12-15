# trackrl

import copy, os, csv, time
from collections import OrderedDict

import numpy as np
from gymnasium.spaces import Box, Dict, Discrete

from collisions import *
from target_features import *
from gen_envs.targets import *
from openrct2.segments import *
from gen_envs.ml_grid import MLGridChannelsMixin
from openrct2 import LAST_TRACK_PIECE_FEATURE_DIM
from gen_envs.utils import coords_to_centered_crop_coords
from gen_envs.base import GridCoasterEnv, MAX_VALUE

class TargetGridCoasterEnv(GridCoasterEnv):
    num_flat_channels = len(TARGET_RANGES) * 2 + 14 #+ len(BANK_MAPPING) + len(VANGLE_MAPPING)

    #action_feat_matrix = np.stack([featurize_block_piece(bp) for bp in BLOCK_PIECES.values()], axis=0).astype(np.float32)
    #action_feat_dim = int(action_feat_matrix.shape[1])
    
    def __init__(self, config):
        self.min_track_coords = config.get('min_track_coords', 100)
        max_mode_target_loss_scales = resolve_max_mode_target_loss_scales(
            config.get("max_mode_target_loss_scales", {}),
            config.get("size"),
        )
        self.max_mode_target_loss_scales = {
            str(name): float(scale)
            for name, scale in max_mode_target_loss_scales.items()
        }
        self.clip_warning_limit_per_key = int(config.get("clip_warning_limit_per_key", 5))
        self.warn_observation_space_violations = bool(config.get("warn_observation_space_violations", False))
        self.observation_space_warning_interval = int(config.get("observation_space_warning_interval", 1))
        self._clip_warning_counts = {}
        super().__init__(config)

    def _warn_limited(self, key, message):
        #count = self._clip_warning_counts.get(key, 0)
        #if count >= self.clip_warning_limit_per_key:
        #    return
        print(message, flush=True)
        #count += 1
        #self._clip_warning_counts[key] = count
        #if count == self.clip_warning_limit_per_key:
        #    print(
        #        f"WARNING clipping: suppressing further warnings for {key}",
        #        flush=True,
        #    )

    def _clip_target_norm(self, value, low, high, context, name):
        clipped = max(low, min(high, value))
        if clipped != value:
            self._warn_limited(
                ("target_norm", context, name),
                "WARNING target normalization clipping: "
                f"env={type(self).__name__} episode={getattr(self, 'cur_episode', None)} "
                f"step={getattr(self, 'iter', None)} context={context} name={name} "
                f"value={float(value)} clipped={float(clipped)} "
                f"range=({float(low)}, {float(high)})",
            )
        return clipped

    def _cap_scalar_with_warning(self, value, low, high, context, name):
        capped = value
        if value < low:
            capped = low
        elif value > high:
            capped = high
        if capped != value:
            episode = self.cur_episode if hasattr(self, "cur_episode") else None
            step = self.iter if hasattr(self, "iter") else None
            '''
            self._warn_limited(
                ("scalar_cap", context, name),
                (
                    "WARNING scalar value capped: "
                    f"env={type(self).__name__} episode={episode} step={step} "
                    f"context={context} name={name} value={float(value)} "
                    f"capped={float(capped)} range=({float(low)}, {float(high)})"
                ),
            )
            '''
        return capped

    def _positive_error_with_warning(self, value, context, name):
        return self._cap_scalar_with_warning(value, 0.0, float("inf"), context, name)

    def _target_loss_error(self, raw_error):
        assert hasattr(self, "linear_reward"), "linear_reward not set"
        assert raw_error >= 0.0, f"target loss error must be nonnegative: {raw_error}"
        if not self.linear_reward:
            return raw_error
        return raw_error / (raw_error + 1.0)

    def _target_state_actual_value(self, raw_actual_value):
        assert hasattr(self, "linear_reward"), "linear_reward not set"
        if not self.linear_reward:
            return raw_actual_value
        return raw_actual_value / (abs(raw_actual_value) + 1.0)

    def _warn_observation_space_violations(self, obs, space=None, path="obs"):
        if not self.warn_observation_space_violations:
            return
        interval = self.observation_space_warning_interval
        if interval > 1 and path in {"obs", "closure_obs", "action_mode_obs"}:
            if hasattr(self, "iter") and self.iter % interval != 0:
                return
        if space is None:
            if hasattr(self, "observation_space"):
                space = self.observation_space
            else:
                space = self.get_observation_space()
        if isinstance(space, Dict):
            for key, subspace in space.spaces.items():
                if key in obs:
                    self._warn_observation_space_violations(obs[key], subspace, f"{path}.{key}")
            return
        if not isinstance(space, Box):
            return

        arr = np.asarray(obs)
        if arr.size == 0:
            return
        low = np.asarray(space.low)
        high = np.asarray(space.high)
        finite_low = np.isfinite(low)
        finite_high = np.isfinite(high)
        below = finite_low & (arr < low)
        above = finite_high & (arr > high)
        if not (np.any(below) or np.any(above)):
            return
        self._warn_limited(
            ("observation_space", path),
            "WARNING observation outside declared space: "
            f"env={type(self).__name__} episode={getattr(self, 'cur_episode', None)} "
            f"step={getattr(self, 'iter', None)} path={path} "
            f"dtype={arr.dtype} shape={arr.shape} "
            f"min={float(np.min(arr))} max={float(np.max(arr))} "
            f"below_count={int(np.sum(below))} above_count={int(np.sum(above))}",
        )
    
    def update_physics(self, seg_num=None, seg_flags=None, block_piece=None, from_scratch=False):
        super().update_physics(seg_num, seg_flags, block_piece, from_scratch=from_scratch)
        if self.size is None: return

        if not self.piece_based or block_piece is None or block_piece.ending_piece:
            self.update_target_arrays()
        else:
            self.prev_loss = self.loss
    
    def get_cur_values(self, final_col_data=None):
        if final_col_data is None:
            final_col_data = self.col_datas[-1]
        return ride_target_values(final_col_data)

    def _log_raw_norms(self, raw_norms: dict, cur_num_pts: int, length_proportion: float):
        """Append raw (unclipped) normalized values to a per-worker CSV."""
        # Choose where logs go (customize if you have a results dir)
        log_dir = self.log_dir
        os.makedirs(log_dir, exist_ok=True)

        fname = os.path.join(log_dir, f"raw_norm_worker{self.worker_index}.csv")

        # Stable column order: timestamp, iter info, then one column per target name
        target_names = [t.name for t in self.target_ranges]
        header = ["t_unix", "episode", "step", "cur_num_pts", "p"] + target_names

        row = [time.time(), self.cur_episode, self.iter, cur_num_pts, length_proportion]
        row += [raw_norms.get(name, "") for name in target_names]

        write_header = not os.path.exists(fname)
        with open(fname, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(header)
            w.writerow(row)

    def update_target_arrays(self):
        if self.size is None: return
        self.cur_values = self.get_cur_values()
        
        target_intensity_bucket = self.target_intensity_bucket if hasattr(self, "target_intensity_bucket") else None
        max_bucket_target = target_intensity_bucket == "max"
        log_interval = self.raw_norm_log_interval
        timestep = self.timestep if hasattr(self, "timestep") else 0
        if log_interval > 0 and (timestep % log_interval) == 0:
            cur_num_pts = len(self.col_datas[-1].points) if self.col_datas else 0
            length_proportion = cur_num_pts / self.max_track_coords
            raw_norms = {}
            for target in self.target_ranges:
                name = target.name
                cur = self.cur_values.get(name, None)

                if cur is None:
                    raw_norms[name] = ""
                    continue

                max_mode_scale = target.max_mode_loss_scale(max_bucket_target, self.max_mode_target_loss_scales)
                if max_mode_scale is not None or target.min_val == target.max_val:
                    _, raw_norms[name] = target.normalized_values(
                        self.targets, cur, max_bucket=max_bucket_target, loss_scale=max_mode_scale,
                    )
                else:
                    denom = float(target.max_val - target.min_val)
                    raw_norms[name] = (float(cur) - float(target.min_val)) / denom if denom != 0 else ""

            self._log_raw_norms(raw_norms, cur_num_pts=cur_num_pts, length_proportion=length_proportion)

        loss = 0
        stats = []
        self.prev_errors = dict(getattr(self, "errors", {}))
        self.errors = {}
        active_target_count = sum(1 for target in self.target_ranges if target.active)
        assert active_target_count > 0, "At least one active target is required"
        for i, target in enumerate(self.target_ranges):
            #print(f"Updating target {target.name} with value {self.cur_values[target.name]}")
            max_mode_scale = target.max_mode_loss_scale(max_bucket_target, self.max_mode_target_loss_scales)
            if max_mode_scale is None and target.min_val == target.max_val == 0:
                assert 0 <= self.cur_values[target.name] <= 1, f"{target.name} out of range: {self.cur_values[target.name]}"
            target_val, actual_val = target.normalized_values(
                self.targets, self.cur_values[target.name], max_bucket=max_bucket_target, loss_scale=max_mode_scale,
            )
            raw_actual_val = actual_val

            target_high = float("inf") if max_mode_scale is not None else MAX_VALUE
            target_val = self._clip_target_norm(target_val, -MAX_VALUE, target_high, "loss_target", target.name)
            
            linear_high_bucket_intensity_target = (
                self.linear_reward
                and target.name == "intensity_ratio"
                and target_intensity_bucket == "high"
            )
            uncapped_target = target.uncapped or linear_high_bucket_intensity_target or max_bucket_target
            error = 0.0
            if uncapped_target:
                if self.linear_reward:
                    actual_val = self._target_state_actual_value(raw_actual_val)
                else:
                    actual_val = self._clip_target_norm(
                        actual_val,
                        -MAX_VALUE,
                        float("inf"),
                        "loss_actual",
                        target.name,
                    )
                #print("Target uncapped", target.name, actual_val, max(-MAX_VALUE, actual_val))
                loss_actual_val = raw_actual_val if self.linear_reward else actual_val
                raw_error = self._positive_error_with_warning(
                    target_val - loss_actual_val,
                    "reward_error",
                    f"{target.name}_uncapped_error",
                )
                if target.active:
                    error = self._target_loss_error(raw_error) * target.weight * (1 / active_target_count)
            else:
                if self.linear_reward:
                    actual_val = self._target_state_actual_value(raw_actual_val)
                else:
                    actual_val = self._clip_target_norm(actual_val, -MAX_VALUE, MAX_VALUE, "loss_actual", target.name)
                loss_actual_val = raw_actual_val if self.linear_reward else actual_val
                raw_error = abs(target_val - loss_actual_val)
                if target.active:
                    error = self._target_loss_error(raw_error) * target.weight * (1 / active_target_count)
            loss += error
            if target.active:
                self.errors[target.name] = error

            self.targets_array[i] = target_val
            self.values_array[i] = actual_val
            stats.append((target_val, actual_val))
            #print(f"Target {target.name}: target={target_val:.2f}, actual={actual_val:.2f}, error={error:.2f}")
            actual_in_range = actual_val >= -MAX_VALUE if uncapped_target else -MAX_VALUE <= actual_val <= MAX_VALUE
            if not actual_in_range:
                raise ValueError(f"Value for {target.name} out of range: {actual_val} (target: {target_val})")
        #print("Target array\t", self.targets_array)
        #print("Actual array\t", list(self.cur_values.values()))
        #print("Values array\t", self.values_array)
        self.prev_loss = self.loss
        self.loss = loss
        self.stats = stats
        self.prev_values = dict(self.cur_values)
      
    def reset(self, *, seed=None, options=None, targets=None):
        self.targets = TargetSampler.sample_reset_targets(self.starting_target_ranges, targets)
        self.cur_values = { target: 0 for target in self.starting_target_ranges }
        #pprint(targets)
        
        self.loss = 0
        self.prev_loss = 0
        
        #self.dist_loss = 0
        #self.prev_dist_loss = 0
        
        obs, info = super().reset(seed, options)
        self.update_target_arrays()
                                
        return obs, info
    
    def get_reward(self):
        return self.prev_loss - self.loss
    
class StepwiseTargetGridCoasterEnv(TargetGridCoasterEnv):
    def __init__(self, config):
        self.dist_to_station = config.get('dist_to_station', False)
        self.linear_reward = config.get('linear_reward', False)
        self.linear_scaling_range = config.get('linear_scaling_range', (0, 1))
        self.ignore_period = config.get('ignore_period', 100) 
        self.max_excitement_delta = config.get('max_excitement_delta', 150)
        super().__init__(config)
        self.initial_target_ranges = list(self.target_ranges) # chosen randomly from the target ranges

    def reset(self, *, seed=None, options=None, targets=None):
        #self.current_goal = 0
        self.targets = TargetSampler.sample_reset_targets(self.starting_target_ranges, targets)
        self.cur_values = { target.name: 0 for target in self.starting_target_ranges }
        #pprint(targets)
        self.initial_targets = dict(self.targets) # chosen randomly from the target ranges
        self.target_ranges = list(self.initial_target_ranges)

        self.loss = 0
        self.prev_loss = 0
        
        #self.dist_loss = 0
        #self.prev_dist_loss = 0
        
        obs, info = GridCoasterEnv.reset(self, seed=seed, options=options)
        #obs = super().reset(seed, options)
        self.update_targets()
        self.update_target_arrays()
                                
        return obs, info

    def get_cur_values(self):
        values = super().get_cur_values()
        if self.dist_to_station:
            cur_num_pts, remaining_dist = self.estimate_final_length()
            dist_ratio = remaining_dist / max(1, (self.size[0] + self.size[1] + self.size[2]))
            dist_ratio = self._cap_scalar_with_warning(dist_ratio, 0.0, 1.0, "state", "dist_to_station_ratio")
            assert 0 <= dist_ratio <= 1, f"dist_ratio {dist_ratio}"
            values['dist_to_station'] = 1.0 - dist_ratio

            #values['reached_station'] = 0
            #if self.reached_station:
            #    values['reached_station'] = 1
        return values
    
    def update_targets(self):
        # decrease the targets to a proportion based on the distance so far.
        if self.linear_reward:
            cur_num_pts, remaining_dist = self.estimate_final_length()
            assert cur_num_pts < self.max_track_coords, f"track too big? ({cur_num_pts} >= {self.max_track_coords})"

            length_proportion = cur_num_pts / self.max_track_coords
            self.targets = {k: v * length_proportion for k, v in self.initial_targets.items()}
            self.target_ranges = [
                target.scaled_range(length_proportion, self.linear_scaling_range)
                for target in self.initial_target_ranges
            ]

    def update_target_arrays(self):
        if self.size is None: return
        self.cur_values = self.get_cur_values()
        
        if not self.linear_reward and len(self.excitements) > self.ignore_period:
            excitement_delta = self.excitements[-1] - self.excitements[-self.ignore_period]
            if excitement_delta > self.max_excitement_delta:
                loss = 0
                stats = []
                target_intensity_bucket = None
                if hasattr(self, "target_intensity_bucket"):
                    target_intensity_bucket = self.target_intensity_bucket
                max_bucket_target = target_intensity_bucket == "max"
                active_target_count = sum(1 for target in self.target_ranges if target.active)
                assert active_target_count > 0, "At least one active target is required"
                for i, target in enumerate(self.target_ranges):
                    assert hasattr(self, 'prev_values'), "prev_values not set"
                    cur_value = self.prev_values[target.name]
                    if target.name == 'intensity_ratio':
                        cur_value = self.cur_values[target.name]

                    max_mode_scale = target.max_mode_loss_scale(max_bucket_target, self.max_mode_target_loss_scales)
                    if max_mode_scale is None and target.min_val == target.max_val == 0:
                        assert 0 <= cur_value <= 1, f"{target.name} out of range: {cur_value}"
                    target_val, actual_val = target.normalized_values(
                        self.targets, cur_value, max_bucket=max_bucket_target, loss_scale=max_mode_scale,
                    )
                    target_high = float("inf") if max_mode_scale is not None else MAX_VALUE
                    target_val = self._clip_target_norm(target_val, -MAX_VALUE, target_high, "excitement_guard_target", target.name)
                    
                    uncapped_target = target.uncapped or max_bucket_target
                    error = 0.0
                    if uncapped_target:
                        actual_val = self._clip_target_norm(actual_val, -MAX_VALUE, float("inf"), "excitement_guard_actual", target.name)
                        if target.active:
                            error = self._positive_error_with_warning(target_val - actual_val, "excitement_guard_reward_error", f"{target.name}_uncapped_error") * target.weight * (1 / active_target_count)
                    else:
                        actual_val = self._clip_target_norm(actual_val, -MAX_VALUE, MAX_VALUE, "excitement_guard_actual", target.name)
                        if target.active:
                            error = abs(target_val - actual_val) * target.weight * (1 / active_target_count)
                    loss += error 
                self.prev_loss = self.loss
                self.loss = loss
                self.stats = stats
                #self.prev_values = dict(self.cur_values)
                return

        super().update_target_arrays()
    
    def step(self, action, seg_num=None, seg_flags=0):
        self.update_targets()
        return super().step(action, seg_num, seg_flags)

    def make_starting_track(self):
        self.start_point = Point(self.size[0]//2, self.size[1]//2, 0) if self.size is not None else Point()
        self.col_datas = [CollisionData.new(self.start_point, use_openrct_vehicle_physics=self.use_openrct_vehicle_physics)]
        self.col_data_of_last_full_piece = self.col_datas[-1]
        
        if self.dataset_test:
            return
        
        # start track with station pieces.
        for i, (seg_name, seg_flags) in enumerate([("ELEM_BEGIN_STATION", 0), ("ELEM_MIDDLE_STATION", 0), ("ELEM_END_STATION", 1<<3)]):
            seg_num = SEGMENT_NUMS[seg_name]
            
            if self.piece_based:
                block_pieces = SEGMENT_TO_BLOCK_PIECE_SEQUENCE[seg_num] # tuple of tuples
            
                for p, piece in enumerate(block_pieces):
                    self.place_block_piece(piece, seg_num=seg_num, seg_name=seg_name, seg_flags=seg_flags)
            else:
                self.place_track_element(seg_num, seg_flags)
                self.update_physics(seg_num, seg_flags)
            assert not self.col_datas[-1].collided
            self.update_targets() ## difference

class StepwiseTargetGridCoasterEnv3(MLGridChannelsMixin, StepwiseTargetGridCoasterEnv):
    ENV_LABEL = "RLTrackGen3"
    GRID_SIZE = (40, 18, 35)
    MODE_IDS = {
        "build": 0,
        "backtrack": 1,
        "stop": 2,
    }
    num_actions = StepwiseTargetGridCoasterEnv.num_actions + 1
    action_feat_matrix = np.concatenate([
        StepwiseTargetGridCoasterEnv.action_feat_matrix,
        np.zeros((1, StepwiseTargetGridCoasterEnv.action_feat_dim), dtype=np.float32),
    ], axis=0)
    action_feat_dim = StepwiseTargetGridCoasterEnv.action_feat_dim

    def __init__(self, config):
        config = copy.copy(config)
        configured_size = tuple(config.get("size", self.GRID_SIZE))
        assert len(configured_size) == 3, configured_size
        assert all(int(value) > 0 for value in configured_size), configured_size
        config["size"] = tuple(int(value) for value in configured_size)
        config["explicit_backtrack_action"] = True
        config.setdefault("backtrack_action_penalty", 0.0)

        self.target_feature_ranges = config.get("target_feature_ranges")
        self._cached_target_inputs = None
        self._cached_target_inputs_targets = None
        self._cached_target_inputs_ranges = None
        self.target_intensity_bucket_score_margin = float(config.get("target_intensity_bucket_score_margin", 100.0))
        self.closure_terminal_bonus = float(config.get("closure_terminal_bonus", 10.0))
        self.target_quality_reward_weight = float(config.get("target_quality_reward_weight", 1.0))
        self.target_quality_closure_power = float(config.get("target_quality_closure_power", 6.0))
        self.target_quality_min_closure_multiplier = float(config.get("target_quality_min_closure_multiplier", 0.0))
        self.target_terminal_reward_quality_power = float(config.get("target_terminal_reward_quality_power", 6.0))
        self.target_low_intensity_terminal_success_bonus = float(config.get("target_low_intensity_terminal_success_bonus", 0.0))
        self.target_high_intensity_terminal_success_bonus = float(config.get("target_high_intensity_terminal_success_bonus", 0.0))

        self.target_sampler = TargetSampler.from_config(config)
        self.target_range_overrides = self.target_sampler.target_range_overrides
        self.target_weight_overrides = self.target_sampler.target_weight_overrides
        self.active_target_names = self.target_sampler.active_target_names
        self.target_intensity_buckets = self.target_sampler.target_intensity_buckets
        self.target_intensity_bucket_sampling = self.target_sampler.target_intensity_bucket_sampling
        self._target_intensity_bucket_cycle_index = self.target_sampler.bucket_cycle_index
        self.target_intensity_bucket = "unknown"
        super().__init__(config)
        if not self.dist_to_station:
            self.starting_target_ranges = [
                target for target in self.starting_target_ranges
                if target.name != "dist_to_station"
            ]
            self.target_ranges = list(self.starting_target_ranges)
            self.initial_target_ranges = list(self.starting_target_ranges)
        target_ranges = self.target_sampler.configured_ranges(self.starting_target_ranges)
        self.starting_target_ranges = list(target_ranges)
        self.initial_target_ranges = list(target_ranges)
        self.target_ranges = list(target_ranges)
        self.cur_values = {target.name: 0 for target in self.target_ranges}

        self.stop_requested = False
        if self.linear_reward:
            self.linear_loss_history = []

    def reset(self, *, seed=None, options=None, targets=None):
        self.stop_requested = False
        self._cached_target_inputs = None
        if self.linear_reward:
            assert hasattr(self, "linear_loss_history"), "linear loss history must be initialized"
            self.linear_loss_history.clear()
        if targets is None:
            targets, self.target_intensity_bucket = self.target_sampler.sample_correlated_targets(self.starting_target_ranges)
            self._target_intensity_bucket_cycle_index = self.target_sampler.bucket_cycle_index
        else:
            targets = dict(targets)
            self.target_intensity_bucket = self.target_sampler.target_intensity_bucket_from_targets(targets)
        return super().reset(seed=seed, options=options, targets=targets)

    def _target_quality(self):
        nonnegative_loss = self._cap_scalar_with_warning(float(self.loss), 0.0, float("inf"), "terminal_reward_quality", "target_loss")
        return 1.0 / (1.0 + nonnegative_loss)

    def _sync_linear_loss_history(self):
        if not self.linear_reward:
            return
        assert hasattr(self, "linear_loss_history"), "linear loss history must be initialized"
        surviving_count = self.get_current_length()
        if len(self.linear_loss_history) > surviving_count:
            del self.linear_loss_history[surviving_count:]
        if len(self.linear_loss_history) < surviving_count:
            self.linear_loss_history.extend([float(self.loss)] * (surviving_count - len(self.linear_loss_history)))
        assert len(self.linear_loss_history) == surviving_count

    def _linear_terminal_quality(self):
        assert self.linear_reward, "linear terminal quality requires linear_reward"
        assert hasattr(self, "linear_loss_history"), "linear loss history must be initialized"
        if self.linear_loss_history:
            mean_linear_loss = float(np.mean(self.linear_loss_history))
        else:
            mean_linear_loss = float(self.loss)
        mean_linear_loss = self._cap_scalar_with_warning(mean_linear_loss, 0.0, float("inf"), "linear_terminal_quality", "mean_linear_loss")
        return mean_linear_loss, 1.0 / (1.0 + mean_linear_loss)

    def _target_quality_closure_multiplier(self):
        target_quality = self._target_quality()
        target_quality_weight = self._cap_scalar_with_warning(self.target_quality_reward_weight, 0.0, 1.0, "terminal_reward_quality", "target_quality_reward_weight")
        quality_power = self._cap_scalar_with_warning(self.target_quality_closure_power, 0.0, float("inf"), "terminal_reward_quality", "target_quality_closure_power")
        min_multiplier = self._cap_scalar_with_warning(self.target_quality_min_closure_multiplier, 0.0, 1.0, "terminal_reward_quality", "target_quality_min_closure_multiplier")
        capped_target_quality = self._cap_scalar_with_warning(target_quality, 0.0, 1.0, "terminal_reward_quality", "target_quality_closure_multiplier_input")
        quality_component = min_multiplier + ((1.0 - min_multiplier) * (capped_target_quality ** quality_power))
        return (1.0 - target_quality_weight) + target_quality_weight * quality_component

    def _target_terminal_quality_factor(self):
        quality_power = self._cap_scalar_with_warning(self.target_terminal_reward_quality_power, 0.0, float("inf"), "terminal_reward_quality", "target_terminal_reward_quality_power")
        target_quality = self._cap_scalar_with_warning(self._target_quality(), 0.0, 1.0, "terminal_reward_quality", "target_terminal_quality_factor_input")
        return target_quality ** quality_power

    def _target_terminal_reward_components(self, *, target_length_factor=1.0, terminal_reward_enabled=True):
        target_length_factor = float(target_length_factor)
        closure_multiplier = 1.0
        target_terminal_quality_factor = self._target_terminal_quality_factor()
        target_intensity_bucket_score = self.target_sampler.target_intensity_bucket_score(
            self.target_intensity_bucket,
            self.cur_values,
            self.target_intensity_bucket_score_margin,
        )
        target_intensity_bucket_success = self.target_sampler.intensity_bucket_success(self.target_intensity_bucket, self.cur_values)
        scaled_closure_reward = 0.0
        low_intensity_terminal_success_bonus = 0.0
        high_intensity_terminal_success_bonus = 0.0
        mean_linear_loss = 0.0
        linear_terminal_quality = 0.0

        if terminal_reward_enabled:
            if self.linear_reward:
                mean_linear_loss, linear_terminal_quality = self._linear_terminal_quality()
                closure_multiplier = 1.0
                target_terminal_quality_factor = linear_terminal_quality
                scaled_closure_reward = (
                    self.closure_terminal_bonus
                    * linear_terminal_quality
                    * target_length_factor
                )
            else:
                closure_multiplier = self._target_quality_closure_multiplier()
                scaled_closure_reward = (
                    self.closure_terminal_bonus
                    * closure_multiplier
                    * target_terminal_quality_factor
                    * target_length_factor
                )
            if self.target_intensity_bucket == "low" and target_intensity_bucket_success:
                low_intensity_terminal_success_bonus = (
                    self._cap_scalar_with_warning(
                        self.target_low_intensity_terminal_success_bonus,
                        0.0,
                        float("inf"),
                        "terminal_reward",
                        "target_low_intensity_terminal_success_bonus",
                    )
                    * target_length_factor
                )
            if self.target_intensity_bucket == "high" and target_intensity_bucket_success:
                high_intensity_terminal_success_bonus = (
                    self._cap_scalar_with_warning(
                        self.target_high_intensity_terminal_success_bonus,
                        0.0,
                        float("inf"),
                        "terminal_reward",
                        "target_high_intensity_terminal_success_bonus",
                    )
                    * target_length_factor
                )

        target_terminal_reward = (
            scaled_closure_reward
            + low_intensity_terminal_success_bonus
            + high_intensity_terminal_success_bonus
        )
        return {
            "closure_multiplier": float(closure_multiplier),
            "target_terminal_quality_factor": float(target_terminal_quality_factor),
            "mean_linear_loss": float(mean_linear_loss),
            "linear_terminal_quality": float(linear_terminal_quality),
            "target_intensity_bucket_score": float(target_intensity_bucket_score),
            "scaled_closure_reward": float(scaled_closure_reward),
            "target_low_intensity_terminal_success_bonus": float(low_intensity_terminal_success_bonus),
            "target_high_intensity_terminal_success_bonus": float(high_intensity_terminal_success_bonus),
            "target_terminal_reward": float(target_terminal_reward),
        }

    def _target_metric_info(self):
        target_intensity_bucket_score = self.target_sampler.target_intensity_bucket_score(
            self.target_intensity_bucket,
            self.cur_values,
            self.target_intensity_bucket_score_margin,
        )
        target_intensity_bucket_success = self.target_sampler.intensity_bucket_success(
            self.target_intensity_bucket, self.cur_values
        )
        info = {
            "target_loss": float(self.loss),
            "target_quality": float(self._target_quality()),
            "target_intensity_bucket_code": float(intensity_bucket_code(self.target_intensity_bucket)),
            "target_intensity_position": float(target_intensity_position(self.target_ranges, self.targets)),
            "target_intensity_actual": float(self.cur_values["intensity_ratio"]),
            "target_intensity_bucket_score": float(target_intensity_bucket_score),
            "target_intensity_bucket_success": float(target_intensity_bucket_success),
            "target_low_intensity_episode": float(self.target_intensity_bucket == "low"),
            "target_high_intensity_episode": float(self.target_intensity_bucket == "high"),
            "target_max_intensity_episode": float(self.target_intensity_bucket == "max"),
        }

        add_intensity_bucket_sums(
            info, self.target_intensity_bucket, self.target_ranges, self.errors, info["target_intensity_actual"]
        )
        return info

    def _get_info(self):
        info = super()._get_info()
        info.update(self._target_metric_info())
        return info

    def _track_observation_space(self):
        coord_high = int(max(*self.size, *self.crop_size) - 1)
        return Dict({
            "action_mask": Dict({
                "mode": Box(low=0, high=1, shape=(len(self.MODE_IDS),), dtype=bool),
                "track_type": Box(low=0, high=1, shape=(self.num_actions,), dtype=bool),
            }),
            "observations": Dict({
                "current_inputs": Box(low=0.0, high=1.0, shape=(TARGET_FEATURE_DIM,), dtype=np.float32),
                #"goal_idx": Box(0, 3, shape=(1,), dtype=np.int32),
                "last_piece_inputs": Box(low=-np.inf, high=np.inf, shape=(LAST_TRACK_PIECE_FEATURE_DIM,), dtype=np.float32),
                "local_coords": Box(low=0, high=coord_high, shape=(self.max_sparse_coords, 3), dtype=np.int32),
                "local_count": Box(low=0, high=self.max_sparse_coords, shape=(1,), dtype=np.int32),
                "occupied_coords": Box(low=0, high=coord_high, shape=(self.max_sparse_coords, 3), dtype=np.int32),
                "occupied_count": Box(low=0, high=self.max_sparse_coords, shape=(1,), dtype=np.int32),
                "sequence": Box(0, self.num_actions, shape=(self.window_size,), dtype=np.int32),
                "target_inputs": Box(low=0.0, high=1.0, shape=(TARGET_FEATURE_DIM,), dtype=np.float32),
                "track_progress": Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            }),
            "flags": Dict({"random_invalid_pieces": Box(low=0, high=1, shape=(1,), dtype=bool)}),
        })

    def _target_inputs_for_observation(self):
        feature_ranges = TARGET_FEATURE_RANGES if self.target_feature_ranges is None else self.target_feature_ranges
        # NumPy range scalars have distinct promotion and warning behavior,
        # even when they compare equal to ordinary Python numeric bounds.
        cacheable_ranges = all(
            type(bound) in (int, float)
            for name in TARGET_FEATURE_NAMES
            for bound in feature_ranges[name]
        )
        if (
            cacheable_ranges
            and self._cached_target_inputs is not None
            and self.initial_targets == self._cached_target_inputs_targets
            and feature_ranges == self._cached_target_inputs_ranges
        ):
            return self._cached_target_inputs.copy()

        target_inputs = normalize_target_config_vector(
            self.initial_targets,
            context="target_inputs",
            feature_ranges=self.target_feature_ranges,
        ).astype(np.float32, copy=False)
        self._cached_target_inputs = None
        if not cacheable_ranges:
            return target_inputs
        # Clipped targets must still emit the same warnings on each observation.
        float32_max = np.finfo(np.float32).max
        for name in TARGET_FEATURE_NAMES:
            value = float(self.initial_targets.get(name, 0.0))
            if name in TARGET_FIXED_2DP_FEATURE_NAMES:
                value /= 100.0
            if not np.isfinite(value) or abs(value) > float32_max:
                return target_inputs
            value = np.float32(value)
            min_val, max_val = feature_ranges[name]
            if not (np.isfinite(value) and np.isfinite(min_val) and np.isfinite(max_val)):
                return target_inputs
            if max_val > min_val and (value < min_val or value > max_val):
                return target_inputs

        self._cached_target_inputs = target_inputs.copy()
        self._cached_target_inputs_targets = dict(self.initial_targets)
        self._cached_target_inputs_ranges = copy.deepcopy(feature_ranges)
        return target_inputs

    def _last_piece_inputs_for_observation(self):
        piece_index = BLOCK_PIECE_TO_INDEX[self.block_pieces[-1]]
        feature_dim = GridCoasterEnv.action_feat_dim
        last_piece_inputs = np.zeros((LAST_TRACK_PIECE_FEATURE_DIM,), dtype=np.float32)
        last_piece_inputs[:feature_dim] = GridCoasterEnv.action_feat_matrix[piece_index]
        direction = int(self.col_datas[-1].v.direction) & 7
        last_piece_inputs[feature_dim + direction] = 1.0
        return last_piece_inputs

    def _track_observation(self):
        if self.size is None:
            return {}

        final_col_data = self.col_datas[-1]

        coords = [
            (pt_dict['pt'].y, pt_dict['pt'].x, pt_dict['pt'].z)
            for pt_dict in self.col_datas[-1].points.values()
        ]
        occupied_coords, occupied_count = self._padded_sparse_coords(self._sparse_occupied_coords_for_observation(), "occupied_coords", unique=False)
        local_coords, local_count = self._padded_sparse_coords(coords_to_centered_crop_coords(coords, self.crop_size), "local_coords")

        sequence = [
            BLOCK_PIECE_TO_INDEX[piece]
            for piece in self.block_pieces[-self.window_size:]
        ]
        assert 0 not in sequence, "Found 0 in unpadded sequence."
        if len(sequence) < self.window_size:
            sequence = [0] * (self.window_size - len(sequence)) + sequence

        last_piece_inputs = self._last_piece_inputs_for_observation()
        target_inputs = self._target_inputs_for_observation()
        current_inputs = compute_normalized_target_feature_vector(
            final_col_data,
            size=self.size,
            max_track_coords=self.max_track_coords,
            start_point=self.start_point if hasattr(self, "start_point") else None,
            context="current_inputs",
            feature_ranges=self.target_feature_ranges,
        ).astype(np.float32, copy=False)
        cur_num_pts, _remaining_dist = self.estimate_final_length()
        num_starting_pts = 20
        progress_denom = max(1.0, float(self.max_track_coords - num_starting_pts))
        raw_track_progress = (float(cur_num_pts) - float(num_starting_pts)) / progress_denom
        track_progress = self._cap_scalar_with_warning(raw_track_progress, 0.0, 1.0, "state", "track_progress")

        action_masks = self._mode_action_masks()
        mode_mask, build_mask = action_masks[:2]

        obs = OrderedDict([
            ("action_mask", {"mode": mode_mask, "track_type": build_mask}),
            ("flags", {"random_invalid_pieces": np.array([self.random_invalid_pieces], dtype=bool)}),
            ("observations", {
                "current_inputs": current_inputs,
                #"goal_idx": np.array([self.current_goal], dtype=np.int32),
                "last_piece_inputs": last_piece_inputs,
                "local_coords": local_coords,
                "local_count": local_count,
                "occupied_coords": occupied_coords,
                "occupied_count": occupied_count,
                "sequence": np.asarray(sequence, dtype=np.int32),
                "target_inputs": target_inputs,
                "track_progress": np.array([track_progress], dtype=np.float32),
            }),
        ])
        if self.warn_observation_space_violations:
            self._warn_observation_space_violations(obs)
        return obs

    def get_action_space(self):
        return Dict({"mode": Discrete(len(self.MODE_IDS)), "track_type": Discrete(self.num_actions)})

    def _mode_action_masks(self):
        build_mask = np.array(self.valid_actions, dtype=bool, copy=True)
        build_mask[self.backtrack_action_index] = False
        has_build_action = bool(np.any(build_mask))
        can_backtrack = self._can_backtrack()
        cur_num_pts, _remaining_dist = self.estimate_final_length()
        can_stop = cur_num_pts >= self.min_track_coords
        mode_mask = np.array([has_build_action, can_backtrack and not has_build_action, can_stop], dtype=bool)
        if not np.any(mode_mask):
            if can_backtrack:
                mode_mask[self.MODE_IDS["backtrack"]] = True
            elif can_stop:
                mode_mask[self.MODE_IDS["stop"]] = True
            else:
                mode_mask[self.MODE_IDS["build"]] = True
        return mode_mask, build_mask

    def is_done(self):
        cur_num_pts, remaining_dist = self.estimate_final_length()
        self._last_terminal_reason = None

        if self.num_consecutive_backtracks > 100:
            self._last_terminal_reason = "excessive_consecutive_backtracking"
            return True
        if self.num_backtracks > self.max_backtracks:
            self._last_terminal_reason = "excessive_backtracking"
            return True
        if cur_num_pts + remaining_dist >= self.max_track_coords:
            self._last_terminal_reason = "max_track_coords"
            return True

        build_mask = np.array(self.valid_actions, dtype=bool, copy=True)
        build_mask[self.backtrack_action_index] = False
        has_build_action = bool(np.any(build_mask))
        can_backtrack = self._can_backtrack()
        can_stop = cur_num_pts >= self.min_track_coords
        if not (has_build_action or can_backtrack or can_stop):
            self._last_terminal_reason = "no_valid_actions"
            return True

        return False

    def step(self, action, seg_num=None, seg_flags=0):
        mode = int(np.asarray(action["mode"]).item())
        track_type_action = int(np.asarray(action["track_type"]).item())
        action_masks = self._mode_action_masks()
        mode_mask, build_mask = action_masks[:2]
        assert mode_mask[mode], f"Invalid {self.ENV_LABEL} mode action: {mode}"

        if mode == self.MODE_IDS["backtrack"]:
            track_type = self.backtrack_action_index
            self.valid_actions[track_type] = True
        elif mode == self.MODE_IDS["stop"]:
            self.stop_requested = True
            info = self._get_info()
            terminal_components = self._target_terminal_reward_components()
            scaled_closure_reward = terminal_components["scaled_closure_reward"]
            low_intensity_terminal_success_bonus = terminal_components["target_low_intensity_terminal_success_bonus"]
            high_intensity_terminal_success_bonus = terminal_components["target_high_intensity_terminal_success_bonus"]
            target_terminal_reward = terminal_components["target_terminal_reward"]
            if self.target_intensity_bucket == "max":
                scaled_closure_reward = 0.0
                low_intensity_terminal_success_bonus = 0.0
                high_intensity_terminal_success_bonus = 0.0
                target_terminal_reward = 0.0
            info["stopped_by_policy"] = 1.0
            info["action_mode"] = float(mode)
            info["target_quality_closure_multiplier"] = terminal_components["closure_multiplier"]
            info["target_terminal_quality_factor"] = terminal_components["target_terminal_quality_factor"]
            info["mean_linear_loss"] = terminal_components["mean_linear_loss"]
            info["linear_terminal_quality"] = terminal_components["linear_terminal_quality"]
            info["scaled_closure_reward"] = scaled_closure_reward
            info["target_low_intensity_terminal_success_bonus"] = low_intensity_terminal_success_bonus
            info["target_high_intensity_terminal_success_bonus"] = high_intensity_terminal_success_bonus
            info["target_terminal_reward"] = target_terminal_reward
            return self._get_obs(), target_terminal_reward, True, False, info
        else:
            assert build_mask[track_type_action], f"Invalid build track_type action: {track_type_action}"
            track_type = track_type_action

        obs, reward, terminated, truncated, info = super().step({"track_type": track_type}, seg_num, seg_flags)
        self._sync_linear_loss_history()
        info["stopped_by_policy"] = 0.0
        info["action_mode"] = float(mode)
        return obs, reward, terminated, truncated, info
