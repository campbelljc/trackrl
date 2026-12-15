# trackrl

import random

import numpy as np
from tqdm import tqdm

from openrct2 import *
from gen_envs.heuristic_closure import HeuristicClosure
from gen_envs.prob import CNNTransformerCoasterEnv, MarkovCoasterEnv, RandomCoasterEnv
from track.track_io import save_track
from model_checkpoints import load_model_weights, mltrackgen_weights_name
from mltrackgen_config import mltrackgen_feature_suffix, resolve_mltrackgen_config

class TrackGen(HeuristicClosure):
    generated_tracks_are_complete = False
    uses_transformer_sequence = False

    def __init__(self, tracks, constraint_dict, elmt_mapping, config, model_module=None):
        assert len(tracks) > 0
        assert all(track is not None for track in tracks)
        super().__init__(constraint_dict, config)
        self.config = config
        self.size = config["size"]

        self.max_track_height = self.size[2]
        self.max_track_segments = config["max_track_coords"]
        self.limit_flats = config["limit_flats"]
        self.validate_speed_preview_transitions = bool(config.get("validate_speed_preview_transitions", False))
        self.model_module = model_module
        self.model = None
        self.sampling_config = {
            "temperature": 1.0,
            "top_k": 0,
        }
        if config.get("sampling_config"):
            self.sampling_config.update(config["sampling_config"])
        
        self.elmt_mapping = elmt_mapping
        self.elmt_mapping_inv = {v: k for k, v in elmt_mapping.items()}
        #pprint(self.elmt_mapping_inv)
        #input()

    def _apply_sampling_controls(self, weights, env):
        weights = np.asarray(weights, dtype=np.float64).copy()
        temperature = float(self.sampling_config.get("temperature", 1.0) or 1.0)
        top_k = int(self.sampling_config.get("top_k", 0) or 0)

        if top_k > 0:
            positive = np.flatnonzero(weights > 0)
            if len(positive) > top_k:
                top_indices = positive[np.argsort(weights[positive])[-top_k:]]
                keep_mask = np.zeros_like(weights, dtype=bool)
                keep_mask[top_indices] = True
                weights = np.where(keep_mask, weights, 0.0)

        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if temperature != 1.0:
            positive = weights > 0
            weights[positive] = np.power(weights[positive], 1.0 / temperature)

        return weights

    def build_model(self, num_elmts, window_size, class_weights, learned_end=False, physics_output=False):
        pass
        
    def get_weights_prefix(self, window_size):
        return f'{type(self).__name__}_weights_{window_size}'

    def load_model(self, window_size):
        pass
    
    def gen_track(self, num, show_progress=True, progress_position=None, progress_desc=None, seed=None):
        #print("Generating track", num)
        
        status = self.gen_track_ex(
            show_progress=show_progress,
            progress_position=progress_position,
            progress_desc=progress_desc,
            seed=seed,
        )
        if status is False:
            return None, None
        
        return self.track_from_prefix(self.env, num, type(self).__name__)

    def gen_track_ex(self, show_progress=True, progress_position=None, progress_desc=None, seed=None):
        self.last_failure_reason = None
        env = self.env
        if self.model_module is not None:
            env.model = self.model
        env.reset(seed=seed)
        
        #speeds = []
        #for cd in env.col_datas:
        #    speeds.append(cd.speed_mph)
        
        env.update_probs()
        
        pbar = None
        if show_progress:
            pbar = tqdm(
                total=self.max_track_segments,
                desc=progress_desc or f"{type(self).__name__} pieces",
                position=progress_position,
                leave=False,
                dynamic_ncols=True,
                disable=None,
            )
        prev = 0
        while not env.is_done():
            # Choose piece according to probabilities.
            next_segment_probs = env.probs # self.get_segment_probs(state, speeds[-self.window_size:], None, None)
            stop_prob = env.end_prob if getattr(env, "learned_end", False) else 0.0
            assert env.probs.sum() > 0 or stop_prob > 0
            next_segment_probs = np.where(env.valid_actions == 0, 0, next_segment_probs)
            next_segment_probs = self._apply_sampling_controls(next_segment_probs, env)
            assert env.valid_actions.sum() > 0 or stop_prob > 0
            stop_prob = float(stop_prob)
            sum_probs = next_segment_probs.sum()
            if sum_probs <= 0:
                env._fix_action_mask()
                next_segment_probs = np.where(env.valid_actions == 0, 0, env.probs)
                stop_prob = env.end_prob if getattr(env, "learned_end", False) else 0.0
                next_segment_probs = self._apply_sampling_controls(next_segment_probs, env)
                stop_prob = float(stop_prob)
                sum_probs = next_segment_probs.sum()
                if sum_probs <= 0:
                    if stop_prob > 0:
                        break
                    if pbar is not None:
                        pbar.close()
                    self.last_failure_reason = "no valid actions after applying model probabilities and action mask"
                    #print(f"*** Restarting generation: {self.last_failure_reason}")
                    return False
            if stop_prob > 0 and np.random.random() < stop_prob:
                break
            probs = next_segment_probs / sum_probs
            
            #activated_ind = np.random.choice(len(self.elmt_mapping_inv)+1, 1, p=probs)[0] # np.argmax(next_state)
            activated_ind = np.random.choice(env.num_actions, 1, p=probs)[0] # np.argmax(next_state)
                        
            #seg = self.elmt_mapping_inv[activated_ind]
            #print(env.col_datas[-1].s, "Choosing", seg, SEGMENTS[seg[0]])
            diff = env.total_dist - prev
            prev = env.total_dist
            if pbar is not None:
                pbar.update(diff)
            status = env.step(activated_ind)
            if not status:
                terminal_reason = env._last_terminal_reason
                if terminal_reason == "no_valid_actions":
                    self.last_failure_reason = "no valid actions"
                    #print(f"*** Restarting generation: {self.last_failure_reason}")
                    if pbar is not None:
                        pbar.close()
                    return False
                if terminal_reason == "excessive_consecutive_backtracking":
                    self.last_failure_reason = "excessive consecutive backtracking"
                    #print(f"*** Restarting generation: {self.last_failure_reason}")
                    if pbar is not None:
                        pbar.close()
                    return False
                if terminal_reason == "excessive_backtracking":
                    self.last_failure_reason = "excessive backtracking"
                    #print(f"*** Restarting generation: {self.last_failure_reason}")
                    if pbar is not None:
                        pbar.close()
                    return False
                action_desc = str(activated_ind)
                if getattr(env, "piece_based", False):
                    action_desc = str(INDEX_TO_BLOCK_PIECE[activated_ind])
                elif activated_ind in self.elmt_mapping_inv:
                    seg_num, seg_flags = self.elmt_mapping_inv[activated_ind]
                    action_desc = f"{SEGMENTS[seg_num]} flags={seg_flags}"
                err_msg = getattr(env.col_datas[-1], "err_msg", "")
                details = f": {err_msg.strip()}" if err_msg else ""
                self.last_failure_reason = f"env.step rejected action {action_desc}{details}"
                #print(f"*** Restarting generation: {self.last_failure_reason}")
                if pbar is not None:
                    pbar.close()
                return False
            #state = env.track_elements[-self.window_size:]
            #speeds = [cd.speed_mph for cd in env.col_datas[-self.window_size:]]
            #if len(state) < self.window_size:
            #    state = [0] * (self.window_size - len(state)) + state 
            #    speeds = [0] * (self.window_size - len(speeds)) + speeds
        if pbar is not None:
            pbar.close()
        terminal_reason = env._last_terminal_reason
        if terminal_reason == "no_valid_actions":
            self.last_failure_reason = "no valid actions"
            #print(f"*** Restarting generation: {self.last_failure_reason}")
            return False
        if terminal_reason == "excessive_consecutive_backtracking":
            self.last_failure_reason = "excessive consecutive backtracking"
            #print(f"*** Restarting generation: {self.last_failure_reason}")
            return False
        if terminal_reason == "excessive_backtracking":
            self.last_failure_reason = "excessive backtracking"
            #print(f"*** Restarting generation: {self.last_failure_reason}")
            return False
        #print("Env is done")
        return True

    @staticmethod
    def final_track_ratings(final_col_data):
        return {
            "excitement": float(final_col_data._vars["excitement"]),
            "intensity": float(final_col_data._vars["intensity"]),
            "nausea": float(final_col_data._vars["nausea"]),
        }

    def finalize_generated_track(self, track_num, track, final_col_data, elapsed_s, goal, save_dir, failure_reason=None):
        if track is None:
            failure_reason = failure_reason or "generation failed before finalization"
            return False, failure_reason, None, {}

        if self.generated_tracks_are_complete and hasattr(track, "reached_station") and track.reached_station:
            astar_stats = {}
            print(f"Track {track_num} already returned to station by policy; skipping heuristic completion.")
        else:
            completion, col_datas = self.complete_track(track.elements)
            assert hasattr(self, "last_completion_astar_stats")
            astar_stats = dict(self.last_completion_astar_stats or {})
            if len(completion) == 0:
                assert hasattr(self, "last_completion_failure_reason")
                reason = self.last_completion_failure_reason
                reason = reason or "track completion failed"
                return False, reason, None, astar_stats
            track.elements += completion
            final_col_data = col_datas[-1]

        if self.config["scenery"]:
            coords = []
            track.scenery = self.gen_scenery(track.elements, coords)

        track.name = 'X'
        if goal is not None:
            track.goal = goal
        elif hasattr(self, "goal"):
            track.goal = self.goal
        else:
            track.goal = None
        result = track.add_entrance_exit(list(final_col_data.points.values()), require_opposite_pair=False)
        if not result:
            reason = "could not add entrance/exit"
            print(f"Track {track_num} could not add entrance/exit; skipping. Reason: {reason}")
            return False, reason, None, astar_stats

        track.gen_time = float(elapsed_s)
        save_track(track, f'untested_{track_num}', track_dir=save_dir)
        return True, None, self.final_track_ratings(final_col_data), astar_stats

    @staticmethod
    def gen_scenery(elements, coords):
        scenery = set()
        radius = 4
        for x, y, z in coords:
            if z > 5:
                continue
            for i in range(x-radius, x+radius+1):
                for j in range(y-radius, y+radius+1):
                    if (i, j) in coords:
                        continue
                    diff = abs(x-i) + abs(y-j)
                    chance = 1 / (diff + 1)
                    if random.random() < chance:
                        scenery.add((i, j, 0, 0, "169381249", "TCF"))
        return random.sample(tuple(scenery), len(scenery)//4)

class RandomTrackGen(TrackGen):
    def __init__(self, tracks, constraint_dict, elmt_mapping, config):
        super().__init__(tracks, constraint_dict, elmt_mapping, config)
        env_config = dict(config, elmt_mapping=elmt_mapping)
        self.env = RandomCoasterEnv(env_config, self.window_size, constraint_dict)

    def setup_gen(self, initial):
        pass

    @staticmethod
    def run_random_episode(env, seed, sample_targets, select_action, progress_desc):
        random.seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        targets = sample_targets()
        if targets is None:
            observation, _info = env.reset(seed=seed)
        else:
            observation, _info = env.reset(seed=seed, targets=targets)
        with tqdm(desc=progress_desc, leave=False, mininterval=2.0, dynamic_ncols=True) as progress:
            while True:
                action = select_action(env, observation, rng)
                observation, reward, terminated, truncated, info = env.step(action)
                progress.update(1)
                if terminated or truncated:
                    return float(reward), bool(terminated), bool(truncated), info

class HierarchicalMarkovTrackGen(TrackGen):
    def __init__(self, tracks, constraint_dict, elmt_mapping, config):
        super().__init__(tracks, constraint_dict, elmt_mapping, config)
        self.env = MarkovCoasterEnv({"size": self.size, "bounded": config.get("bounded", True), "elmt_mapping": elmt_mapping, "limit_flats": self.limit_flats, "limit_intensity": config["limit_intensity"], "max_track_coords": self.max_track_segments, "piece_based": config["piece_based"], "learned_end": config.get("learned_end", False), "chain_lift_flat_continuation": self.chain_lift_flat_continuation, "validate_speed_preview_transitions": self.validate_speed_preview_transitions, "use_openrct_vehicle_physics": self.use_openrct_vehicle_physics}, tracks, window_size=self.window_size, constraint_dict=constraint_dict, chains=config.get("markov_chains"))

class MLTrackGen(TrackGen):
    uses_transformer_sequence = True

    generation_feature_suffix = staticmethod(mltrackgen_feature_suffix)

    def __init__(self, tracks, constraint_dict, elmt_mapping, config):
        import model_mltrackgen

        config = resolve_mltrackgen_config(config)
        self.architecture = config["architecture"]
        self.grid_bound = tuple(config["crop_window"])
        self.sequence_window_size = int(config["window_size"])
        self.piece_based = config["piece_based"]
        self.occupancy_channel_only = config["occupancy_channel_only"]
        self.sequence_final_token = config["sequence_final_token"]
        self.spatial_mean_pooling = config["spatial_mean_pooling"]
        self.condition_spatial_query = config["condition_spatial_query"]
        self.dropout = float(config.get("dropout", 0.1))

        base_config = dict(config)
        base_config["sequence_window_size"] = self.sequence_window_size
        base_config["window_size"] = 500
        super().__init__(
            tracks,
            constraint_dict,
            elmt_mapping,
            base_config,
            model_module=model_mltrackgen,
        )
        self.window_size = self.sequence_window_size
        self.env = CNNTransformerCoasterEnv(
            {
                "size": self.size,
                "bounded": config.get("bounded", True),
                "elmt_mapping": elmt_mapping,
                "limit_flats": self.limit_flats,
                "limit_intensity": config["limit_intensity"],
                "max_track_coords": self.max_track_segments,
                "piece_based": config["piece_based"],
                "learned_end": False,
                "chain_lift_flat_continuation": self.chain_lift_flat_continuation,
                "validate_speed_preview_transitions": self.validate_speed_preview_transitions,
                "use_openrct_vehicle_physics": self.use_openrct_vehicle_physics,
                "extra_grid_channel": None,
            },
            window_size=self.sequence_window_size,
            constraint_dict=constraint_dict,
            model=self.model,
            grid_bound=self.grid_bound,
        )

    def build_model(self, num_elmts, window_size, class_weights, learned_end=False, physics_output=False):
        assert self.model_module is not None
        self.model = self.model_module.build_model(
            num_elmts,
            window_size,
            class_weights,
            piece_based=self.piece_based,
            architecture=self.architecture,
            sequence_window_size=self.sequence_window_size,
            occupancy_channel_only=self.occupancy_channel_only,
            sequence_final_token=self.sequence_final_token,
            spatial_mean_pooling=self.spatial_mean_pooling,
            condition_spatial_query=self.condition_spatial_query,
            dropout=self.dropout,
        )

    def get_weights_prefix(self, window_size):
        return mltrackgen_weights_name(self)

    def load_model(self, window_size):
        load_model_weights(self.model, self.get_weights_prefix(window_size))
