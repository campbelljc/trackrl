# trackrl

"""Max-only RLTrackGen3 with rating objectives and reversible shaping."""

import copy
import math

import numpy as np

from gen_envs.target_rl import StepwiseTargetGridCoasterEnv3, TargetGridCoasterEnv


class MaxObjectiveRLTrackGen3(StepwiseTargetGridCoasterEnv3):
    def __init__(self, config):
        config = copy.copy(config)
        assert config["target_intensity_bucket_sampling"] == "max_only"
        config.update(
            max_objective_reward=True,
            linear_reward=False,
            target_low_intensity_terminal_success_bonus=0.0,
            target_high_intensity_terminal_success_bonus=0.0,
        )
        self.max_objective_reward = True
        self.max_objective_episode_shaping_reward = 0.0
        self._last_terminal_reason = None
        super().__init__(config)

    def reset(self, *, seed=None, options=None, targets=None):
        self.max_objective_episode_shaping_reward = 0.0
        self._last_terminal_reason = None
        return super().reset(seed=seed, options=options, targets=targets)

    def update_target_arrays(self):
        # Always expose the current ratings, bypassing the legacy excitement
        # growth guard. Auxiliary target errors remain available as diagnostics.
        TargetGridCoasterEnv.update_target_arrays(self)

    def get_reward(self):
        # The outer step supplies shaping once. Zero placement rewards prevent
        # the backtrack refund stack from reversing the same progress twice.
        return 0.0

    def _max_objective_quality(self):
        excitement = float(self.cur_values["excitement_ratio"])
        intensity = float(self.cur_values["intensity_ratio"])
        drop = float(self.cur_values["highest_drop_height"])
        excitement_quality = float(np.clip(excitement / 800.0, 0.0, 1.0))
        intensity_quality = math.exp(-max(0.0, 700.0 - intensity) / 200.0)
        intensity_success = float(intensity >= 700.0)
        potential = (
            2.0 * excitement_quality + 2.0 * intensity_quality
            + float(np.clip(drop / 12.0, 0.0, 1.0))
        )
        return excitement_quality, intensity_quality, intensity_success, potential

    def step(self, action, seg_num=None, seg_flags=0):
        before_potential = self._max_objective_quality()[3]
        obs, reward, terminated, truncated, info = super().step(action, seg_num, seg_flags)
        excitement_quality, intensity_quality, intensity_success, potential = self._max_objective_quality()
        done = terminated or truncated
        normal_completion = terminated and not truncated and (
            self.stop_requested or self._last_terminal_reason == "max_track_coords"
        )
        cur_num_pts, _remaining_dist = self.estimate_final_length()
        drop_eligible = self.cur_values["highest_drop_height"] >= 12.0
        eligible = bool(
            normal_completion and cur_num_pts >= self.min_track_coords
            and drop_eligible and not self.col_datas[-1].collided
        )
        terminal_reward = (
            5.0 * (excitement_quality + intensity_quality + intensity_success)
            if eligible else 0.0
        )

        after_potential = 0.0 if done else potential
        shaping = after_potential - before_potential
        self.max_objective_episode_shaping_reward += shaping

        reward += shaping + terminal_reward
        info.update(
            max_objective_excitement_quality=excitement_quality,
            max_objective_intensity_quality=intensity_quality,
            max_objective_intensity_success=intensity_success,
            max_objective_drop_eligible=float(drop_eligible),
            max_objective_terminal_eligible=float(eligible),
            max_objective_terminal_reward=terminal_reward,
            max_objective_potential_before=before_potential,
            max_objective_potential_after=after_potential,
            max_objective_shaping_reward=shaping,
            max_objective_episode_shaping_reward=self.max_objective_episode_shaping_reward,
            target_terminal_reward=terminal_reward,
        )
        return obs, reward, terminated, truncated, info
