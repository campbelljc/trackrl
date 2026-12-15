# trackrl

import copy

import numpy as np

from gen_envs.closure import RLClosureGen2


class RLClosureGen2Unassisted(RLClosureGen2):
    """Closure2 with ordinary BUILD actions and no closure planner or mode."""

    ENV_LABEL = "RLClosureGen2Unassisted"
    MODE_IDS = {
        "build": 0,
        "backtrack": 1,
    }
    TERMINAL_REASON_CODES = {
        **RLClosureGen2.TERMINAL_REASON_CODES,
        "max_episode_steps": 6,
    }
    TERMINAL_REASON_NAMES = {
        code: name or ""
        for name, code in TERMINAL_REASON_CODES.items()
    }

    def __init__(self, config):
        config = copy.copy(config)
        self.unassisted_max_episode_steps = int(
            config.get("unassisted_max_episode_steps", 2000)
        )
        if self.unassisted_max_episode_steps <= 0:
            raise ValueError("unassisted_max_episode_steps must be positive")
        self.unassisted_episode_steps = 0
        config["force_station_mode_in_closure_phase"] = False
        config["build_requires_astar_in_closure_phase"] = False
        super().__init__(config)

    def _make_astar_completion(self, config):
        return None

    def reset(self, *, seed=None, options=None, targets=None):
        self.unassisted_episode_steps = 0
        return super().reset(seed=seed, options=options, targets=targets)

    def get_observation_space(self):
        observation_space = super().get_observation_space()
        del observation_space["action_mask"].spaces["track_piece_towards_station"]
        return observation_space

    def _get_obs(self):
        observation = super()._get_obs()
        del observation["action_mask"]["track_piece_towards_station"]
        return observation

    def _get_info(self):
        info = super()._get_info()
        info["unassisted_episode_steps"] = self.unassisted_episode_steps
        info["unassisted_max_episode_steps"] = self.unassisted_max_episode_steps
        return info

    def _in_closure_phase(self):
        return False

    def _mode_action_masks(self):
        # Keep the ordinary minimum-length and physical legality checks. There
        # is no proximity, direction, schedule, or planner-based filtering.
        build_mask = self._base_build_action_mask()
        has_build_action = bool(np.any(build_mask))
        mode_mask = np.asarray(
            [
                has_build_action,
                bool(self._can_backtrack() and not has_build_action),
            ],
            dtype=bool,
        )
        if not np.any(mode_mask):
            # Terminal observations still need a defined categorical mode.
            mode_mask[self.MODE_IDS["build"]] = True
        self._last_station_mask_used_astar = False
        self._last_astar_mask_reason = "not_in_neighborhood"
        return mode_mask, build_mask, np.zeros_like(build_mask)

    def is_done(self):
        if super().is_done():
            return True
        _mode_mask, build_mask, _station_mask = self._mode_action_masks()
        if not np.any(build_mask) and not self._can_backtrack():
            self._last_terminal_reason = "no_valid_actions"
            return True
        if self.unassisted_episode_steps >= self.unassisted_max_episode_steps:
            self._last_terminal_reason = "max_episode_steps"
            return True
        return False

    def step(self, action, seg_num=None, seg_flags=0):
        mode = int(np.asarray(action["mode"]).item())
        if mode not in self.MODE_IDS.values():
            raise ValueError(f"Invalid unassisted closure action mode: {mode}")
        self.unassisted_episode_steps += 1
        # Reuse closure's reward and strict success attribution, bypassing its
        # station-phase/locked-path step routing entirely.
        observation, reward, terminated, truncated, info = self._action_mode_step(
            action, seg_num, seg_flags,
        )
        if self._last_terminal_reason == "max_episode_steps":
            terminated = False
            truncated = True
        return observation, reward, terminated, truncated, info
