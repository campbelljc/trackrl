# trackrl

from typing import Any

import torch
import numpy as np
import gymnasium as gym
from ray.rllib.core.distribution.distribution import Distribution
from ray.rllib.core.distribution.torch.torch_distribution import TorchCategorical

BUILD_MODE_INDEX = 0

def conditional_mode_piece_logp(mode_distribution, piece_distribution, mode, track_piece):
    mode_logp = mode_distribution.logp(mode)
    piece_logp = piece_distribution.logp(track_piece)
    return mode_logp + torch.where(mode == BUILD_MODE_INDEX, piece_logp, torch.zeros_like(mode_logp))

def conditional_mode_piece_entropy(mode_distribution, piece_distribution):
    mode_probs = torch.softmax(mode_distribution.logits, dim=-1)
    return mode_distribution.entropy() + mode_probs[..., BUILD_MODE_INDEX] * piece_distribution.entropy()

def conditional_mode_piece_kl(mode_distribution, piece_distribution, other_mode_distribution, other_piece_distribution):
    mode_probs = torch.softmax(mode_distribution.logits, dim=-1)
    return (
        mode_distribution.kl(other_mode_distribution)
        + mode_probs[..., BUILD_MODE_INDEX]
        * piece_distribution.kl(other_piece_distribution)
    )

class TorchTrackModeDistribution(Distribution):
    """Ray 2.56 distribution for conditional mode and track-piece actions."""

    def __init__(self, *, logits: torch.Tensor, num_modes: int, num_track_actions: int, use_station_action_mode: bool, deterministic: bool = False):
        super().__init__()
        self.logits = logits
        self.num_modes = int(num_modes)
        self.num_track_actions = int(num_track_actions)
        self.use_station_action_mode = bool(use_station_action_mode)
        self.deterministic = bool(deterministic)

        if self.use_station_action_mode:
            expected_size = self.num_modes + (2 * self.num_track_actions)
            split_sizes = [self.num_modes, self.num_track_actions, self.num_track_actions]
        else:
            expected_size = self.num_modes + self.num_track_actions
            split_sizes = [self.num_modes, self.num_track_actions]
        assert logits.shape[-1] == expected_size, f"TorchTrackModeDistribution received the wrong logits size: expected={expected_size}, actual={logits.shape[-1]}"

        split_logits = torch.split(logits, split_sizes, dim=-1)
        self.mode_distribution = TorchCategorical.from_logits(split_logits[0])
        self.build_distribution = TorchCategorical.from_logits(split_logits[1])
        self.station_distribution = TorchCategorical.from_logits(split_logits[2]) if self.use_station_action_mode else None

    @staticmethod
    def _action_tensor(value: Any, device: torch.device) -> torch.Tensor:
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
        assert isinstance(value, torch.Tensor), f"Expected a tensor action, got {type(value).__name__}"
        value = value.to(device=device)
        if value.ndim > 1 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        return value.long()

    def _split_actions(self, actions):
        return (
            self._action_tensor(actions["mode"], self.logits.device),
            self._action_tensor(actions["track_type"], self.logits.device),
        )

    def _sample_categorical(self, distribution):
        if self.deterministic:
            assert distribution.logits is not None
            return torch.argmax(distribution.logits, dim=-1)
        return distribution.sample()

    def sample(self, *, sample_shape=None, **kwargs):
        assert sample_shape is None or tuple(sample_shape) == ()
        mode = self._sample_categorical(self.mode_distribution)
        build_track = self._sample_categorical(self.build_distribution)
        if self.station_distribution is not None:
            station_track = self._sample_categorical(self.station_distribution)
            track_piece = torch.where(mode == 2, station_track, build_track)
            track_piece = torch.where(mode == 1, torch.zeros_like(track_piece), track_piece)
        else:
            track_piece = torch.where(mode == 0, build_track, torch.zeros_like(build_track))
        return {"mode": mode, "track_type": track_piece}

    def rsample(self, *, sample_shape=None, **kwargs):
        return self.sample(sample_shape=sample_shape, **kwargs)

    def logp(self, value, **kwargs):
        mode, track_piece = self._split_actions(value)
        if self.station_distribution is None:
            return conditional_mode_piece_logp(self.mode_distribution, self.build_distribution, mode, track_piece)
        logp = self.mode_distribution.logp(mode)
        build_logp = self.build_distribution.logp(track_piece)
        logp = logp + torch.where(mode == 0, build_logp, torch.zeros_like(logp))
        if self.station_distribution is not None:
            station_logp = self.station_distribution.logp(track_piece)
            logp = logp + torch.where(mode == 2, station_logp, torch.zeros_like(logp))
        return logp

    def entropy(self, **kwargs):
        if self.station_distribution is None:
            return conditional_mode_piece_entropy(self.mode_distribution, self.build_distribution)
        mode_probs = torch.softmax(self.mode_distribution.logits, dim=-1)
        entropy = self.mode_distribution.entropy() + mode_probs[..., 0] * self.build_distribution.entropy()
        if self.station_distribution is not None:
            entropy = entropy + mode_probs[..., 2] * self.station_distribution.entropy()
        return entropy

    def kl(self, other, **kwargs):
        assert isinstance(other, TorchTrackModeDistribution)
        if self.station_distribution is None:
            assert other.station_distribution is None
            return conditional_mode_piece_kl(
                self.mode_distribution,
                self.build_distribution,
                other.mode_distribution,
                other.build_distribution,
            )
        mode_probs = torch.softmax(self.mode_distribution.logits, dim=-1)
        kl_value = (
            self.mode_distribution.kl(other.mode_distribution)
            + mode_probs[..., 0]
            * self.build_distribution.kl(other.build_distribution)
        )
        if self.station_distribution is not None:
            assert other.station_distribution is not None
            kl_value = kl_value + mode_probs[..., 2] * self.station_distribution.kl(other.station_distribution)
        return kl_value

    @staticmethod
    def required_input_dim(space: gym.Space, *, num_modes: int, num_track_actions: int, use_station_action_mode: bool, **kwargs) -> int:
        assert isinstance(space, gym.spaces.Dict)
        assert "mode" in space.spaces and "track_type" in space.spaces
        expected_track_actions = int(space.spaces["track_type"].n)
        assert expected_track_actions == int(num_track_actions)
        multiplier = 2 if use_station_action_mode else 1
        return int(num_modes) + (multiplier * int(num_track_actions))

    @classmethod
    def from_logits(cls, logits, *, num_modes: int, num_track_actions: int, use_station_action_mode: bool, **kwargs):
        return cls(
            logits=logits,
            num_modes=num_modes,
            num_track_actions=num_track_actions,
            use_station_action_mode=use_station_action_mode,
        )

    def to_deterministic(self):
        distribution = self.__class__.from_logits(self.logits)
        distribution.deterministic = True
        return distribution
