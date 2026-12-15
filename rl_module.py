# trackrl

import tree
import torch
import gymnasium as gym
from ray.rllib.core import Columns
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.utils.torch_utils import convert_to_torch_tensor
from ray.rllib.utils.spaces.space_utils import batch as batch_observations

from rl_policy import TrackRLPolicy
from rl_action_distribution import TorchTrackModeDistribution

class TrackRLTorchRLModule(TorchRLModule, ValueFunctionAPI):
    """Native Ray 2.56 RLModule around TrackRL's PyTorch network."""

    NETWORK_CLASS = TrackRLPolicy
    NETWORK_NAME = "trackrl3_torch_rl_module"

    def setup(self):
        assert isinstance(self.action_space, gym.spaces.Dict)
        assert isinstance(self.model_config, dict)
        assert "custom_model_config" in self.model_config
        custom_model_config = self.model_config["custom_model_config"]
        assert isinstance(custom_model_config, dict)

        num_modes = int(custom_model_config["num_modes"])
        num_track_actions = int(custom_model_config["num_actions"])
        use_station_action_mode = bool(custom_model_config["use_station_action_mode"])
        output_size = num_modes + num_track_actions
        if use_station_action_mode:
            output_size += num_track_actions
        self.network = self.NETWORK_CLASS(
            self.observation_space,
            self.action_space,
            output_size,
            {"custom_model_config": custom_model_config},
            self.NETWORK_NAME,
        )
        self.action_dist_cls = TorchTrackModeDistribution.get_partial_dist_cls(
            space=self.action_space,
            num_modes=num_modes,
            num_track_actions=num_track_actions,
            use_station_action_mode=use_station_action_mode,
        )

    def _network_forward(self, batch):
        assert Columns.OBS in batch, f"TrackRL RLModule expected {Columns.OBS} in batch"
        logits, state = self.network({Columns.OBS: batch[Columns.OBS]}, [], None)
        assert not state, "TrackRL networks are expected to be stateless"
        return logits

    def _forward(self, batch, **kwargs):
        logits = self._network_forward(batch)
        values = self.network.value_function()
        assert isinstance(values, torch.Tensor)
        return {
            Columns.ACTION_DIST_INPUTS: logits,
            Columns.VF_PREDS: values,
            Columns.EMBEDDINGS: values,
        }

    def compute_values(self, batch, embeddings=None):
        if embeddings is not None:
            assert isinstance(embeddings, torch.Tensor)
            return embeddings

        if Columns.VF_PREDS in batch and Columns.LOSS_MASK in batch:
            values = batch[Columns.VF_PREDS].detach().reshape(-1).clone()
            bootstrap_rows = ~batch[Columns.LOSS_MASK].bool().reshape(-1)
            assert values.shape == bootstrap_rows.shape
            if bootstrap_rows.any():
                observations = tree.map_structure(lambda tensor: tensor[bootstrap_rows], batch[Columns.OBS])
                with torch.no_grad():
                    bootstrap_values = self._compute_network_values({Columns.OBS: observations})
                    values[bootstrap_rows] = bootstrap_values.reshape(-1).to(values)
            return values

        return self._compute_network_values(batch)

    def _compute_network_values(self, batch):
        self._network_forward(batch)
        values = self.network.value_function()
        assert isinstance(values, torch.Tensor)
        return values

    @torch.no_grad()
    def compute_action(self, observation, *, explore: bool):
        """Select one environment action from an unbatched observation."""
        device = next(self.parameters()).device
        observation_batch = convert_to_torch_tensor(batch_observations([observation]), device=device)
        module_batch = {Columns.OBS: observation_batch}
        if explore:
            output = self.forward_exploration(module_batch)
        else:
            output = self.forward_inference(module_batch)
        distribution = self.action_dist_cls.from_logits(output[Columns.ACTION_DIST_INPUTS])
        if not explore:
            distribution = distribution.to_deterministic()
        actions = distribution.sample()
        assert isinstance(actions, dict)
        assert "mode" in actions and "track_type" in actions
        return {
            "mode": int(actions["mode"].item()),
            "track_type": int(actions["track_type"].item()),
        }
