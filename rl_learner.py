# trackrl

import os

import numpy as np
import torch
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core import Columns
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.learner import AddOneTsToEpisodesAndTruncate, GeneralAdvantageEstimation
from ray.rllib.utils.postprocessing.value_predictions import compute_value_targets

from target_features import TARGET_INTENSITY_FEATURE_INDEX

class MaskedGeneralAdvantageEstimation(ConnectorV2):
    """Compute value targets with bootstrap rows and normalize over real actions."""

    def __init__(self, *, gamma, lambda_):
        super().__init__()
        self.gamma = gamma
        self.lambda_ = lambda_

    @torch.no_grad()
    def __call__(self, *, rl_module, batch, **kwargs):
        for module_id, module_batch in batch.items():
            values = rl_module[module_id].compute_values(module_batch)
            predictions = values.cpu().numpy()
            mask = module_batch[Columns.LOSS_MASK].bool().cpu().numpy()
            assert predictions.ndim == 1 and predictions.shape == mask.shape
            targets = compute_value_targets(
                values=predictions,
                rewards=module_batch[Columns.REWARDS].cpu().numpy(),
                terminateds=module_batch[Columns.TERMINATEDS].cpu().numpy(),
                truncateds=module_batch[Columns.TRUNCATEDS].cpu().numpy(),
                gamma=self.gamma, lambda_=self.lambda_,
            )
            valid = targets[mask] - predictions[mask]
            advantages = np.zeros_like(targets)
            if valid.size:
                advantages[mask] = (valid - valid.mean()) / max(1e-4, valid.std())
            module_batch[Postprocessing.VALUE_TARGETS] = torch.as_tensor(targets, device=values.device)
            module_batch[Postprocessing.ADVANTAGES] = torch.as_tensor(advantages, device=values.device)
        return batch


class TrackRLTorchPPOLearner(PPOTorchLearner):
    """PPO Learner preserving TrackRL's intensity-group normalization."""

    def build(self):
        threads = self.config.learner_config_dict.get("torch_num_threads")
        if threads is not None:
            assert isinstance(threads, int) and threads > 0, threads
            torch.set_num_threads(threads)
            print(f"TrackRL PPO Learner CPU threads: {torch.get_num_threads()}", flush=True)
        super().build()

        if self.config.torch_compile_learner:
            assert self._torch_compile_forward_train, "TrackRL currently supports compiling forward_train only"
            for module_id in self._module.keys():
                module = self._module[module_id]
                assert isinstance(module, TorchRLModule)
                module.compile(self._torch_compile_cfg)
                print(
                    f"TrackRL compiled forward_train: module={module_id} "
                    f"backend={self.config.torch_compile_learner_dynamo_backend} "
                    f"mode={self.config.torch_compile_learner_dynamo_mode}",
                    flush=True)

        requested = str(os.environ.get("TRACKRL_TORCH_DEVICE", "") or "").strip().lower()
        if requested != "mps":
            if self._learner_connector is not None and self.config.add_default_connectors_to_learner_pipeline:
                self._learner_connector.remove(GeneralAdvantageEstimation)
                self._learner_connector.append(MaskedGeneralAdvantageEstimation(gamma=self.config.gamma, lambda_=self.config.lambda_))
            return

        assert torch.backends.mps.is_built(), "TRACKRL_TORCH_DEVICE=mps requires a PyTorch build with MPS support"
        assert torch.backends.mps.is_available(), "TRACKRL_TORCH_DEVICE=mps was requested, but MPS is unavailable"
        assert self.config.num_learners == 0, "TrackRL MPS support currently requires the local Learner configuration num_learners=0"
        assert self.config.num_aggregator_actors_per_learner == 0, "TrackRL MPS support does not use aggregator actors"
        assert not self.config.torch_compile_learner, "Validate eager MPS training before enabling torch_compile_learner"

        self._device = torch.device("mps")
        self._map_module_to_device(self._module)

        self._learner_connector = self.config.build_learner_connector(
            input_observation_space=None, input_action_space=None, device=self._device)
        if self.config.add_default_connectors_to_learner_pipeline:
            self._learner_connector.prepend(AddOneTsToEpisodesAndTruncate())
            self._learner_connector.append(MaskedGeneralAdvantageEstimation(gamma=self.config.gamma, lambda_=self.config.lambda_))
        print("TrackRL PPO Learner device: mps", flush=True)

    @staticmethod
    def _normalize_group(advantages, mask):
        count = int(torch.count_nonzero(mask).item())
        if count <= 1:
            return count
        values = advantages[mask]
        mean = torch.mean(values)
        std = torch.std(values, correction=0)
        if float(std.detach().cpu().item()) < 1e-8:
            advantages[mask] = values - mean
        else:
            advantages[mask] = (values - mean) / (std + 1e-8)
        return count

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        assert Postprocessing.ADVANTAGES in batch
        assert Columns.OBS in batch
        observations = batch[Columns.OBS]
        assert isinstance(observations, dict)
        assert "observations" in observations
        structured_observations = observations["observations"]
        assert "target_inputs" in structured_observations
        target_inputs = structured_observations["target_inputs"]
        assert target_inputs.shape[-1] > TARGET_INTENSITY_FEATURE_INDEX

        module = self.module[module_id].unwrapped()
        assert hasattr(module, "network")
        assert hasattr(module.network, "intensity_bucket_threshold")
        threshold = float(module.network.intensity_bucket_threshold)

        target_intensity = target_inputs[..., TARGET_INTENSITY_FEATURE_INDEX]
        assert Columns.LOSS_MASK in batch
        loss_mask = batch[Columns.LOSS_MASK].bool()
        assert loss_mask.shape == target_intensity.shape
        finite = torch.isfinite(target_intensity)
        low_mask = loss_mask & finite & (target_intensity < threshold)
        high_mask = loss_mask & finite & (target_intensity >= threshold)
        advantages = batch[Postprocessing.ADVANTAGES].clone()
        advantages[~loss_mask] = 0.0
        low_count = self._normalize_group(advantages, low_mask)
        high_count = self._normalize_group(advantages, high_mask)
        batch[Postprocessing.ADVANTAGES] = advantages
        self.metrics.log_value((module_id, "advantage_group_norm_low_count"), low_count, window=1)
        self.metrics.log_value((module_id, "advantage_group_norm_high_count"), high_count, window=1)
        self.metrics.log_value((module_id, "advantage_group_norm_unknown_count"), int(torch.count_nonzero(loss_mask & ~finite).item()), window=1)
        return super().compute_loss_for_module(module_id=module_id, config=config, batch=batch, fwd_out=fwd_out)
