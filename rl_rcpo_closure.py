# trackrl

import math

from ray.rllib.core import Columns
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.connectors.learner import AddOneTsToEpisodesAndTruncate

from rl_learner import MaskedGeneralAdvantageEstimation, TrackRLTorchPPOLearner

RCPO_DEFAULTS = {
    "rcpo_closure_enabled": False,
    "rcpo_closure_failure_limit": 0.35,
    "rcpo_closure_multiplier_lr": 0.5,
    "rcpo_closure_initial_multiplier": 0.0,
    "rcpo_closure_max_multiplier": 100.0,
}
RCPO_EPISODES = "rcpo_closure_episodes"
RCPO_STATE = "rcpo_closure"

def validate_rcpo_config(config):
    values = {key: config.get(key, default) for key, default in RCPO_DEFAULTS.items()}
    if not isinstance(values["rcpo_closure_enabled"], bool):
        raise ValueError("rcpo_closure_enabled must be a boolean")
    for key in RCPO_DEFAULTS:
        if key != "rcpo_closure_enabled":
            values[key] = float(values[key])
            if not math.isfinite(values[key]):
                raise ValueError(f"{key} must be finite")
    if not 0.0 <= values["rcpo_closure_failure_limit"] < 1.0:
        raise ValueError("rcpo_closure_failure_limit must be in [0, 1)")
    if values["rcpo_closure_multiplier_lr"] <= 0.0:
        raise ValueError("rcpo_closure_multiplier_lr must be positive")
    if not 0.0 <= values["rcpo_closure_initial_multiplier"] <= values["rcpo_closure_max_multiplier"]:
        raise ValueError("RCPO multipliers must satisfy 0 <= initial <= maximum")
    if values["rcpo_closure_max_multiplier"] <= 0.0:
        raise ValueError("rcpo_closure_max_multiplier must be positive")
    return values

class CaptureClosureOutcomes(ConnectorV2):
    """Capture real endings before Ray marks unfinished chunks as truncated."""

    def __call__(self, *, episodes, batch, shared_data, **kwargs):
        outcomes = []
        for episode in self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False):
            completed = episode.is_done
            cost = 0.0
            if completed:
                info = episode.get_infos(-1)
                assert "closed" in info, "RCPO closure requires RLClosureGen2 terminal closure info"
                # The constraint covers completed tracks, including A* help.
                # closed_by_policy separately measures closure without A*.
                cost = float(info["closed"] < 0.5)
            outcomes.append((len(episode), completed, cost))
        shared_data[RCPO_EPISODES] = outcomes
        return batch


class RCPOClosureGeneralAdvantageEstimation(MaskedGeneralAdvantageEstimation):
    """Penalize genuine failures before GAE; update lambda once per PPO batch.

    Environment returns stay unchanged, so sampling/evaluation returns remain
    comparable to the baseline. The critic learns the penalized return. Lambda
    is held fixed across a batch and its PPO epochs; the update applies to the
    next batch. Only completed generation attempts enter the failure rate.
    """

    def __init__(self, *, gamma, lambda_, config):
        super().__init__(gamma=gamma, lambda_=lambda_)
        values = validate_rcpo_config(config)
        self.failure_limit = values["rcpo_closure_failure_limit"]
        self.multiplier_lr = values["rcpo_closure_multiplier_lr"]
        self.max_multiplier = values["rcpo_closure_max_multiplier"]
        self.multiplier = values["rcpo_closure_initial_multiplier"]
        self.num_updates = 0

    def get_state(self, **kwargs):
        return {"multiplier": self.multiplier, "num_updates": self.num_updates}

    def set_state(self, state):
        multiplier = float(state["multiplier"])
        if not math.isfinite(multiplier) or not 0.0 <= multiplier <= self.max_multiplier:
            raise ValueError("Restored RCPO multiplier is outside the configured bounds")
        self.multiplier = multiplier
        self.num_updates = int(state["num_updates"])

    def __call__(self, *, batch, shared_data, metrics=None, **kwargs):
        assert len(batch) == 1, "Closure RCPO supports one policy"
        module_id, module_batch = next(iter(batch.items()))
        rewards = module_batch[Columns.REWARDS].clone()
        terminateds = module_batch[Columns.TERMINATEDS].clone()
        completed_count = 0
        failure_count = 0.0
        offset = 0
        for length, completed, cost in shared_data[RCPO_EPISODES]:
            assert length > 0
            terminal_index = offset + length - 1
            assert bool(module_batch[Columns.LOSS_MASK][terminal_index])
            assert not bool(module_batch[Columns.LOSS_MASK][terminal_index + 1])
            if completed:
                rewards[terminal_index] -= self.multiplier * cost
                # An environment truncation ends this generation attempt too.
                # Do not bootstrap a future penalty beyond a completed attempt.
                terminateds[terminal_index] = True
                completed_count += 1
                failure_count += cost
            offset += length + 1  # Ray appended one bootstrap row per chunk.
        assert offset == rewards.shape[0]
        module_batch[Columns.REWARDS] = rewards
        module_batch[Columns.TERMINATEDS] = terminateds
        used_multiplier = self.multiplier
        result = super().__call__(batch=batch, shared_data=shared_data, **kwargs)
        if completed_count:
            failure_rate = failure_count / completed_count
            self.multiplier = min(
                self.max_multiplier,
                max(0.0, self.multiplier + self.multiplier_lr * (failure_rate - self.failure_limit)),
            )
            self.num_updates += 1
        if metrics is not None:
            values = {
                "rcpo_closure_multiplier": used_multiplier,
                "rcpo_closure_next_multiplier": self.multiplier,
                "rcpo_closure_completed_episodes": completed_count,
                "rcpo_closure_failed_episodes": failure_count,
                "rcpo_closure_failure_limit": self.failure_limit,
                "rcpo_closure_num_updates": self.num_updates,
                "rcpo_closure_penalty_per_env_step": used_multiplier * failure_count / (offset - len(shared_data[RCPO_EPISODES])),
            }
            if completed_count:
                values["rcpo_closure_failure_rate"] = failure_rate
            for key, value in values.items():
                metrics.log_value((module_id, key), value, window=1)
        return result


class RCPOClosurePPOLearner(TrackRLTorchPPOLearner):
    def build(self):
        super().build()
        assert self.config.num_learners <= 1, "Closure RCPO requires a single Learner"
        assert self.config.num_aggregator_actors_per_learner == 0, "Closure RCPO must process episodes on the Learner"
        self._rcpo_closure_gae = RCPOClosureGeneralAdvantageEstimation(
            gamma=self.config.gamma,
            lambda_=self.config.lambda_,
            config=self.config.env_config,
        )
        self._learner_connector.insert_before(AddOneTsToEpisodesAndTruncate, CaptureClosureOutcomes())
        self._learner_connector.remove(MaskedGeneralAdvantageEstimation)
        self._learner_connector.append(self._rcpo_closure_gae)

    def get_state(self, components=None, *, not_components=None, **kwargs):
        state = super().get_state(components=components, not_components=not_components, **kwargs)
        if self._check_component(RCPO_STATE, components, not_components):
            state[RCPO_STATE] = self._rcpo_closure_gae.get_state()
        return state

    def set_state(self, state):
        super().set_state(state)
        if RCPO_STATE in state:
            self._rcpo_closure_gae.set_state(state[RCPO_STATE])
