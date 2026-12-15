# trackrl

"""Target selection and episode execution for RL track generation."""

import os
import random
from functools import partial

from tqdm import tqdm

from target_features import TARGET_FEATURE_NAMES

NON_CORRELATED_TARGET_FIELDS = {"excitement_ratio", "intensity_ratio"}

def configure_worker_threads():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

def create_generation_env(config, checkpoint, track_dir, random_actions):
    config["checkpoint_folder"] = checkpoint
    config["raw_norm_log_interval"] = 0
    config["worker_index"] = 0 if random_actions else os.getpid() % 100000
    env = config["env"](config)
    env.log_dir = track_dir
    return env

def max_target_preset(env_config=None):
    if env_config is None:
        from env_config import generation_config_for_size
        env_config = generation_config_for_size()
    buckets = env_config["target_intensity_buckets"]
    assert "max" in buckets, "target_intensity_buckets must include a max bucket"
    return {
        name: tuple(bounds)
        for name, bounds in buckets["max"].items()
        if name in TARGET_FEATURE_NAMES
    }

def target_presets(sample_targets=False, max_targets=False, env_config=None):
    if max_targets:
        return [("max", max_target_preset(env_config))]
    if sample_targets:
        return [("sampled", None)]
    return [
        ("intense", {"intensity_ratio": (650, 700)}),
        ("gentler", {"intensity_ratio": (400, 450)}),
    ]

def generation_uses_max_only(env_config=None):
    if env_config is None:
        from env_config import generation_config_for_size
        env_config = generation_config_for_size()
    return env_config["target_intensity_bucket_sampling"] == "max_only"

def sample_generation_targets(target_spec):
    if target_spec is None:
        return None
    targets = {}
    for name, value in target_spec.items():
        if isinstance(value, (tuple, list)) and len(value) == 2:
            min_val, max_val = value
            targets[name] = random.randint(int(min_val), int(max_val))
        else:
            targets[name] = value
    return targets

def sample_correlated_generation_targets(target_spec, env, correlate_targets=False):
    targets = sample_generation_targets(target_spec)
    if targets is None or not correlate_targets:
        return targets

    assert "target_sampler" in dir(env)
    assert "starting_target_ranges" in dir(env)
    sampler = env.target_sampler
    bucket_name = sampler.target_intensity_bucket_from_targets(targets)
    if bucket_name not in sampler.target_intensity_buckets:
        return targets

    target_names = {target.name for target in env.starting_target_ranges}
    correlated_targets = dict(targets)
    correlated_targets.update(sampler.sample_bucket_targets(bucket_name, target_names - NON_CORRELATED_TARGET_FIELDS))
    return correlated_targets

def run_random_episode(env, target_spec, seed, correlate_targets=False, *, select_action, progress_desc):
    from track_generators import RandomTrackGen

    sample_targets = partial(sample_correlated_generation_targets, target_spec, env, correlate_targets=correlate_targets)
    return RandomTrackGen.run_random_episode(env, seed, sample_targets, select_action, progress_desc)

def run_episode(algo, env, target_spec, explore, seed=None, correlate_targets=False, *, random_episode):
    if algo is None:
        return random_episode(env, target_spec, seed, correlate_targets)
    from rl_module import TrackRLTorchRLModule

    module = algo if isinstance(algo, TrackRLTorchRLModule) else algo.get_module()

    targets = sample_correlated_generation_targets(target_spec, env, correlate_targets=correlate_targets)
    if targets is None:
        obs, _info = env.reset(seed=seed)
    else:
        obs, _info = env.reset(seed=seed, targets=targets)
    terminated = truncated = False
    reward = 0.0
    info = {}
    with tqdm(desc="RL policy steps", unit="step", delay=10, leave=False) as progress:
        while not (terminated or truncated):
            action = module.compute_action(obs, explore=explore)
            obs, reward, terminated, truncated, info = env.step(action)
            progress.update(1)
    return float(reward), bool(terminated), bool(truncated), info
