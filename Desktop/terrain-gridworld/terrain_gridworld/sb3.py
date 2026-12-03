from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import supersuit as ss
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import VecMonitor
from torch import nn

from terrain_gridworld.marl import GRID_CHANNELS, TerrainSummitParallelEnv
from terrain_gridworld.summit import PARK


class SummitFeatures(BaseFeaturesExtractor):
    """Reads a car's observation: a CNN over the five map channels, plus a
    small MLP over the battery, teammates, time and identity vector."""

    def __init__(self, observation_space: gym.spaces.Box, height: int = 16, width: int = 16,
                 features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)
        self.height, self.width = height, width
        self.grid_size = GRID_CHANNELS * height * width
        vector_size = observation_space.shape[0] - self.grid_size
        self.conv = nn.Sequential(
            nn.Conv2d(GRID_CHANNELS, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        conv_out = 64 * ((height + 1) // 2) * ((width + 1) // 2)
        self.vector = nn.Sequential(nn.Linear(vector_size, 64), nn.ReLU())
        self.body = nn.Sequential(nn.Linear(conv_out + 64, features_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        grid = obs[:, : self.grid_size].reshape(-1, GRID_CHANNELS, self.height, self.width)
        return self.body(torch.cat([self.conv(grid), self.vector(obs[:, self.grid_size :])], dim=1))


def make_vec_env(num_envs: int = 8, seed: int = 0, **env_kwargs: Any):
    """``num_envs`` copies of the PettingZoo environment as one SB3 vector env
    with ``num_envs × n_cars`` slots (one per car)."""
    env = TerrainSummitParallelEnv(fixed_agents=True, **env_kwargs)
    vec = ss.pettingzoo_env_to_vec_env_v1(env)
    vec = ss.concat_vec_envs_v1(vec, num_envs, num_cpus=0, base_class="stable_baselines3")
    # SuperSuit's SB3 wrapper has no working seed(); seed by resetting the copies (seed, seed+1, ...).
    inner = vec.venv
    vec.seed = lambda seed=None: [inner.reset(seed=seed)] and [seed] * vec.num_envs
    vec.seed(seed)
    return VecMonitor(vec)


class SummitStats(BaseCallback):
    """Tracks how often the team records the summit, from finished episodes."""

    def __init__(self, n_cars: int, window: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.n_cars = n_cars
        self.window = window
        self.summits: list[float] = []

    def _on_step(self) -> bool:
        dones = self.locals["dones"]
        infos = self.locals["infos"]
        # Every car of a copy ends together; count each copy once (its first car).
        for slot in range(0, len(dones), self.n_cars):
            if dones[slot]:
                self.summits.append(float(infos[slot].get("episode_summit", False)))
        if self.summits:
            self.logger.record("summit/rate", float(np.mean(self.summits[-self.window:])))
        return True


def new_model(env, height: int = 16, width: int = 16, seed: int = 0, **ppo_kwargs: Any) -> PPO:
    """A PPO model with the map-reading network, reluctant to park at first."""
    settings = dict(
        n_steps=128, batch_size=1024, n_epochs=4, learning_rate=3e-4, gamma=0.99,
        gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
    )
    settings.update(ppo_kwargs)
    model = PPO(
        "MlpPolicy", env, seed=seed, verbose=0,
        policy_kwargs=dict(
            features_extractor_class=SummitFeatures,
            features_extractor_kwargs=dict(height=height, width=width),
            net_arch=dict(pi=[], vf=[]),
        ),
        **settings,
    )
    with torch.no_grad():
        model.policy.action_net.weight.mul_(0.01)
        model.policy.action_net.bias.zero_()
        model.policy.action_net.bias[PARK] = -3.0
    return model


def train(total_steps: int = 1_500_000, num_envs: int = 8, seed: int = 0, path: str | Path | None = None,
          log_dir: str | None = None, checkpoint_every: int = 200_000, callbacks: list | None = None,
          env_kwargs: dict[str, Any] | None = None, **ppo_kwargs: Any) -> PPO:
    """Train the cars with SB3 PPO. ``total_steps`` counts car-steps."""
    env_kwargs = dict(env_kwargs or {})
    env = make_vec_env(num_envs, seed, **env_kwargs)
    probe = TerrainSummitParallelEnv(**env_kwargs)
    model = new_model(env, probe.height, probe.width, seed, tensorboard_log=log_dir, **ppo_kwargs)
    all_callbacks = [SummitStats(probe.n_cars)] + list(callbacks or [])
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_config(path, env_kwargs)
        all_callbacks.append(CheckpointCallback(
            max(checkpoint_every // env.num_envs, 1), str(path.parent / f"{path.name}_checkpoints"),
        ))
    model.learn(total_timesteps=total_steps, callback=all_callbacks, tb_log_name=path.name if path else "PPO")
    if path is not None:
        model.save(str(path))
    env.close()
    return model


def load(path: str | Path) -> tuple[PPO, dict[str, Any]]:
    """Load a model saved by ``train``; returns it and the env settings it used."""
    path = Path(path)
    zip_path = path if path.suffix == ".zip" else path.with_suffix(".zip")
    model = PPO.load(str(zip_path), device="cpu")
    config_path = zip_path.with_suffix(".json")
    env_kwargs = json.loads(config_path.read_text()).get("env_kwargs", {}) if config_path.exists() else {}
    return model, env_kwargs


class SB3Driver:
    """Wraps an SB3 model so ``terrain_gridworld.driving.run_policy`` can drive with it."""

    def __init__(self, model: PPO) -> None:
        self.model = model

    def act(self, obs: np.ndarray, greedy: bool = False):
        actions, _ = self.model.predict(obs, deterministic=greedy)
        return np.asarray(actions), None, None


def _write_config(path: Path, env_kwargs: dict[str, Any]) -> None:
    path.with_suffix(".json").write_text(json.dumps({"library": "stable-baselines3", "env_kwargs": env_kwargs},
                                                    indent=2))
