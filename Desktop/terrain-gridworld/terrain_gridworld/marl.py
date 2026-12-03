"""PettingZoo version of the multi-car summit search, for multi-agent learning."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from terrain_gridworld.multi import CAR_NAMES, MultiCarSummitEnv
from terrain_gridworld.summit import PARK

GRID_CHANNELS = 5


class TerrainSummitParallelEnv(ParallelEnv):
    """RC cars searching for the summit, as a PettingZoo ``ParallelEnv``.

    This wraps ``MultiCarSummitEnv`` (same terrain, moves, batteries and
    recording) and adds what learning agents need: a richer observation per
    car, a reward signal per car, and a new map every episode by default.

    Agents: ``"red"``, ``"yellow"``, ``"blue"`` (and ``"green"`` with four
    cars). An agent leaves ``env.agents`` once it has parked or run flat.

    Actions: ``Discrete(5)`` per agent: 0 left, 1 down, 2 right, 3 up, 4 park.

    Observations: a flat ``float32`` vector, every value in [0, 1]. The first
    ``5 * height * width`` values are five grid channels (reshape to
    ``(5, height, width)``):

    0. Known elevation: the altimeter reading of every explored cell, 0 elsewhere.
    1. Explored: 1 for cells that have been driven over.
    2. This car's position.
    3. Teammates' positions (cars still driving).
    4. The highest cell found so far.

    The rest is a vector: this car's battery, each teammate's battery, the
    fraction of the episode used, and a one-hot of which car this is.

    Communication: with ``share_map=True`` (default) every car sees the whole
    team's explored map, teammates' positions and batteries, like the
    scripted ``CarTeam``'s radio. With ``share_map=False`` each car sees only
    the cells it explored itself, and the teammate channels are zero.

    Rewards per agent (weights adjustable):

    - ``summit_reward`` to every car when the team first records the summit.
    - ``record_reward`` × the rise in the highest elevation found, to every car.
    - ``explore_reward`` to a car for each cell it is the first to explore.
    - ``-charge_penalty`` × the fraction of its battery a car used this step.

    Episodes end when every car has parked or run flat, or are truncated
    after ``max_steps``.

    With ``fixed_agents=True`` a car that has parked or run flat stays in
    ``env.agents`` until the episode ends, as libraries like SuperSuit and
    Stable-Baselines3 expect. Its actions are ignored, its observation is all
    zeros and its reward is 0; every car is terminated (or truncated) together.

    Args:
        n_cars: Number of cars, 1 to 4.
        terrain_seed: A fixed map, or None for a new random map each episode.
        share_map: Whether cars see the team's shared knowledge (see above).
        max_steps: Step limit per episode.
        summit_reward, record_reward, explore_reward, charge_penalty: Reward
            weights.
        render_mode: ``"rgb_array"``, ``"human"``, ``"ansi"`` or None.
        fixed_agents: Keep finished cars in the episode (see above).
        **env_kwargs: Other ``TerrainSummitEnv`` options, such as ``battery``,
            ``climb_cost`` or ``is_slippery``. ``resolution`` defaults to 8
            without rendering (faster) and 48 with it.
    """

    metadata = {
        "name": "terrain_summit_team_v0",
        "render_modes": ["human", "rgb_array", "ansi"],
        "render_fps": 8,
        "is_parallelizable": True,
    }

    def __init__(
        self,
        n_cars: int = 3,
        terrain_seed: int | None = None,
        share_map: bool = True,
        max_steps: int = 300,
        summit_reward: float = 10.0,
        record_reward: float = 2.0,
        explore_reward: float = 0.05,
        charge_penalty: float = 1.0,
        render_mode: str | None = None,
        fixed_agents: bool = False,
        **env_kwargs: Any,
    ) -> None:
        if not 1 <= n_cars <= len(CAR_NAMES):
            raise ValueError(f"n_cars must be 1 to {len(CAR_NAMES)}, got {n_cars}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode: {render_mode!r}")
        env_kwargs.setdefault("resolution", 8 if render_mode is None else 48)

        self.n_cars = n_cars
        self.terrain_seed = terrain_seed
        self.share_map = share_map
        self.max_steps = max_steps
        self.summit_reward = summit_reward
        self.record_reward = record_reward
        self.explore_reward = explore_reward
        self.charge_penalty = charge_penalty
        self.render_mode = render_mode
        self.fixed_agents = fixed_agents
        self.env_kwargs = env_kwargs

        self.possible_agents = [name.lower() for name in CAR_NAMES[:n_cars]]
        self.agents: list[str] = []
        self.active: list[str] = []
        self._index = {agent: i for i, agent in enumerate(self.possible_agents)}

        # Build one map up front so the spaces know the grid size.
        self.base = self._make_base(0 if terrain_seed is None else terrain_seed)
        self.height, self.width = self.base.nrow, self.base.ncol
        self.obs_size = GRID_CHANNELS * self.height * self.width + 2 * n_cars + 1
        self._observation_space = spaces.Box(0.0, 1.0, shape=(self.obs_size,), dtype=np.float32)
        self._action_space = spaces.Discrete(5)
        self._rng = np.random.default_rng()

    def observation_space(self, agent: str) -> spaces.Box:
        return self._observation_space

    def action_space(self, agent: str) -> spaces.Discrete:
        return self._action_space

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        map_seed = options.get("terrain_seed", self.terrain_seed)
        if map_seed is None:
            map_seed = int(self._rng.integers(1000, 2**31 - 1))
        if map_seed != self.base.terrain_seed:
            self.base.close()
            self.base = self._make_base(map_seed)
        positions, info = self.base.reset(seed=int(self._rng.integers(2**31 - 1)))

        self.map_seed = map_seed
        self.agents = list(self.possible_agents)
        self.active = list(self.possible_agents)
        self.steps = 0
        self.explored = np.zeros((self.n_cars, self.height, self.width), dtype=bool)
        for i, state in enumerate(positions):
            self.explored[i][self.base.to_cell(state)] = True
        self._best = float(info["recorded_elevation"])
        self._last_info = info
        return self._observations(), self._infos()

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict]
    ]:
        if not self.agents:
            raise RuntimeError("all agents are done; call reset()")
        live = list(self.active)
        joint = [int(actions.get(agent, PARK)) if agent in live else PARK for agent in self.possible_agents]
        batteries_before = self.base.batteries.copy()
        team_explored = self.explored.any(axis=0)

        positions, _, terminated, _, info = self.base.step(joint)
        self.steps += 1

        rewards = {agent: 0.0 for agent in self.agents}
        newly = np.zeros_like(team_explored)
        for agent in live:
            i = self._index[agent]
            cell = self.base.to_cell(positions[i])
            if not team_explored[cell] and not newly[cell]:
                rewards[agent] += self.explore_reward
                newly[cell] = True
            self.explored[i][cell] = True
            if np.isfinite(self.base.capacity):
                used = (batteries_before[i] - self.base.batteries[i]) / self.base.capacity
                rewards[agent] -= self.charge_penalty * used

        best = float(info["recorded_elevation"])
        team_bonus = self.record_reward * max(best - self._best, 0.0)
        if info["winner"] is not None:
            team_bonus += self.summit_reward
        self._best = best
        for agent in live:
            rewards[agent] += team_bonus

        truncated = self.steps >= self.max_steps
        stopped = {}
        for agent in live:
            i = self._index[agent]
            stopped[agent] = bool(info["parked"][i] or info["batteries"][i] <= 0 or terminated)
        self.active = [a for a in live if not (stopped[a] or truncated)]
        self._last_info = info

        if self.fixed_agents:
            over = not self.active
            agents = list(self.agents)
            terminations = {a: over and not truncated for a in agents}
            truncations = {a: over and truncated for a in agents}
        else:
            agents = live
            terminations = {a: stopped[a] for a in agents}
            truncations = {a: truncated and not stopped[a] for a in agents}

        observations = self._observations(agents)
        infos = self._infos(agents)
        for agent_info in infos.values():  # step-only copy; survives SuperSuit's auto-reset
            agent_info["episode_summit"] = agent_info["summit_recorded"]
        self.agents = [a for a in agents if not (terminations[a] or truncations[a])]
        if self.render_mode == "human":
            self.render()
        return observations, rewards, terminations, truncations, infos

    def render(self) -> Any:
        return self.base.render()

    def close(self) -> None:
        self.base.close()

    def observe(self, agent: str) -> np.ndarray:
        """The current observation of one agent."""
        return self._observation(self._index[agent])

    # Internals

    def _make_base(self, terrain_seed: int) -> MultiCarSummitEnv:
        return MultiCarSummitEnv(
            n_cars=self.n_cars, terrain_seed=terrain_seed, render_mode=self.render_mode,
            **self.env_kwargs,
        )

    def _observations(self, agents: list[str] | None = None) -> dict[str, np.ndarray]:
        agents = agents or self.agents
        if not agents:
            return {}
        shared = self._knowledge_grid(self.explored.any(axis=0)) if self.share_map else None
        return {
            a: self._observation(self._index[a], shared) if a in self.active or not self.fixed_agents
            else np.zeros(self.obs_size, dtype=np.float32)
            for a in agents
        }

    def _knowledge_grid(self, known: np.ndarray) -> np.ndarray:
        """Channels 0, 1 and 4 for a set of explored cells."""
        grid = np.zeros((GRID_CHANNELS, self.height, self.width), dtype=np.float32)
        elevation = np.where(known, self.base.elevation, 0.0)
        grid[0] = elevation
        grid[1] = known
        if known.any():
            best = np.argmax(np.where(known, self.base.elevation, -1.0))
            grid[4].flat[best] = 1.0
        return grid

    def _observation(self, i: int, shared: np.ndarray | None = None) -> np.ndarray:
        base = self.base
        if shared is None:
            shared = self._knowledge_grid(
                self.explored.any(axis=0) if self.share_map else self.explored[i]
            )
        grid = shared.copy()
        grid[2].flat[base.positions[i]] = 1.0
        if self.share_map:
            active = ~base.parked_cars & (base.batteries > 0)
            for j in range(self.n_cars):
                if j != i and active[j]:
                    grid[3].flat[base.positions[j]] = 1.0

        charge = np.ones(self.n_cars) if not np.isfinite(base.capacity) else base.batteries / base.capacity
        others = [charge[j] if self.share_map else 0.0 for j in range(self.n_cars) if j != i]
        identity = np.zeros(self.n_cars)
        identity[i] = 1.0
        vector = np.concatenate([[charge[i]], others, [self.steps / self.max_steps], identity])
        return np.concatenate([grid.ravel(), vector]).astype(np.float32)

    def _infos(self, agents: list[str] | None = None) -> dict[str, dict[str, Any]]:
        info = self._last_info
        result = {}
        for agent in agents or self.agents:
            i = self._index[agent]
            result[agent] = {
                "elevation": float(info["elevations"][i]),
                "battery": float(info["batteries"][i]),
                "summit_recorded": bool(info["summit_recorded"]),
                "recorded": info["recorded"],
                "map_seed": self.map_seed,
            }
        return result


def parallel_env(**kwargs: Any) -> TerrainSummitParallelEnv:
    """PettingZoo-style constructor."""
    return TerrainSummitParallelEnv(**kwargs)
