from __future__ import annotations

from typing import Any, Callable

import numpy as np

from terrain_gridworld.marl import TerrainSummitParallelEnv


def run_policy(policy: Any, env: TerrainSummitParallelEnv, seed: int | None = None,
               greedy: bool = False, terrain_seed: int | None = None,
               on_step: Callable[[TerrainSummitParallelEnv], None] | None = None) -> dict[str, float]:
    """Play one episode with a trained policy and report how it went."""
    options = {"terrain_seed": terrain_seed} if terrain_seed is not None else None
    obs, _ = env.reset(seed=seed, options=options)
    if on_step:
        on_step(env)
    steps = 0
    while env.agents:
        agents = [a for a in obs if a in env.agents]
        actions = policy.act(np.stack([obs[a] for a in agents]), greedy=greedy)[0]
        obs, _, _, _, _ = env.step(dict(zip(agents, (int(x) for x in actions))))
        steps += 1
        if on_step:
            on_step(env)
    base = env.base
    return {
        "summit": float(base.summit_recorded),
        "steps": float(steps),
        "explored": float(env.explored.any(axis=0).mean()),
        "charge_left": float(np.mean(base.batteries / base.capacity)) if np.isfinite(base.capacity) else 1.0,
        "all_parked": float(base.parked_cars.all()),
    }
