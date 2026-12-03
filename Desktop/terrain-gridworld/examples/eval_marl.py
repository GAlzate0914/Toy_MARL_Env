import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym  
import numpy as np  
from PIL import Image, ImageDraw, ImageFont  

import terrain_gridworld
from terrain_gridworld import CarTeam  
from terrain_gridworld.marl import TerrainSummitParallelEnv
from terrain_gridworld.multi import CAR_COLORS 
from terrain_gridworld.driving import run_policy  


def evaluate_policy(policy, env_kwargs, maps, greedy=False):
    env = TerrainSummitParallelEnv(**env_kwargs)
    results = [run_policy(policy, env, seed=m, terrain_seed=m, greedy=greedy) for m in maps]
    return _summary(results)


def evaluate_random(env_kwargs, maps):
    env = TerrainSummitParallelEnv(**env_kwargs)
    results = []
    for m in maps:
        env.reset(seed=m, options={"terrain_seed": m})
        rng = np.random.default_rng(m)
        steps = 0
        while env.agents:
            env.step({a: int(rng.integers(5)) for a in env.agents})
            steps += 1
        results.append(_outcome(env, steps))
    return _summary(results)


def evaluate_scripted(env_kwargs, maps, communicate=True):
    battery = env_kwargs.get("battery", 150.0)
    max_steps = env_kwargs.get("max_steps", 300)
    results = []
    for m in maps:
        env = gym.make("TerrainSummitTeam-v0", terrain_seed=m, resolution=8, battery=battery,
                       max_episode_steps=max_steps)
        team = CarTeam.for_env(env, seed=0, communicate=communicate)
        states, info = env.reset(seed=m)
        team.reset(states, info)
        steps = 0
        while True:
            states, _, terminated, truncated, info = env.step(team.act())
            team.observe(states, info)
            steps += 1
            if terminated or truncated:
                break
        base = env.unwrapped
        results.append({
            "summit": float(base.summit_recorded),
            "steps": float(steps),
            "explored": float(len(team.shared.visited) / (base.nrow * base.ncol)) if communicate else float("nan"),
            "charge_left": float(np.mean(base.batteries / base.capacity)),
            "all_parked": float(base.parked_cars.all()),
        })
    return _summary(results)


def _outcome(env, steps):
    base = env.base
    return {
        "summit": float(base.summit_recorded),
        "steps": float(steps),
        "explored": float(env.explored.any(axis=0).mean()),
        "charge_left": float(np.mean(base.batteries / base.capacity)),
        "all_parked": float(base.parked_cars.all()),
    }


def _summary(results):
    summary = {}
    for key in results[0]:
        values = np.array([r[key] for r in results], dtype=float)
        summary[key] = float(values[~np.isnan(values)].mean()) if (~np.isnan(values)).any() else float("nan")
    return summary


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def record_gif(policy, env_kwargs, path, terrain_seed=0, greedy=False, label="trained PPO"):
    env = TerrainSummitParallelEnv(render_mode="rgb_array", **env_kwargs)
    trails = {a: [] for a in env.possible_agents}
    frames = []
    names = dict(zip(env.possible_agents, env.base.car_names))

    def capture(e):
        base = e.base
        for agent, state in zip(e.possible_agents, base.positions):
            trails[agent].append(base.to_cell(state))
        frame = Image.fromarray(e.render())
        draw = ImageDraw.Draw(frame)
        size = base.resolution
        dot = max(size // 9, 2)
        for agent, trail in trails.items():
            for row, col in trail[:-1]:
                x, y = (col + 0.5) * size, (row + 0.5) * size
                draw.ellipse((x - dot, y - dot, x + dot, y + dot), fill=CAR_COLORS[names[agent]],
                             outline=(30, 30, 30))
        image = Image.new("RGB", (frame.width, frame.height + 44), (20, 20, 24))
        image.paste(frame, (0, 0))
        draw = ImageDraw.Draw(image)
        font = _font(max(size * 2 // 5, 14))
        x = 10
        head = f"Step {e.steps}  {label}"
        draw.text((x, frame.height + 10), head, font=font, fill=(255, 255, 255))
        x += draw.textlength(head, font=font) + 20
        if base.summit_recorded:
            draw.text((x, frame.height + 10), "Summit recorded", font=font, fill=(255, 205, 40))
            x += draw.textlength("Summit recorded", font=font) + 20
        for name, battery, parked in zip(base.car_names, base.batteries, base.parked_cars):
            text = f"{name} {100 * battery / base.capacity:.0f}%" + (" P" if parked else "")
            draw.text((x, frame.height + 10), text, font=font, fill=CAR_COLORS[name])
            x += draw.textlength(text, font=font) + 16
        frames.append(image)

    outcome = run_policy(policy, env, seed=terrain_seed, terrain_seed=terrain_seed, greedy=greedy,
                         on_step=capture)
    frames += [frames[-1]] * 8
    swatch = np.repeat(np.array(list(CAR_COLORS.values()) + [(32, 32, 36), (245, 245, 245)],
                                dtype=np.uint8), 4000, axis=0)
    sample = np.concatenate([np.asarray(frames[-1]).reshape(-1, 3), swatch])[None]
    palette = Image.fromarray(sample).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(path, save_all=True, append_images=gif[1:], duration=200, loop=0)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", nargs="?", default="models/summit_team.pt")
    parser.add_argument("--maps", type=int, default=100, help="number of test maps")
    parser.add_argument("--greedy", action="store_true", help="always take the most likely action")
    parser.add_argument("--gif", default=None, help="also save a GIF of the trained cars")
    parser.add_argument("--gif-map", type=int, default=0)
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()

    if args.checkpoint.endswith(".zip"):
        from terrain_gridworld.sb3 import SB3Driver, load

        model, env_kwargs = load(args.checkpoint)
        policy, env_kwargs = SB3Driver(model), dict(env_kwargs)
    else:  # a .pt model from the original hand-written PyTorch trainer
        from terrain_gridworld.rl import load_policy

        policy, config = load_policy(args.checkpoint)
        env_kwargs = dict(config.get("env_kwargs", {}))
    maps = range(args.maps)
    print(f"Evaluating {args.checkpoint} on {args.maps} unseen maps "
          f"({'map-sharing' if env_kwargs.get('share_map', True) else 'silent'} cars)\n")

    rows = [("Trained PPO cars", evaluate_policy(policy, env_kwargs, maps, args.greedy))]
    # if not args.no_baselines:
    #     rows.append(("Scripted team (talking)", evaluate_scripted(env_kwargs, maps, True)))
    #     rows.append(("Scripted team (silent)", evaluate_scripted(env_kwargs, maps, False)))
    #     rows.append(("Random cars", evaluate_random(env_kwargs, maps)))

    print(f"{'':26}{'summit':>8}{'steps':>8}{'explored':>10}{'charge left':>13}{'all parked':>12}")
    for name, s in rows:
        explored = "-" if np.isnan(s["explored"]) else f"{s['explored']:.0%}"
        print(f"{name:26}{s['summit']:>8.0%}{s['steps']:>8.0f}{explored:>10}"
              f"{s['charge_left']:>13.0%}{s['all_parked']:>12.0%}")

    if args.gif:
        label = "SB3 PPO" if args.checkpoint.endswith(".zip") else "trained PPO"
        outcome = record_gif(policy, env_kwargs, args.gif, args.gif_map, args.greedy, label)
        found = "recorded" if outcome["summit"] else "did NOT record"
        print(f"\nGIF: the trained cars {found} the summit on map {args.gif_map} "
              f"in {outcome['steps']:.0f} steps. Saved {args.gif}")


if __name__ == "__main__":
    main()
