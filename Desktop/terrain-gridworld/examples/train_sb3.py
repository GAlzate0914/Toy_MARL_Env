import argparse
import os
import sys

# Let the examples run straight from the project folder, without installing it.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from terrain_gridworld.sb3 import train  # noqa: E402


class Progress(BaseCallback):
    """Prints the summit rate and mean episode return every few updates."""

    def __init__(self, every: int = 5):
        super().__init__()
        self.every, self.updates = every, 0

    def _on_rollout_end(self):
        self.updates += 1
        if self.updates % self.every:
            return
        values = self.logger.name_to_value
        summit = values.get("summit/rate", float("nan"))
        print(f"{self.num_timesteps:>10,} steps  summit {summit:5.0%}", flush=True)

    def _on_step(self):
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=2_400_000, help="car-steps of experience")
    parser.add_argument("--envs", type=int, default=8, help="environment copies run side by side")
    parser.add_argument("--silent", action="store_true", help="cars see only their own explored cells")
    parser.add_argument("--battery", type=float, default=150.0, help="starting charge per car")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0 = default)")
    parser.add_argument("--out", default="models/sb3_team")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    out = args.out[:-4] if args.out.endswith(".zip") else args.out
    print(f"Training {'silent' if args.silent else 'map-sharing'} cars with Stable-Baselines3 for "
          f"{args.steps:,} car-steps. Saving to {out}.zip", flush=True)
    train(
        total_steps=args.steps, num_envs=args.envs, seed=args.seed, path=out,
        log_dir=os.path.join(os.path.dirname(out) or ".", "tensorboard"),
        callbacks=[Progress()],
        env_kwargs={"share_map": not args.silent, "battery": args.battery},
    )
    print(f"Done. Saved {out}.zip")


if __name__ == "__main__":
    main()
