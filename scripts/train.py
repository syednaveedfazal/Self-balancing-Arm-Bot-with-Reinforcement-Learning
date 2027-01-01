"""Train a policy: uv run python scripts/train.py --config configs/pendulum.yaml"""

import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
import yaml
from gymnasium.vector import AutoresetMode
from torch.utils.tensorboard import SummaryWriter

from sabre.rl.training import train
from sabre.utils.config import REPO_ROOT, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file, relative to the repo root")
    parser.add_argument("--total-steps", type=int, help="override the config, for short trials")
    parser.add_argument("--seed", type=int, help="override the config")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.total_steps is not None:
        config["ppo"]["total_steps"] = args.total_steps
    if args.seed is not None:
        config["seed"] = args.seed
    config["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()

    name = f"{datetime.now():%Y-%m-%d_%H%M%S}_{Path(args.config).stem}"
    run_dir = REPO_ROOT / "experiments" / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    envs = gym.make_vec(
        config["env_id"],
        num_envs=config["ppo"]["n_envs"],
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
    )
    start = time.perf_counter()
    with SummaryWriter(run_dir) as writer:
        net = train(envs, config["ppo"], config["seed"], writer)
    torch.save(net.state_dict(), run_dir / "policy.pt")
    print(f"Finished in {time.perf_counter() - start:.0f} s, saved to {run_dir}")


if __name__ == "__main__":
    main()
