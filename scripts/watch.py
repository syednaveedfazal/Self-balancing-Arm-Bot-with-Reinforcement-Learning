"""Watch a trained policy: uv run python scripts/watch.py experiments/<run folder>"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from sabre.rl.networks import ActorCritic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--headless", action="store_true", help="only print the results")
    args = parser.parse_args()

    config = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    env = gym.make(config["env_id"], render_mode=None if args.headless else "human")
    obs_shape, action_shape = env.observation_space.shape, env.action_space.shape
    assert obs_shape and action_shape
    net = ActorCritic(obs_shape[0], action_shape[0], config["ppo"]["hidden_sizes"])
    net.load_state_dict(torch.load(args.run_dir / "policy.pt"))

    for episode in range(args.episodes):
        obs, _ = env.reset(seed=1000 + episode)  # starts that training never used
        steps, done = 0, False
        while not done:
            with torch.no_grad():
                # The middle of the bell curve: no exploration.
                action = net.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
            obs, _, terminated, truncated, _ = env.step(
                np.clip(action, env.action_space.low, env.action_space.high)  # type: ignore[attr-defined]
            )
            steps += 1
            done = terminated or truncated
        print(f"episode {episode + 1}: {steps} steps, {'fell' if terminated else 'time ran out'}")
    env.close()


if __name__ == "__main__":
    main()
