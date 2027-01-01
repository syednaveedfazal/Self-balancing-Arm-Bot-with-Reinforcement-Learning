"""The training loop: collect experience, learn from it, repeat."""

from typing import Any

import numpy as np
import torch
from gymnasium.vector import VectorEnv
from torch.utils.tensorboard import SummaryWriter

from sabre.rl.networks import ActorCritic
from sabre.rl.ppo import Batch, update
from sabre.rl.rollout import Collector


def train(envs: VectorEnv, config: dict[str, Any], seed: int, writer: SummaryWriter) -> ActorCritic:
    """Train a new policy with the `ppo` section of a config and return it."""
    torch.manual_seed(seed)
    obs_size = int(np.prod(envs.single_observation_space.shape or ()))
    action_size = int(np.prod(envs.single_action_space.shape or ()))
    steps_per_round = config["n_steps"] * envs.num_envs
    n_rounds = config["total_steps"] // steps_per_round

    net = ActorCritic(obs_size, action_size, config["hidden_sizes"])
    collector = Collector(envs, seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["learning_rate"])
    for i in range(n_rounds):
        batch = collector.collect(net, config)
        update(net, optimizer, batch, config)
        report(writer, (i + 1) * steps_per_round, net, batch, collector)
    return net


def report(
    writer: SummaryWriter, steps: int, net: ActorCritic, batch: Batch, collector: Collector
) -> None:
    """Log how training is going; call it after the update."""
    lengths = collector.episode_lengths[-20:]
    with torch.no_grad():
        new_log_probs = net.distribution(batch.obs).log_prob(batch.actions).sum(-1)
        log_ratio = new_log_probs - batch.log_probs
        metrics = {
            "episode_length": float(np.mean(lengths)) if lengths else float("nan"),
            "std": net.log_std.exp().mean().item(),
            "approx_kl": (log_ratio.exp() - 1 - log_ratio).mean().item(),
            "explained_variance": (1 - batch.advantages.var() / batch.targets.var()).item(),
        }
    for name, value in metrics.items():
        writer.add_scalar(name, value, steps)
    print(f"{steps:>8} steps | " + " | ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
