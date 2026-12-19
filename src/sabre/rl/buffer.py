"""Turn collected experience into training targets for PPO."""

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Return the advantage of every step: how much better it went than the critic expected.

    All tensors have shape (n_steps, n_envs). `terminated` and `truncated` hold 1.0 or 0.0.
    `next_values` is the critic's value of the observation each step led to. At the end of an
    episode that is the last observation of the old episode, not the first of the new one.
    """
    done = torch.maximum(terminated, truncated)
    advantages = torch.zeros_like(rewards)
    advantage = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1 - terminated[t]) - values[t]
        advantage = delta + gamma * gae_lambda * (1 - done[t]) * advantage
        advantages[t] = advantage

    return advantages
