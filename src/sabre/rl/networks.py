"""Actor and critic networks for PPO."""

from collections.abc import Sequence

import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_size: int, hidden_sizes: Sequence[int], output_size: int) -> nn.Sequential:
    """Build a plain network: linear layers with tanh between them."""
    layers: list[nn.Module] = []
    size = input_size
    for hidden_size in hidden_sizes:
        layers += [nn.Linear(size, hidden_size), nn.Tanh()]
        size = hidden_size
    layers.append(nn.Linear(size, output_size))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """The actor picks actions, the critic predicts the reward still to come."""

    def __init__(self, obs_size: int, action_size: int, hidden_sizes: Sequence[int]) -> None:
        super().__init__()

        self.actor = mlp(obs_size, hidden_sizes, action_size)
        self.critic = mlp(obs_size, hidden_sizes, output_size=1)
        self.log_std = nn.Parameter(torch.zeros(action_size))

    def distribution(self, obs: torch.Tensor) -> Normal:
        """Return the bell curve that actions are drawn from."""
        return Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return one value per observation: shape (batch, obs_size) to (batch,)."""
        return self.critic(obs).squeeze(-1)
