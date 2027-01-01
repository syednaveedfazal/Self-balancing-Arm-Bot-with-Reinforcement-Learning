"""PPO: improve the policy in small, safe steps."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from sabre.rl.networks import ActorCritic


@dataclass
class Batch:
    """Collected steps, flattened: every tensor has one row per step."""

    obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    targets: torch.Tensor

    def select(self, index: torch.Tensor) -> "Batch":
        """Return only the steps in `index`."""
        return Batch(
            self.obs[index],
            self.actions[index],
            self.log_probs[index],
            self.advantages[index],
            self.targets[index],
        )


def clipped_policy_loss(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    clip_range: float,
) -> torch.Tensor:
    """Return the actor's loss as one number; lower means a better policy.

    All inputs have shape (batch,). `old_log_prob` comes from the policy that collected the data.
    """
    ratio = torch.exp(new_log_prob - old_log_prob)
    clipped_ratio = torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
    loss = -torch.min(ratio * advantages, clipped_ratio * advantages)
    return loss.mean()


def total_loss(net: ActorCritic, batch: Batch, config: dict[str, Any]) -> torch.Tensor:
    """Return policy loss + value loss - entropy bonus as one number."""
    dist = net.distribution(batch.obs)
    new_log_probs = dist.log_prob(batch.actions).sum(-1)
    entropy = dist.entropy().sum(-1)
    values = net.value(batch.obs)

    policy_loss = clipped_policy_loss(
        new_log_probs,
        batch.log_probs,
        batch.advantages,
        config["clip_range"],
    )
    value_loss = (values - batch.targets).pow(2).mean()

    entropy_bonus = entropy.mean()
    return policy_loss + config["value_coef"] * value_loss - config["entropy_coef"] * entropy_bonus


def update(
    net: ActorCritic, optimizer: torch.optim.Optimizer, batch: Batch, config: dict[str, Any]
) -> None:
    """Train both networks on one batch, several times over, in shuffled minibatches."""
    for _ in range(config["epochs"]):
        for index in torch.randperm(len(batch.obs)).split(config["minibatch_size"]):
            minibatch = batch.select(index)
            advantages = minibatch.advantages
            minibatch.advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            optimizer.zero_grad()
            total_loss(net, minibatch, config).backward()
            nn.utils.clip_grad_norm_(net.parameters(), config["max_grad_norm"])
            optimizer.step()
