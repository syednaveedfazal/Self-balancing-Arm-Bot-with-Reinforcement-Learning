import math

import pytest
import torch

from sabre.rl.networks import ActorCritic
from sabre.rl.ppo import Batch, clipped_policy_loss, total_loss, update


def loss_and_gradient(ratio: float, advantage: float) -> tuple[float, float]:
    """Loss for one action whose probability changed by `ratio`, and its gradient."""
    new_log_prob = torch.tensor([math.log(ratio)], requires_grad=True)
    loss = clipped_policy_loss(
        new_log_prob, torch.zeros(1), torch.tensor([advantage]), clip_range=0.2
    )
    loss.backward()
    assert new_log_prob.grad is not None
    return loss.item(), new_log_prob.grad.item()


def test_unchanged_policy_gives_minus_the_mean_advantage() -> None:
    log_prob = torch.tensor([-1.0, -2.0, -0.5])
    loss = clipped_policy_loss(log_prob, log_prob, torch.tensor([1.0, 2.0, 6.0]), clip_range=0.2)

    assert loss.item() == pytest.approx(-3.0)


@pytest.mark.parametrize(
    ("ratio", "advantage", "expected_loss"),
    [(1.5, 1.0, -1.2), (0.5, -1.0, 0.8)],
)
def test_no_push_once_the_policy_moved_far_enough(
    ratio: float, advantage: float, expected_loss: float
) -> None:
    loss, gradient = loss_and_gradient(ratio, advantage)

    assert loss == pytest.approx(expected_loss)
    assert gradient == 0.0


@pytest.mark.parametrize(
    ("ratio", "advantage", "expected_loss"),
    [(0.5, 1.0, -0.5), (1.5, -1.0, 1.5)],
)
def test_moves_in_the_wrong_direction_are_still_corrected(
    ratio: float, advantage: float, expected_loss: float
) -> None:
    loss, gradient = loss_and_gradient(ratio, advantage)

    assert loss == pytest.approx(expected_loss)
    assert gradient != 0.0


LOSS_CONFIG = {"clip_range": 0.2, "value_coef": 0.5, "entropy_coef": 0.0}


def net_and_batch() -> tuple[ActorCritic, Batch]:
    """A batch where nothing is surprising: no advantage and a perfect critic."""
    torch.manual_seed(0)
    net = ActorCritic(obs_size=4, action_size=2, hidden_sizes=[16])
    obs = torch.randn(8, 4)
    with torch.no_grad():
        net.log_std.zero_()
        dist = net.distribution(obs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions).sum(-1)
        values = net.value(obs)
    return net, Batch(obs, actions, log_probs, torch.zeros(8), values)


def test_total_loss_is_zero_when_nothing_is_surprising() -> None:
    net, batch = net_and_batch()

    assert total_loss(net, batch, LOSS_CONFIG).item() == pytest.approx(0.0, abs=1e-6)


def test_policy_part_multiplies_the_probabilities_of_both_actions() -> None:
    net, batch = net_and_batch()
    batch.log_probs = batch.log_probs + math.log(2.0)  # so the ratio is 0.5 for every step
    batch.advantages = torch.ones(8)

    assert total_loss(net, batch, LOSS_CONFIG).item() == pytest.approx(-0.5, abs=1e-5)


def test_value_part_is_the_weighted_squared_error() -> None:
    net, batch = net_and_batch()
    batch.targets = batch.targets + 2.0

    assert total_loss(net, batch, LOSS_CONFIG).item() == pytest.approx(0.5 * 2.0**2, abs=1e-5)


def test_entropy_part_rewards_exploration() -> None:
    net, batch = net_and_batch()
    entropy_of_two_actions = math.log(2 * math.pi * math.e)  # both have std 1

    loss = total_loss(net, batch, LOSS_CONFIG | {"entropy_coef": 0.1})

    assert loss.item() == pytest.approx(-0.1 * entropy_of_two_actions, abs=1e-5)


def test_update_learns_the_best_action() -> None:
    # One-step task: the reward is highest for action 0.5.
    torch.manual_seed(0)
    net = ActorCritic(obs_size=1, action_size=1, hidden_sizes=[16])
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    config = LOSS_CONFIG | {"epochs": 10, "minibatch_size": 64, "max_grad_norm": 0.5}
    obs = torch.ones(256, 1)

    for _ in range(30):
        with torch.no_grad():
            dist = net.distribution(obs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(-1)
            rewards = -((actions.squeeze(-1) - 0.5) ** 2)
            advantages = rewards - net.value(obs)
        update(net, optimizer, Batch(obs, actions, log_probs, advantages, rewards), config)

    assert net.actor(torch.ones(1, 1)).item() == pytest.approx(0.5, abs=0.1)
