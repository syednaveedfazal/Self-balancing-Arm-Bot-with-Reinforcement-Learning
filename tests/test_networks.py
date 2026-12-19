import pytest
import torch

from sabre.rl.networks import ActorCritic

OBS_SIZE = 4
ACTION_SIZE = 2  # not 1, so mixed-up sizes show
BATCH = 8


@pytest.fixture
def net() -> ActorCritic:
    torch.manual_seed(0)
    return ActorCritic(OBS_SIZE, ACTION_SIZE, hidden_sizes=[64, 64])


def test_actor_gives_one_mean_and_std_per_action(net: ActorCritic) -> None:
    dist = net.distribution(torch.zeros(BATCH, OBS_SIZE))

    assert dist.mean.shape == (BATCH, ACTION_SIZE)
    assert dist.stddev.shape == (BATCH, ACTION_SIZE)
    assert (dist.stddev > 0).all()


def test_actor_network_has_one_output_per_action(net: ActorCritic) -> None:
    # Normal() silently copies a single mean to every action, so check the network itself.
    assert net.actor(torch.zeros(BATCH, OBS_SIZE)).shape == (BATCH, ACTION_SIZE)


def test_critic_gives_one_value_per_observation(net: ActorCritic) -> None:
    assert net.value(torch.zeros(BATCH, OBS_SIZE)).shape == (BATCH,)


def test_exploration_is_trainable(net: ActorCritic) -> None:
    assert net.log_std.shape == (ACTION_SIZE,)
    assert "log_std" in dict(net.named_parameters())


def test_critic_loss_does_not_change_the_actor(net: ActorCritic) -> None:
    net.value(torch.ones(BATCH, OBS_SIZE)).sum().backward()

    assert all(p.grad is None for p in net.actor.parameters())
    assert any(p.grad is not None for p in net.critic.parameters())
