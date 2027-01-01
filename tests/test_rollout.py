from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.vector import AutoresetMode, SyncVectorEnv

from sabre.rl.networks import ActorCritic
from sabre.rl.rollout import Collector

CONFIG = {"n_steps": 7, "gamma": 0.5, "gae_lambda": 0.0}


class CountingEnv(gym.Env):
    """The observation counts the steps; every episode ends after 3."""

    observation_space = gym.spaces.Box(0.0, 10.0, (1,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def __init__(self, falls: bool) -> None:
        self.falls = falls
        self.count = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        super().reset(seed=seed)
        self.count = 0
        return np.array([0.0], np.float32), {}

    def step(self, action: np.ndarray) -> Any:
        assert self.action_space.contains(action), f"action outside the limits: {action}"
        self.count += 1
        ended = self.count == 3
        obs = np.array([self.count], np.float32)
        return obs, 1.0, ended and self.falls, ended and not self.falls, {}


class TenTimesObs(ActorCritic):
    """A critic with known answers: value = 10 * observation."""

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return 10.0 * obs[:, 0]


def make_collector(falls: bool, mode: AutoresetMode = AutoresetMode.SAME_STEP) -> Collector:
    envs = SyncVectorEnv([lambda: CountingEnv(falls)] * 2, autoreset_mode=mode)
    return Collector(envs, seed=0)


@pytest.fixture
def net() -> ActorCritic:
    torch.manual_seed(0)
    return TenTimesObs(obs_size=1, action_size=1, hidden_sizes=[8])


def test_batch_has_one_row_per_step_and_robot(net: ActorCritic) -> None:
    batch = make_collector(falls=True).collect(net, CONFIG)

    assert batch.obs.shape == (14, 1)
    assert batch.actions.shape == (14, 1)
    assert batch.log_probs.shape == batch.advantages.shape == batch.targets.shape == (14,)


def test_log_probs_belong_to_the_stored_actions(net: ActorCritic) -> None:
    batch = make_collector(falls=True).collect(net, CONFIG)
    expected = net.distribution(batch.obs).log_prob(batch.actions).sum(-1)

    assert torch.allclose(batch.log_probs, expected)


def test_actions_explore_and_are_stored_without_limits(net: ActorCritic) -> None:
    torch.nn.init.constant_(net.log_std, 1.0)
    batch = make_collector(falls=True).collect(net, CONFIG)

    assert batch.actions.unique().numel() == 14
    assert batch.actions.abs().max() > 1.0


@pytest.mark.parametrize(("falls", "last_advantage"), [(True, 1 - 20), (False, 1 + 0.5 * 30 - 20)])
def test_end_of_episode_uses_its_real_last_observation(
    net: ActorCritic, falls: bool, last_advantage: float
) -> None:
    batch = make_collector(falls).collect(net, CONFIG)
    advantages = batch.advantages.reshape(7, 2)[:, 0]

    # Observations 0, 1, 2, then a new episode starts.
    first, second = 1 + 0.5 * 10 - 0, 1 + 0.5 * 20 - 10
    assert advantages[:4].tolist() == pytest.approx([first, second, last_advantage, first])
    assert torch.allclose(batch.targets, batch.advantages + 10.0 * batch.obs[:, 0])


def test_next_collection_continues_the_same_episode(net: ActorCritic) -> None:
    collector = make_collector(falls=True)
    collector.collect(net, CONFIG)
    batch = collector.collect(net, CONFIG)

    assert batch.obs.reshape(7, 2)[:3, 0].tolist() == [1.0, 2.0, 0.0]
    assert collector.episode_lengths == [3] * 8


def test_rejects_environments_that_would_add_fake_steps() -> None:
    with pytest.raises(ValueError, match="SAME_STEP"):
        make_collector(falls=True, mode=AutoresetMode.NEXT_STEP)
