from pathlib import Path
from typing import Any

import gymnasium as gym
import pytest
import torch
from gymnasium.vector import AutoresetMode
from torch.utils.tensorboard import SummaryWriter

from sabre.rl import training
from sabre.rl.networks import ActorCritic
from sabre.utils.config import load_config

# Two rounds of 2 * 32 steps, so the test is quick.
SMALL = {"n_steps": 32, "total_steps": 128, "epochs": 2, "minibatch_size": 16}


def run(tmp_path: Path, **changes: Any) -> ActorCritic:
    config = load_config("configs/pendulum.yaml")["ppo"] | SMALL | changes
    envs = gym.make_vec(
        "InvertedPendulum-v5",
        num_envs=2,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
    )
    with SummaryWriter(tmp_path) as writer:
        return training.train(envs, config, seed=0, writer=writer)


def test_reports_after_every_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps: list[int] = []
    monkeypatch.setattr(training, "report", lambda writer, step, *rest: steps.append(step))
    run(tmp_path)

    assert steps == [64, 128]


def test_training_changes_actor_critic_and_exploration(tmp_path: Path) -> None:
    untrained = run(tmp_path, learning_rate=0.0).state_dict()
    trained = run(tmp_path).state_dict()

    assert all(not torch.equal(untrained[name], trained[name]) for name in untrained)


def test_same_seed_gives_the_same_policy(tmp_path: Path) -> None:
    first, second = run(tmp_path).state_dict(), run(tmp_path).state_dict()

    assert all(torch.equal(first[name], second[name]) for name in first)
