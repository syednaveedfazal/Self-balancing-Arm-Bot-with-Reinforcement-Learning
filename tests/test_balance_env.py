from pathlib import Path

import numpy as np
import pytest

from sabre.sim.balance_env import BalanceEnv
from sabre.utils.config import load_config


@pytest.fixture
def env() -> BalanceEnv:
    return BalanceEnv(load_config("configs/balance.yaml")["env"])


def test_loads_sabre_with_two_wheel_and_two_arm_actuators(env: BalanceEnv) -> None:
    assert env.model.nu == 4


def test_data_starts_with_the_axle_one_wheel_radius_above_the_floor(env: BalanceEnv) -> None:
    assert np.allclose(env.data.qpos[:3], [0.0, 0.0, 0.0325])


def test_loads_from_any_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config("configs/balance.yaml")["env"]
    monkeypatch.chdir(tmp_path)

    assert BalanceEnv(config).model.nu == 4
