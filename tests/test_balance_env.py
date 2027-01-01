from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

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


def set_pitch(env: BalanceEnv, pitch: float) -> None:
    quat = [np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]
    env.data.joint("base_free").qpos[3:7] = quat


def test_observation_fits_the_observation_space(env: BalanceEnv) -> None:
    obs = env.observation()

    assert obs.shape == (4,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


def test_lean_is_measured_from_the_balance_pitch(env: BalanceEnv) -> None:
    set_pitch(env, -0.21)
    assert np.isclose(env.observation()[0], 0.0, atol=1e-6)

    set_pitch(env, 0.0)
    assert np.isclose(env.observation()[0], 0.21)


def test_lean_speed_is_the_rotation_about_y(env: BalanceEnv) -> None:
    env.data.joint("base_free").qvel[3:6] = [1.0, 0.5, 2.0]

    assert np.isclose(env.observation()[1], 0.5)


def test_forward_speed_comes_from_both_wheels(env: BalanceEnv) -> None:
    env.data.joint("wheel_left").qvel[0] = 10.0
    env.data.joint("wheel_right").qvel[0] = 10.0
    assert np.isclose(env.observation()[2], 0.325)

    env.data.joint("wheel_right").qvel[0] = -10.0  # turning on the spot
    assert np.isclose(env.observation()[2], 0.0)


def test_observation_includes_the_previous_action(env: BalanceEnv) -> None:
    env.previous_action = np.array([0.7], dtype=np.float32)

    assert np.isclose(env.observation()[3], 0.7)


def test_reset_starts_near_balance_with_a_different_lean_each_time(env: BalanceEnv) -> None:
    leans = [env.reset(seed=0)[0][0]] + [env.reset()[0][0] for _ in range(50)]

    assert np.abs(leans).max() <= 0.05 + 1e-6  # reset_lean_noise
    assert min(leans) < -0.02 and max(leans) > 0.02
    assert len(set(leans)) == 51


def test_reset_with_the_same_seed_gives_the_same_start(env: BalanceEnv) -> None:
    first, second, other = env.reset(seed=1)[0], env.reset(seed=1)[0], env.reset(seed=2)[0]

    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_reset_forgets_the_previous_episode(env: BalanceEnv) -> None:
    env.data.qvel[:] = 3.0
    env.data.ctrl[:] = 0.05
    env.data.qpos[0] = 2.0
    env.previous_action = np.array([0.7], dtype=np.float32)
    obs, info = env.reset()

    assert np.allclose(obs[1:], 0.0)
    assert np.allclose(env.data.qpos[:3], [0.0, 0.0, 0.0325])
    assert np.allclose(env.data.ctrl, 0.0)
    assert info == {}


def test_reset_updates_the_calculated_values(env: BalanceEnv) -> None:
    env.reset()

    assert np.isclose(env.data.body("base").xpos[2], 0.0325)


def test_step_applies_the_same_limited_torque_to_both_wheels(env: BalanceEnv) -> None:
    env.reset(seed=0)
    for action, torque in [(1.0, 0.06), (-0.5, -0.03), (5.0, 0.06)]:
        env.step(np.array([action], dtype=np.float32))

        assert np.allclose(env.data.ctrl, [torque, torque, 0.0, 0.0])


def test_step_simulates_ten_milliseconds(env: BalanceEnv) -> None:
    env.reset(seed=0)
    env.step(np.zeros(1, dtype=np.float32))

    assert np.isclose(env.data.time, 0.01)


def test_positive_action_drives_forward_and_is_remembered(env: BalanceEnv) -> None:
    env.reset(seed=0)
    obs, *_ = env.step(np.ones(1, dtype=np.float32))

    assert obs[2] > 0.0
    assert obs[3] == 1.0


def test_doing_nothing_ends_in_a_fall(env: BalanceEnv) -> None:
    obs, _ = env.reset(seed=0)
    terminated = truncated = False
    while not (terminated or truncated):
        assert abs(obs[0]) <= 0.3  # max_lean
        obs, _, terminated, truncated, _ = env.step(np.zeros(1, dtype=np.float32))

    assert abs(obs[0]) > 0.3
    assert terminated and not truncated


def test_running_out_of_time_is_not_a_fall() -> None:
    env = BalanceEnv(load_config("configs/balance.yaml")["env"] | {"episode_seconds": 0.05})
    for _ in range(2):  # the second episode must get its full time again
        env.reset(seed=0)
        ends = [env.step(np.zeros(1, dtype=np.float32))[2:4] for _ in range(5)]

        assert ends == [(False, False)] * 4 + [(False, True)]


@pytest.mark.filterwarnings("ignore")
def test_follows_the_gymnasium_rules(env: BalanceEnv) -> None:
    check_env(env, skip_render_check=True)
