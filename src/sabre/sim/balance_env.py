"""Gymnasium environment: SABRE balances on two wheels."""

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from sabre.utils.config import REPO_ROOT
from sabre.utils.rotations import pitch_from_quat


class BalanceEnv(gym.Env):
    """Balance task, version 1: both wheels get the same torque, the arm holds still."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Create the simulation from the `env` section of configs/balance.yaml."""
        self.config = config
        model_path = REPO_ROOT / config["model_path"]
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.previous_action = np.zeros(1, dtype=np.float32)
        self.steps = 0
        self.max_steps = round(
            config["episode_seconds"] / (config["frame_skip"] * self.model.opt.timestep)
        )

        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (4,), np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode close to the balance pitch, with a small random lean."""
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        noise = self.config["reset_lean_noise"]
        start_pitch = self.config["balance_pitch"] + self.np_random.uniform(-noise, noise)
        self.data.joint("base_free").qpos[3:7] = [
            np.cos(start_pitch / 2),
            0,
            np.sin(start_pitch / 2),
            0,
        ]
        self.previous_action.fill(0)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self.observation(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(action, self.action_space.low, self.action_space.high)
        torque = action[0] * self.config["torque_limit"]
        self.data.actuator("wheel_left").ctrl[0] = torque
        self.data.actuator("wheel_right").ctrl[0] = torque

        for _ in range(self.config["frame_skip"]):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        self.previous_action = action
        obs = self.observation()
        terminated = bool(abs(obs[0]) > self.config["max_lean"])
        truncated = self.steps >= self.max_steps
        return obs, self.reward(obs, action), terminated, truncated, {}

    def reward(self, obs: np.ndarray, action: np.ndarray) -> float:
        """Score one step. For now: one point for every step SABRE stays up."""
        return float(self.config["reward"]["alive"])

    def observation(self) -> np.ndarray:
        """Return [lean, lean speed, forward speed, previous action] in SI units."""
        base = self.data.joint("base_free")
        lean = pitch_from_quat(base.qpos[3:7]) - self.config["balance_pitch"]
        left = self.data.joint("wheel_left").qvel[0]
        right = self.data.joint("wheel_right").qvel[0]
        forward_speed = self.model.geom("wheel_left").size[0] * (left + right) / 2
        return np.array(
            [lean, base.qvel[4], forward_speed, self.previous_action[0]], dtype=np.float32
        )
