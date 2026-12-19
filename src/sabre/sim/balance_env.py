"""Gymnasium environment: SABRE balances on two wheels."""

from typing import Any

import gymnasium as gym
import mujoco

from sabre.utils.config import REPO_ROOT


class BalanceEnv(gym.Env):
    """Balance task, version 1: both wheels get the same torque, the arm holds still."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Create the simulation from the `env` section of configs/balance.yaml."""
        self.config = config
        model_path = REPO_ROOT / config["model_path"]
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
