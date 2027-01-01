"""Let the policy drive the robots and record what happens."""

from typing import Any

import numpy as np
import torch
from gymnasium.spaces import Box
from gymnasium.vector import AutoresetMode, VectorEnv

from sabre.rl.buffer import compute_gae
from sabre.rl.networks import ActorCritic
from sabre.rl.ppo import Batch


class Collector:
    """Runs several environments at once and remembers where each one stopped."""

    def __init__(self, envs: VectorEnv, seed: int) -> None:
        if envs.metadata.get("autoreset_mode") != AutoresetMode.SAME_STEP:
            raise ValueError("Collector needs environments with AutoresetMode.SAME_STEP")
        self.envs = envs
        self.obs = _to_tensor(envs.reset(seed=seed)[0])
        self.steps_alive = np.zeros(envs.num_envs, dtype=int)
        self.episode_lengths: list[int] = []

    @torch.no_grad()
    def collect(self, net: ActorCritic, config: dict[str, Any]) -> Batch:
        """Run `n_steps` in every environment and return the training batch."""
        n_steps, n_envs = config["n_steps"], self.envs.num_envs
        obs_space, action_space = self.envs.single_observation_space, self.envs.single_action_space
        assert isinstance(obs_space, Box) and isinstance(action_space, Box)

        obs = torch.zeros(n_steps, n_envs, *obs_space.shape)
        actions = torch.zeros(n_steps, n_envs, *action_space.shape)
        log_probs, values, next_values, rewards, terminated, truncated = torch.zeros(
            6, n_steps, n_envs
        )

        for t in range(n_steps):
            obs[t] = self.obs
            dist = net.distribution(self.obs)
            actions[t] = dist.sample()
            log_probs[t] = dist.log_prob(actions[t]).sum(-1)
            values[t] = net.value(self.obs)

            # The robot gets the limited action; the batch keeps the one that was sampled.
            next_obs, reward, fell, timed_out, info = self.envs.step(
                np.clip(actions[t].numpy(), action_space.low, action_space.high)
            )
            rewards[t] = _to_tensor(reward)
            terminated[t] = _to_tensor(fell)
            truncated[t] = _to_tensor(timed_out)
            next_values[t] = net.value(_to_tensor(_last_obs(next_obs, info, fell | timed_out)))

            self.obs = _to_tensor(next_obs)
            self._count_episodes(fell | timed_out)

        advantages = compute_gae(
            rewards,
            values,
            next_values,
            terminated,
            truncated,
            config["gamma"],
            config["gae_lambda"],
        )
        return Batch(
            obs.flatten(0, 1),
            actions.flatten(0, 1),
            log_probs.flatten(),
            advantages.flatten(),
            (advantages + values).flatten(),
        )

    def _count_episodes(self, done: np.ndarray) -> None:
        self.steps_alive += 1
        self.episode_lengths += self.steps_alive[done].tolist()
        self.steps_alive[done] = 0


def _to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float32)


def _last_obs(next_obs: np.ndarray, info: dict[str, Any], done: np.ndarray) -> np.ndarray:
    """Undo the automatic reset: where an episode ended, return its real last observation."""
    last_obs = next_obs.copy()
    for i in np.flatnonzero(done):
        last_obs[i] = info["final_obs"][i]
    return last_obs
