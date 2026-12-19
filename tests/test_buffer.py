import torch

from sabre.rl.buffer import compute_gae


def column(*values: float) -> torch.Tensor:
    """One environment: shape (n_steps, 1)."""
    return torch.tensor(values).unsqueeze(1)


def test_matches_the_hand_calculated_fall() -> None:
    # Next value 5.0 after the fall must be ignored.
    advantages = compute_gae(
        rewards=column(1.0, 1.0, 0.0),
        values=column(2.0, 1.5, 1.0),
        next_values=column(1.5, 1.0, 5.0),
        terminated=column(0.0, 0.0, 1.0),
        truncated=column(0.0, 0.0, 0.0),
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(advantages, column(0.0613, -0.4505, -1.0), atol=1e-4)


def test_running_out_of_time_keeps_the_future_value() -> None:
    advantages = compute_gae(
        rewards=column(1.0),
        values=column(2.0),
        next_values=column(3.0),
        terminated=column(0.0),
        truncated=column(1.0),
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(advantages, column(1.0 + 0.99 * 3.0 - 2.0))


def test_next_episode_does_not_leak_into_the_previous_one() -> None:
    advantages = compute_gae(
        rewards=column(1.0, 100.0),
        values=column(0.0, 0.0),
        next_values=column(0.0, 0.0),
        terminated=column(0.0, 0.0),
        truncated=column(1.0, 0.0),
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(advantages, column(1.0, 100.0))


def test_environments_are_independent() -> None:
    zeros = torch.zeros(2, 2)
    advantages = compute_gae(
        rewards=torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
        values=zeros,
        next_values=zeros,
        terminated=zeros,
        truncated=zeros,
        gamma=0.99,
        gae_lambda=0.95,
    )

    assert torch.allclose(advantages, torch.tensor([[0.99 * 0.95, 0.0], [1.0, 0.0]]))
