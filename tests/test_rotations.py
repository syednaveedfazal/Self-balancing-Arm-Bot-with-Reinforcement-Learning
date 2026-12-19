import numpy as np

from sabre.utils.rotations import pitch_from_quat


def test_upright_has_zero_pitch() -> None:
    upright = np.array([1.0, 0.0, 0.0, 0.0])

    assert np.isclose(pitch_from_quat(upright), 0.0)


def test_batch_gives_one_pitch_per_quaternion() -> None:
    batch = np.tile([1.0, 0.0, 0.0, 0.0], (8, 1))

    assert pitch_from_quat(batch).shape == (8,)


def lean(angle: float) -> np.ndarray:
    """Quaternion of a pure lean about the Y axis."""
    return np.array([np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0])


def test_leaning_forward_is_positive_and_back_is_negative() -> None:
    assert np.isclose(pitch_from_quat(lean(0.2)), 0.2)
    assert np.isclose(pitch_from_quat(lean(-0.21)), -0.21)


def test_batch_of_four_is_not_mixed_up() -> None:
    angles = np.array([-0.21, 0.0, 0.2, 1.0])
    batch = np.stack([lean(a) for a in angles])

    assert np.allclose(pitch_from_quat(batch), angles)


def test_pitch_does_not_depend_on_heading() -> None:
    # Turn by 1 rad about Z, then lean by 0.2 rad.
    w, _, y, _ = lean(0.2)
    c, s = np.cos(0.5), np.sin(0.5)
    turned = np.array([c * w, -s * y, c * y, s * w])

    assert np.isclose(pitch_from_quat(turned), 0.2)


def test_rounding_error_does_not_give_nan() -> None:
    assert not np.isnan(pitch_from_quat(lean(np.pi / 2) * (1 + 1e-12)))
