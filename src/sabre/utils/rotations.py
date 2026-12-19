"""Rotation helpers. Quaternions use MuJoCo's order (w, x, y, z)."""

import numpy as np


def pitch_from_quat(quat: np.ndarray) -> np.ndarray:
    """Return the pitch in rad (positive = leaning forward) of unit quaternions.

    Args:
        quat: Array of shape (..., 4), so one quaternion or a batch of them.

    Returns:
        Array of shape (...).
    """
    norm = np.sqrt(np.sum(quat**2, axis=-1, keepdims=True))
    q = quat / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinp = 2.0 * (w * y - z * x)
    sinp = np.maximum(-1.0, np.minimum(1.0, sinp))
    return np.arcsin(sinp)
