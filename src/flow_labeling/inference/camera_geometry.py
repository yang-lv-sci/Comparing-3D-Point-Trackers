"""Validation shared by the native camera exporters and the CPU review reader."""
import numpy as np


def check_intrinsics(k):
    k = np.asarray(k, dtype=np.float64)
    if (k.shape[-2:] != (3, 3) or not np.isfinite(k).all()
            or not np.allclose(k[..., 2, :], [0, 0, 1], atol=1e-6, rtol=0)
            or not (k[..., [0, 1], [0, 1]] > 0).all() or not (np.linalg.det(k) > 0).all()):
        raise ValueError('invalid native camera intrinsics')


def check_poses(poses):
    poses = np.asarray(poses, dtype=np.float64)
    rotation = poses[..., :3, :3]
    # Allow rounding of native low-precision rotations, never fit or orthogonalize them.
    if (poses.shape[-2:] != (4, 4) or not np.isfinite(poses).all()
            or not np.allclose(poses[..., 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotation.swapaxes(-2, -1) @ rotation, np.eye(3), atol=2e-2, rtol=0)
            or not (np.linalg.det(rotation) > 0).all()):
        raise ValueError('invalid native camera poses')


def single_camera(value, size):
    """4RC returns one image matrix, optionally with an explicit singleton batch."""
    if value.shape == (1, size, size):
        return value[0]
    if value.shape != (size, size):
        raise ValueError('unexpected single-camera matrix shape')
    return value
