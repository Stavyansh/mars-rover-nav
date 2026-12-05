"""Small helpers for poses as 4x4 matrices. T_ab turns points in frame b into frame a."""
import numpy as np
from scipy.spatial.transform import Rotation


def make(R=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv(T):
    return make(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def exp(w):
    return Rotation.from_rotvec(w).as_matrix()


def log(R):
    return Rotation.from_matrix(R).as_rotvec()


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def angle(R):
    return float(np.linalg.norm(log(R)))


def nudge(T, d):
    """Move pose T by a small step d = (3 shift, 3 turn), both measured in the pose's own frame."""
    return make(T[:3, :3] @ exp(d[3:]), T[:3, 3] + T[:3, :3] @ d[:3])
