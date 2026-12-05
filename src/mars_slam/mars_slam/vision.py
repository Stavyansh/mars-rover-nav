"""How did the camera move between two frames? No ROS here.

1. Find corners in both images and describe each with 256 bits (ORB).
2. Pair the corners whose descriptions are alike. Some pairs are wrong.
3. RANSAC: guess a motion from a few pairs, count how many others agree, keep the best guess.
4. Refine the motion with all pairs that agree, using their depth too.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import se3

PIXEL_SIGMA = 1.0                  # px, how exactly a corner is found again
INV_DEPTH_SIGMA = 0.0033           # 1/m, the stereo error: constant in 1/depth
MAX_RANGE = 15.0                   # m, beyond this the depth is mostly noise
orb = cv2.ORB_create(1200, scaleFactor=1.2, nlevels=6, fastThreshold=3)      # low: sand in dim light has only faint marks


@dataclass
class Frame:
    uv: np.ndarray                 # [n, 2] pixels
    desc: np.ndarray               # [n, 32] bytes
    xyz: np.ndarray                # [n, 3] in the optical frame


@dataclass
class Motion:
    T: np.ndarray                  # pose of frame b in frame a
    cov: np.ndarray                # 6x6: shift, turn
    inliers: int
    matches: int


def look(grey, depth, K):
    """Corners with a known depth."""
    grey = cv2.GaussianBlur(grey, (0, 0), 1.0)         # single-pixel noise looks like corners
    kp, desc = orb.detectAndCompute(grey, None)
    if not kp:
        return Frame(np.zeros((0, 2)), np.zeros((0, 32), np.uint8), np.zeros((0, 3)))
    uv = np.array([k.pt for k in kp])
    c, r = np.round(uv).astype(int).T
    z = depth[r.clip(0, depth.shape[0] - 1), c.clip(0, depth.shape[1] - 1)]
    ok = np.isfinite(z) & (z > 0.3) & (z < MAX_RANGE)
    uv, z = uv[ok], z[ok]
    xyz = np.column_stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z, (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z])
    return Frame(uv, desc[ok], xyz)


def pair(a, b, K, guess=None, window=60.0):
    """Indices of corners in a and b that look alike. guess: rough T_ab, to ignore impossible pairs."""
    if len(a.uv) < 8 or len(b.uv) < 8:
        return np.zeros((0, 2), int)
    mask = None
    if guess is not None:
        p = project(se3.inv(guess), a.xyz, K)[0]
        mask = (((p[:, None] - b.uv[None])**2).sum(-1) < window**2).astype(np.uint8)
    # Number of differing bits. Two best partners in b for each corner of a, and the best one back.
    d, to_b = cv2.batchDistance(a.desc, b.desc, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=2, mask=mask)
    _, to_a = cv2.batchDistance(b.desc, a.desc, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=1,
                                mask=None if mask is None else np.ascontiguousarray(mask.T))
    first, i = to_b[:, 0], np.arange(len(d))
    # Alike, clearly more alike than the second best, and each other's favourite.
    good = (first >= 0) & (d[:, 0] < 64) & (d[:, 0] < 0.85 * d[:, 1]) & (to_a[first, 0] == i)
    return np.column_stack([i[good], first[good]])


def project(T, xyz, K):
    q = xyz @ T[:3, :3].T + T[:3, 3]
    z = np.maximum(q[:, 2], 0.05)
    return np.column_stack([K[0, 0] * q[:, 0] / z + K[0, 2], K[1, 1] * q[:, 1] / z + K[1, 2]]), q


def refine(a, b, m, T_ba, K, rounds=8):
    """Gauss-Newton on pixel and inverse-depth errors. Returns T_ba, its covariance, inlier mask."""
    X, uv, iz = a.xyz[m[:, 0]], b.uv[m[:, 1]], 1 / b.xyz[m[:, 1], 2]
    w = np.array([1 / PIXEL_SIGMA, 1 / PIXEL_SIGMA, 1 / (INV_DEPTH_SIGMA * 2**0.5)])
    for k in range(rounds):
        p, q = project(T_ba, X, K)
        z = np.maximum(q[:, 2], 0.05)
        r = np.column_stack([p - uv, 1 / z - iz]) * w
        e2 = (r**2).sum(1)
        # How a small move of q changes pixel and 1/depth; then how T_ba moves q.
        J = np.zeros((len(X), 3, 3))
        J[:, 0, 0], J[:, 0, 2] = K[0, 0] / z, -K[0, 0] * q[:, 0] / z**2
        J[:, 1, 1], J[:, 1, 2] = K[1, 1] / z, -K[1, 1] * q[:, 1] / z**2
        J[:, 2, 2] = -1 / z**2
        J *= w[:, None]
        M = np.zeros((len(X), 3, 6))
        M[:, :, :3] = T_ba[:3, :3]
        for i in range(3):                                  # R exp(w) X = R X + R (w x X)
            M[:, :, 3 + i] = np.cross(np.eye(3)[i], X) @ T_ba[:3, :3].T
        A = J @ M
        g = 1 / (1 + e2 / 6)                                # Cauchy: far-off pairs hardly count
        H = np.einsum("nki,nkj,n->ij", A, A, g)
        if k == rounds - 1:
            break
        T_ba = se3.nudge(T_ba, -np.linalg.solve(H + 1e-6 * np.eye(6), np.einsum("nki,nk,n->i", A, r, g)))
    return T_ba, np.linalg.inv(H + 1e-6 * np.eye(6)), e2 < 14       # 3 values: 99.7% of good pairs


def motion(a, b, K, guess=None, window=60.0, need=20):
    """Pose of b in a, or None when the images do not agree on one."""
    m = pair(a, b, K, guess, window)
    if len(m) < need:
        return None
    ok, rvec, t, inl = cv2.solvePnPRansac(
        a.xyz[m[:, 0]], b.uv[m[:, 1]], K, None, iterationsCount=200, reprojectionError=3.0,
        confidence=0.999, flags=cv2.SOLVEPNP_P3P)
    if not ok or inl is None or len(inl) < need:
        return None
    T, cov, good = refine(a, b, m[inl[:, 0]], se3.make(cv2.Rodrigues(rvec)[0], t[:, 0]), K)
    if good.sum() < need:
        return None
    # cov is for T_ba in frame a; T_ab = inverse. Same size, seen from the other end.
    R = T[:3, :3]
    Ad = np.zeros((6, 6))                                   # inverse(T exp(d)) = inverse(T) exp(-Ad d)
    Ad[:3, :3], Ad[3:, 3:], Ad[:3, 3:] = R, R, se3.skew(T[:3, 3]) @ R
    return Motion(se3.inv(T), Ad @ cov @ Ad.T, int(good.sum()), len(m))
