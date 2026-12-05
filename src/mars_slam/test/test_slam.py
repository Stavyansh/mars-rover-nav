import numpy as np
from scipy.spatial.transform import Rotation

from mars_slam import inertial, se3, vision as V
from mars_slam.graph import Graph

K = np.array([[380.0, 0, 320], [0, 380, 240], [0, 0, 1]])


def random_pose(rng, shift, turn):
    return se3.make(se3.exp(rng.normal(0, turn, 3)), rng.normal(0, shift, 3))


def test_graph_derivatives():
    rng = np.random.default_rng(0)
    g = Graph(random_pose(rng, 1, 0.5))
    for _ in range(2):
        g.add_pose(g.T[-1] @ random_pose(rng, 1, 0.5))
    A = rng.normal(size=(6, 6))
    g.add_between(0, 1, se3.inv(g.T[0]) @ g.T[1] @ random_pose(rng, 1e-5, 1e-5), A @ A.T + np.eye(6))
    g.add_between(1, 2, se3.inv(g.T[1]) @ g.T[2] @ random_pose(rng, 1e-5, 1e-5), A @ A.T + np.eye(6))
    g.add_up(2, np.array([0, 0.6, 0.8]), 0.1)
    r, J = g.linearise(g.T)
    for k in range(12):
        d = np.zeros((2, 6))
        d.flat[k] = 1e-6
        r2, _ = g.linearise([g.T[0]] + [se3.nudge(a, b) for a, b in zip(g.T[1:], d)])
        assert np.allclose((r2 - r) / 1e-6, J.toarray()[:, k], atol=1e-3)


def test_loop_closure_spreads_the_error():
    """A square drive whose every step is measured half a degree too wide; then the start is recognised."""
    step = se3.make(se3.exp([0, 0, np.pi / 20]), [1, 0, 0])
    wrong = se3.make(se3.exp([0, 0, np.pi / 20 + np.radians(0.5)]), [1.01, 0, 0])
    true, g = [np.eye(4)], Graph(np.eye(4))
    cov = np.diag([0.02, 0.02, 0.02, 0.01, 0.01, 0.01])**2
    for i in range(40):
        true.append(true[-1] @ step)
        g.add_between(i, g.add_pose(g.T[-1] @ wrong), wrong, cov)

    def worst():
        return max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(true, g.T))
    before = worst()
    assert g.try_loop(0, 40, se3.inv(true[0]) @ true[40], cov / 100)[0]
    assert before > 1.0 and worst() < 0.25 * before


def test_one_wrong_loop_does_not_bend_the_path():
    g, cov = Graph(np.eye(4)), np.diag([0.01] * 6)**2
    step = se3.make(np.eye(3), [1, 0, 0])
    for i in range(20):
        g.add_between(i, g.add_pose(g.T[-1] @ step), step, cov)
    assert not g.try_loop(0, 20, se3.make(np.eye(3), [2, 0, 0]), cov)[0]       # truth: 20 m
    assert np.allclose(g.T[20][:3, 3], [20, 0, 0]) and len(g.between) == 20


def scene(rng, n=300, bad=0.3):
    """Two views of the same points, with a third of the pairs wrong."""
    T_ab = se3.make(se3.exp([0.02, -0.15, 0.03]), [0.1, 0.02, 0.4])
    X = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-1, 1, n), rng.uniform(2, 9, n)])
    Y = (X - T_ab[:3, 3]) @ T_ab[:3, :3]
    desc = rng.integers(0, 256, (n, 32), np.uint8)

    def view(P, order):
        uv = P[:, :2] / P[:, 2:] * K[0, 0] + K[:2, 2] + rng.normal(0, 0.7, (n, 2))
        z = P[:, 2] + rng.normal(0, 1, n) * V.INV_DEPTH_SIGMA * P[:, 2]**2
        return V.Frame(uv, desc[order], np.column_stack([(uv - K[:2, 2]) / K[0, 0] * z[:, None], z]))
    order = np.arange(n)
    k = int(bad * n)
    order[:k] = np.roll(order[:k], 1)
    return view(X, np.arange(n)), view(Y, order), T_ab


def test_motion_with_wrong_pairs():
    ratio = []
    for s in range(10):
        a, b, T = scene(np.random.default_rng(s))
        m = V.motion(a, b, K)
        E = se3.inv(T) @ m.T
        e = np.r_[E[:3, 3], se3.log(E[:3, :3])]
        assert np.linalg.norm(e[:3]) < 0.02 and np.degrees(np.linalg.norm(e[3:])) < 0.3
        ratio.append(e @ np.linalg.solve(m.cov, e) / 6)
    assert 0.2 < np.mean(ratio) < 3                    # it knows how wrong it is


def test_nothing_in_common_gives_no_motion():
    a, _, _ = scene(np.random.default_rng(0))
    b, _, _ = scene(np.random.default_rng(1))
    assert V.motion(a, b, K) is None


def test_attitude_keeps_level_and_finds_the_gyro_bias():
    rng = np.random.default_rng(3)
    imu, att = inertial.NoisyImu(rng), inertial.Attitude(yaw=0.7)
    R = Rotation.from_euler("ZYX", [0.7, 0.2, -0.1]).as_matrix()
    for k in range(20000):                             # 200 s
        w = np.zeros(3) if k < 400 else np.array([0.1 * np.sin(k / 150), 0.1 * np.cos(k / 200), 0.1])
        att.add(k * 0.01, *imu(w, R.T @ [0, 0, 3.71]))
        R = R @ se3.exp(w * 0.01)
    tilt = np.degrees(np.arccos(np.clip(att.R[2] @ R[2], -1, 1)))
    assert tilt < 1.0
    assert np.degrees(se3.angle(att.R.T @ R)) < 4.0
