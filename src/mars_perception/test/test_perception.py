import numpy as np

from mars_nav import costmap
from mars_perception import camera as C
from mars_perception.mapping import TerrainMap, stereo_noise
from mars_world import terrain as T


def test_projection_hits_the_right_place():
    """Camera 2 m up looking straight down: the pixel right of centre is to the east."""
    dirs = C.rays(320, 240, 1.4)
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])          # right = east, forward = down
    p = C.to_map(np.full((240, 320), 2.0), dirs, R, np.array([5.0, 6.0, 2.0]))
    assert np.allclose(p[..., 2], 0)
    assert abs(p[120, 160] - [5, 6, 0]).max() < 0.02
    assert p[120, 300, 0] > 6 and p[10, 160, 1] > 6.5


def test_labels_find_rock_and_ground():
    label = np.full((T.N, T.N), T.SAND, np.uint8)
    pts = np.array([[[0, 0, 0.3], [2, 0, 0.0], [0, 0, 0.0]]], float)
    depth = np.array([[3.0, 3.0, np.inf]])
    got = C.true_labels(depth, pts, label, [[0, 0, 0.1, 0.3, 0.3, 0.2, 0]])
    assert got.tolist() == [[C.ROCK, C.SAND, C.SKY]]


def sweep(noise):
    """Look down at true terrain from many places with perfect labels."""
    t = T.generate(7)
    rng = np.random.default_rng(0)
    m, dirs = TerrainMap(), C.rays(320, 240, 1.4)
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    for x in range(-12, 13, 2):
        for y in range(-12, 13, 2):
            depth = np.full((240, 320), 4.0)
            for _ in range(6):                                    # solve ray against terrain
                p = C.to_map(depth, dirs, R, np.array([x, y, t.height_at(x, y)[0] + 4]))
                depth += p[..., 2] - t.height_at(p[..., 0].ravel(), p[..., 1].ravel()).reshape(depth.shape)
            lab = C.true_labels(depth, p, t.label, [])
            if noise:
                depth = stereo_noise(depth, rng)
                p = C.to_map(depth, dirs, R, np.array([x, y, t.height_at(x, y)[0] + 4]))
            m.add(lab, depth, p)
    return t, m


def test_map_matches_truth():
    for noise, tol in ((False, 0.02), (True, 0.03)):
        t, m = sweep(noise)
        k = m.known()
        inner = np.zeros_like(k)
        inner[90:167, 90:167] = True
        assert k[inner].all()
        assert (m.classes() == t.label)[inner].mean() > 0.97
        assert np.sqrt(np.nanmean((m.height() - t.height)[inner] ** 2)) < tol
        cm, _ = m.costmap()
        true = costmap.build(t.height, t.label, np.empty((0, 7)))
        assert (np.isfinite(cm.cost) == np.isfinite(true.cost))[inner].mean() > 0.95
