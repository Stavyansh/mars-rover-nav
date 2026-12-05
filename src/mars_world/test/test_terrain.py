import numpy as np

from mars_world import terrain as T


def test_same_seed_same_world():
    a, b = T.generate(3), T.generate(3)
    assert np.array_equal(a.height, b.height) and a.rocks == b.rocks
    assert not np.array_equal(a.height, T.generate(4).height)


def test_grid_convention():
    t = T.generate(7)
    row, col = 40, 200
    x, y = T.X_MIN + col * T.CELL, T.Y_MIN + row * T.CELL
    assert np.isclose(t.height_at(x, y)[0], t.height[row, col])


def test_landing_pad_is_safe():
    t = T.generate(7)
    X, Y = T.grid()
    pad = np.hypot(X - T.START[0], Y - T.START[1]) < 2.5
    assert t.slope_deg()[pad].max() < 1
    assert (t.label[pad] == T.SOIL).all()
    assert all(np.hypot(r.x - T.START[0], r.y - T.START[1]) >= 5 for r in t.rocks)


def test_world_has_every_terrain_type_and_steep_ground():
    t = T.generate(7)
    assert all((t.label == k).mean() > 0.1 for k in T.CLASS_NAMES)
    assert t.slope_deg().max() > 20


def test_random_looks_give_valid_world_files():
    import re
    from mars_world.generate import world_sdf
    t = T.generate(7)
    for seed in range(200):
        sdf = world_sdf(t, seed, look=T.random_look(np.random.default_rng(seed)))
        for tag in ("ambient", "diffuse", "background", "specular"):
            for m in re.findall(f"<{tag}>([-0-9. ]+)</{tag}>", sdf):
                assert all(0 <= float(v) <= 1 for v in m.split()), (seed, tag, m)
