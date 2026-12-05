import numpy as np

from mars_nav.replanner import Replanner
from mars_world import terrain as T


def make():
    r = Replanner()
    r.set_map(np.ones((T.N, T.N)))
    r.set_goal((100, 200))
    return r


def test_keeps_route_until_there_is_a_reason():
    r = make()
    assert r.step((100, 100))[0] == "new"
    assert r.step((100, 110))[0] == "keep"
    noise = 1 + 0.2 * np.random.default_rng(0).random((T.N, T.N))
    r.set_map(noise)
    assert r.step((100, 112))[0] == "keep"           # jitter is ignored
    wall = np.ones((T.N, T.N))
    wall[90:110, 150] = np.inf
    r.set_map(wall)
    status, route = r.step((100, 115))
    assert status == "new" and len(route) > 2        # goes round the wall
    assert r.step((100, 115))[0] == "keep"


def test_blocked_then_open_again():
    r = make()
    wall = np.ones((T.N, T.N))
    wall[:, 150] = np.inf
    r.set_map(wall)
    assert r.step((100, 100)) == ("blocked", None)
    r.set_map(np.ones((T.N, T.N)))
    assert r.step((100, 100))[0] == "new"


def test_goal_that_turns_out_forbidden_moves_a_little():
    r = make()
    m = np.ones((T.N, T.N))
    m[99:102, 199:202] = np.inf
    r.set_map(m)
    status, route = r.step((100, 100))
    assert status == "new" and np.hypot(route[-1][0] - 100, route[-1][1] - 200) <= 4


def test_already_at_goal():
    r = make()
    assert len(r.step((100, 200))[1]) == 2


def test_new_route_after_drifting_off():
    r = make()
    r.step((100, 100))
    assert r.step((101, 120))[0] == "keep"           # 25 cm off is normal
    assert r.step((106, 125))[0] == "new"            # 1.5 m is not
