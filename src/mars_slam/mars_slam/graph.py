"""Pose graph: find the path that fits all measurements best. No ROS here.

Every keyframe is an unknown pose. Every measurement is a spring between two of them ("b was
0.4 m ahead of a") or on one of them ("down was this way"). The best path is the one where the
springs are the least stretched: least squares, solved by repeating a linear approximation.
A loop closure is one spring between now and long ago; the solver spreads the error over the loop.
"""
import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve

from . import se3


class Graph:
    def __init__(self, first):
        self.T = [first]                       # keyframe poses; number 0 is the fixed start
        self.between = []                      # (i, j, T_ij, whitening W)
        self.down = []                         # (i, up direction in the body frame, sigma)

    def add_pose(self, T):
        self.T.append(T)
        return len(self.T) - 1

    def add_between(self, i, j, T_ij, cov):
        self.between.append((i, j, T_ij, np.linalg.cholesky(np.linalg.inv(cov)).T))

    def add_up(self, i, up, sigma):
        self.down.append((i, up, sigma))

    @staticmethod
    def error(Ti, Tj, Z):
        E = se3.inv(Z) @ se3.inv(Ti) @ Tj
        return np.r_[E[:3, 3], se3.log(E[:3, :3])], E

    def cost(self):
        r, _ = self.linearise(self.T)
        return float(r @ r)

    def try_loop(self, i, j, T_ij, cov, limit=60.0):
        """Add a loop closure, unless it contradicts everything else.

        A true loop only uses up slack that the drift left: the total squared error then grows by
        about 6, one per number measured. A wrong one has to stretch many springs a lot.
        Returns (accepted, growth). Call it on an optimised graph."""
        before, old = self.cost(), self.T
        self.add_between(i, j, T_ij, cov)
        self.optimise()
        growth = self.cost() - before
        if growth > limit:
            self.T = old
            self.between.pop()
        return growth <= limit, growth

    def linearise(self, T):
        """All errors r and their derivative J as a sparse matrix."""
        rows, cols, vals, rs, n = [], [], [], [], 0

        def put(block, i):
            if i == 0:
                return                         # the start does not move
            r, c = np.indices(block.shape)
            rows.append((r + n).ravel()), cols.append((c + 6 * (i - 1)).ravel()), vals.append(block.ravel())
        for i, j, Z, W in self.between:
            e, E = self.error(T[i], T[j], Z)
            M, Rz = se3.inv(T[i]) @ T[j], Z[:3, :3]
            Jj, Ji = np.eye(6), np.zeros((6, 6))
            Jj[:3, :3] = E[:3, :3]
            Ji[:3, :3], Ji[:3, 3:], Ji[3:, 3:] = -Rz.T, Rz.T @ se3.skew(M[:3, 3]), -M[:3, :3].T
            e = W @ e
            put(W @ Ji, i), put(W @ Jj, j)
            rs.append(e)
            n += 6
        for i, up, sigma in self.down:
            u = T[i][2, :3]                    # R^T z: the map's up, seen from the body
            put(np.hstack([np.zeros((3, 3)), se3.skew(u)]) / sigma, i)
            rs.append((u - up) / sigma)
            n += 3
        J = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       (n, 6 * (len(T) - 1))).tocsc()
        return np.concatenate(rs), J

    def optimise(self, rounds=10):
        """Levenberg-Marquardt: take the step; if things got worse, take a smaller one."""
        if len(self.T) < 2 or not self.between:
            return
        damp, (r, J) = 1e-6, self.linearise(self.T)
        for _ in range(rounds):
            H = (J.T @ J).tocsc()
            d = spsolve(H + damp * eye(H.shape[0], format="csc") * H.diagonal().mean(), -(J.T @ r)).reshape(-1, 6)
            T = [self.T[0]] + [se3.nudge(a, b) for a, b in zip(self.T[1:], d)]
            r2, J2 = self.linearise(T)
            if r2 @ r2 < r @ r:
                done = r @ r - r2 @ r2 < 1e-5 * (r @ r) or abs(d).max() < 1e-5
                self.T, r, J, damp = T, r2, J2, damp / 10
                if done:
                    break
            else:
                damp = max(damp, 1e-8) * 100
                if damp > 1e3:
                    break
