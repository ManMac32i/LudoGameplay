"""
Part 2: fast solver for the two-player game with m horses per player.

Same rules as src/2_player_solver.py. V[i, j] is the value (+1 win, -1 loss) for the
player about to roll, before the roll is seen; i is the rank of their own sorted
positions, j the rank of the opponent's. By symmetry one table serves both players.

    V(x, y) = 1/6 sum_d max_a q(d, x', y')
    q = 1            if x' is the winning position
    q = V(x', y')    if d = 6   (extra roll, same player)
    q = -V(y', x')   if d < 6   (the opponent rolls next)

Differences with 2_player_solver.py: no discount (the game ends with probability
one under any strategies, see the report), any number of horses, compiled code,
the policy is returned, and `certified=True` iterates a lower and an upper bound
together so that max(upper - lower) bounds the true error.
"""
import argparse
import time

import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

from src.one_player_solver import LANE, binomials, legal, move, next_tuple, rank


def safe_squares(L):
    """Four entry squares and four stars, scaled from L = 52 (1, 9, 14, 22, ...)."""
    Q = L // 4
    offset = round(8 * Q / 13)
    return sorted({k * Q + 1 for k in range(4)} | {k * Q + 1 + offset for k in range(4)})


@njit(cache=True)
def _tables(m, L, F, C, safe):
    n = C[F + m, m]
    S = np.zeros((n, m), dtype=np.int16)
    s = np.zeros(m, dtype=np.int64)
    for r in range(n):
        S[r] = s
        if r < n - 1:
            next_tuple(s, m)
    nxt = np.full((n, 6, m), -1, dtype=np.int32)   # own rank after moving horse k
    land = np.zeros((n, 6, m), dtype=np.int16)     # capture square, 0 = none possible
    cap = np.zeros((n, L), dtype=np.int32)         # own rank after a capture on a square
    out = np.zeros(m, dtype=np.int64)
    for r in range(n):
        s[:] = S[r]
        for d in range(1, 7):
            c = 0
            for i in range(m):
                if (i > 0 and s[i] == s[i - 1]) or not legal(s[i], d, F):
                    continue
                move(s, i, d, m, out)
                new = 1 if s[i] == 0 else s[i] + d
                nxt[r, d - 1, c] = rank(out, m, C)
                if new <= L - 1 and not safe[new]:
                    land[r, d - 1, c] = new
                c += 1
        cap[r, :] = r
        for sq in range(1, L):
            # sq is in the coordinates of the player who captures
            mine = (sq - 1 + L // 2) % L + 1
            if mine > L - 1:
                continue
            k = 0
            for i in range(m):
                if s[i] != mine:
                    out[k] = s[i]
                    k += 1
            if k < m:
                out[k:] = 0
                cap[r, sq] = rank(out, m, C)
    return S, nxt, land, cap


@njit(cache=True)
def _backup(i, j, Vsame, Vopp, nxt, land, cap, m, win):
    total = 0.0
    for d in range(6):
        best = -2.0
        for c in range(m):
            i2 = nxt[i, d, c]
            if i2 < 0:
                break
            if i2 == win:
                q = 1.0
            else:
                j2 = cap[j, land[i, d, c]]
                q = Vsame[i2, j2] if d == 5 else -Vopp[j2, i2]
            if q > best:
                best = q
        if best == -2.0:  # no legal move
            best = Vsame[i, j] if d == 5 else -Vopp[j, i]
        total += best
    return total / 6.0


@njit(parallel=True, cache=True)
def _sweep(V, U, two, nxt, land, cap, m, threads):
    """One in-place sweep. V: lower bound (or the value), U: upper bound if two."""
    n = V.shape[0]
    win = n - 1
    delta = np.zeros(threads)
    for t in prange(threads):
        worst = 0.0
        for j in range(win - 1 - t, -1, -threads):
            for i in range(win - 1, -1, -1):
                v = _backup(i, j, V, U, nxt, land, cap, m, win)
                worst = max(worst, abs(v - V[i, j]))
                V[i, j] = v
                if two:
                    u = _backup(i, j, U, V, nxt, land, cap, m, win)
                    worst = max(worst, abs(u - U[i, j]))
                    U[i, j] = u
        delta[t] = worst
    return delta.max()


@njit(parallel=True, cache=True)
def _max_gap(V, U):
    g = np.zeros(V.shape[0])
    for i in prange(V.shape[0]):
        g[i] = np.max(np.abs(U[i] - V[i]))
    return g.max()


class Solution:
    """Value table with the lookups needed to read the policy."""

    def __init__(self, m, L, V, tables, info):
        self.m, self.L, self.F, self.V, self.info = m, L, L + LANE, V, info
        self.S, self.nxt, self.land, self.cap = tables
        self.C = binomials(self.F + m, m)

    def index(self, positions):
        return rank(np.array(sorted(positions, reverse=True)), self.m, self.C)

    def value(self, own, opp):
        return float(self.V[self.index(own), self.index(opp)])

    def action_values(self, own, opp, d):
        """{(own', opp'): value for the mover} over the legal moves of roll d."""
        i, j = self.index(own), self.index(opp)
        res = {}
        for c in range(self.m):
            i2 = self.nxt[i, d - 1, c]
            if i2 < 0:
                break
            j2 = self.cap[j, self.land[i, d - 1, c]]
            q = 1.0 if i2 == len(self.V) - 1 else (self.V[i2, j2] if d == 6 else -self.V[j2, i2])
            res[tuple(map(int, self.S[i2])), tuple(map(int, self.S[j2]))] = float(q)
        return res


def solve(m, L, eps=1e-6, certified=False, max_sweeps=1000, dtype=np.float64, verbose=False):
    if L % 4 or L < 8:
        raise ValueError("L must be a multiple of 4 and at least 8")
    t0 = time.time()
    F = L + LANE
    C = binomials(F + m, m)
    safe = np.zeros(L + 1, dtype=np.bool_)
    safe[safe_squares(L)] = True
    tables = _tables(m, L, F, C, safe)
    n = len(tables[0])
    V = np.zeros((n, n), dtype=dtype)
    if certified:
        V[:] = -1
        U = np.ones((n, n), dtype=dtype)
    else:
        U = V
    for A in (V, U):
        A[:, -1] = -1
        A[-1, :] = 1
    threads = get_num_threads()
    history = []
    for sweep in range(1, max_sweeps + 1):
        delta = _sweep(V, U, certified, *tables[1:], m, threads)
        err = _max_gap(V, U) if certified else delta
        history.append((sweep, float(err), float(V[0, 0]), float(U[0, 0])))
        if verbose:
            print(f"sweep {sweep}: {'gap' if certified else 'delta'} {err:.2e}  "
                  f"V0 {V[0, 0]:+.6f}  {time.time() - t0:.1f}s", flush=True)
        if err < eps:
            break
    info = dict(states=n * n, sweeps=sweep, error=float(err), converged=bool(err < eps),
                seconds=time.time() - t0, history=history, certified=certified)
    if certified:
        V = (V + U) / 2
    return Solution(m, L, V, tables, info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-m", "--horses", type=int, default=2)
    ap.add_argument("-L", "--track", type=int, default=52)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--certified", action="store_true", help="iterate lower and upper bounds")
    ap.add_argument("--float32", action="store_true", help="halve the memory")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="save the value table in results/")
    a = ap.parse_args()
    if a.threads:
        set_num_threads(a.threads)
    sol = solve(a.horses, a.track, a.eps, a.certified, dtype=np.float32 if a.float32 else np.float64,
                verbose=True)
    print(f"m={a.horses} L={a.track}: {sol.info['states']} states, {sol.info['sweeps']} sweeps, "
          f"{sol.info['seconds']:.1f}s, converged={sol.info['converged']}")
    print(f"value for the first player to roll: {sol.V[0, 0]:+.6f}, "
          f"win probability {(1 + sol.V[0, 0]) / 2:.4f}")
    if a.save:
        np.save(f"results/two_player_m{a.horses}_L{a.track}.npy", sol.V)
