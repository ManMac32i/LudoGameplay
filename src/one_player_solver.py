"""
Part 1: exact solution of the one-player game for any number of horses.

Rules (same as 1_player_solver.py): a horse at 0 needs a six to enter on square 1, a
horse at p moves to p + d if p + d <= F, and a legal move must be played.
F = L + 5: L - 1 shared squares, 5 private squares, then home.

Every move increases the sum of the positions, so the state graph has no cycle
except "no legal move, stay". One backward pass therefore solves the Bellman
equation exactly, without value iteration:

    W(s) = 1 + 1/6 sum_d min_a W(s'(s, d, a)),   W(F,...,F) = 0

and if only k of the six rolls have a legal move,

    W(s) = (6 + sum_{playable d} min_a W(s'(s, d, a))) / k.

W is the expected number of rolls BEFORE the next roll is seen.
"""
import argparse
import time
from math import comb

import numpy as np
from numba import njit

LANE = 5


def binomials(n, k):
    """Table C[i, j], used to number the sorted positions."""
    return np.array([[comb(i, j) for j in range(k + 1)] for i in range(n + 1)], dtype=np.int64)


@njit(cache=True)
def rank(s, m, C):
    """Index of s[0] >= s[1] >= ... >= s[m-1] among all sorted tuples."""
    r = 0
    for i in range(m):
        r += C[s[i] + m - 1 - i, m - i]
    return r


@njit(cache=True)
def move(s, i, d, m, out):
    """Copy s to out, move horse i by d (or enter it) and keep out sorted."""
    new = 1 if s[i] == 0 else s[i] + d
    k = i
    for j in range(m):
        out[j] = s[j]
    while k > 0 and out[k - 1] < new:
        out[k] = out[k - 1]
        k -= 1
    out[k] = new


@njit(cache=True)
def legal(p, d, F):
    return d == 6 if p == 0 else p + d <= F


@njit(cache=True)
def next_tuple(s, m):
    """Next sorted tuple in the order of rank (increasing)."""
    i = m - 1
    while i > 0 and s[i] == s[i - 1]:
        s[i] = 0
        i -= 1
    s[i] += 1


@njit(cache=True)
def _solve(m, F, C, may_pass):
    n = C[F + m, m]
    W = np.zeros(n)
    policy = np.full((n, 6), -1, dtype=np.int8)
    S = np.zeros((n, m), dtype=np.int16)
    s = np.zeros(m, dtype=np.int64)
    for r in range(n):
        S[r] = s
        if r < n - 1:
            next_tuple(s, m)
    out = np.zeros(m, dtype=np.int64)
    best = np.zeros(6)
    # A move raises one coordinate of a sorted tuple, so its rank goes up:
    # decreasing rank is a valid backward order.
    for r in range(n - 2, -1, -1):
        s[:] = S[r]
        k = 0
        for d in range(1, 7):
            b = np.inf
            for i in range(m):
                if (i > 0 and s[i] == s[i - 1]) or not legal(s[i], d, F):
                    continue
                move(s, i, d, m, out)
                w = W[rank(out, m, C)]
                if w < b:
                    b = w
                    policy[r, d - 1] = i
            if b < np.inf:
                best[k] = b
                k += 1
        if may_pass:
            # Relaxed game: rolls may be refused. Accept the j best rolls.
            order = np.sort(best[:k])
            total, w = 6.0, np.inf
            for j in range(k):
                total += order[j]
                w = min(w, total / (j + 1))
            W[r] = w
            for d in range(1, 7):
                i = policy[r, d - 1]
                if i >= 0:
                    move(s, i, d, m, out)
                    if W[rank(out, m, C)] > w:
                        policy[r, d - 1] = -1
        else:
            W[r] = (6.0 + best[:k].sum()) / k
    return W, policy, S


def solve(m, L=52, may_pass=False):
    """Return W[rank], policy[rank, d-1] (index of the horse, -1 = pass), states."""
    F = L + LANE
    return _solve(m, F, binomials(F + m, m), may_pass)


RULES = ("enter > home > leader", "enter > home > last", "home > leader > enter", "random")


@njit(cache=True)
def _evaluate(m, F, C, S, rule):
    """Exact expected number of rolls of a fixed rule (index in RULES)."""
    W = np.zeros(len(S))
    out = np.zeros(m, dtype=np.int64)
    s = np.zeros(m, dtype=np.int64)
    for r in range(len(S) - 2, -1, -1):
        s[:] = S[r]
        k, total = 0, 6.0
        for d in range(1, 7):
            choice, key, mean, count = -1, -1, 0.0, 0
            for i in range(m):
                if not legal(s[i], d, F):
                    continue
                if rule == 3:
                    move(s, i, d, m, out)
                    mean += W[rank(out, m, C)]
                    count += 1
                    choice = i
                    continue
                p = s[i]
                v = p + 1 if rule != 1 else F - p
                if p == 0:
                    v = 1000 if rule < 2 else 0
                elif p + d == F:
                    v = 500
                if v > key:
                    key, choice = v, i
            if choice < 0:
                continue
            k += 1
            if rule == 3:
                total += mean / count
            else:
                move(s, choice, d, m, out)
                total += W[rank(out, m, C)]
        W[r] = total / k
    return W


def evaluate(m, L, rule):
    F = L + LANE
    C = binomials(F + m, m)
    n = C[F + m, m]
    S = np.zeros((n, m), dtype=np.int16)
    s = np.zeros(m, dtype=np.int64)
    for r in range(n):
        S[r] = s
        if r < n - 1:
            next_tuple(s, m)
    return _evaluate(m, F, C, S, RULES.index(rule))


@njit(cache=True)
def _check(m, F, C, W, S, tol):
    """
    Exhaustive check of the properties. Counts [cases, violations] for
    0: a six with a horse in base -> entering is optimal
    1: exact roll home (and no horse to enter) -> going home is optimal
    2: neither applies, at least two choices -> moving the leader is optimal
    3: advancing a horse by one square never increases W
    and the smallest advantage over the other moves for 0 and 1.
    """
    out = np.zeros(m, dtype=np.int64)
    s = np.zeros(m, dtype=np.int64)
    count = np.zeros((4, 2), dtype=np.int64)
    gap = np.full(2, np.inf)
    for r in range(len(S) - 1):
        s[:] = S[r]
        for i in range(m):
            if s[i] < F and (i == 0 or s[i] != s[i - 1]):
                move(s, i, 1, m, out)
                count[3, 0] += 1
                count[3, 1] += W[rank(out, m, C)] > W[r] + tol
        for d in range(1, 7):
            choices, special, kind, first = 0, np.inf, 2, np.inf
            other = np.inf
            for i in range(m):
                if (i > 0 and s[i] == s[i - 1]) or not legal(s[i], d, F):
                    continue
                move(s, i, d, m, out)
                w = W[rank(out, m, C)]
                choices += 1
                k = 0 if s[i] == 0 else (1 if s[i] + d == F else 2)
                if k < kind:
                    other = min(other, special)
                    kind, special = k, w
                elif kind == 2 and special == np.inf:
                    special = w  # leader: first legal horse in decreasing order
                else:
                    other = min(other, w)
            if choices < 2:
                continue
            count[kind, 0] += 1
            count[kind, 1] += special > other + tol
            if kind < 2:
                gap[kind] = min(gap[kind], other - special)
    return count, gap


def check_properties(m, L, W, S, tol=1e-9):
    F = L + LANE
    return _check(m, F, binomials(F + m, m), W, S, tol)


def value(W, state):
    m = len(state)
    F = next(F for F in range(1, 2000) if comb(F + m, m) == len(W))
    return W[rank(np.array(sorted(state, reverse=True)), m, binomials(F + m, m))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-m", "--horses", type=int, default=4)
    ap.add_argument("-L", "--track", type=int, default=52)
    a = ap.parse_args()
    t = time.time()
    W, policy, S = solve(a.horses, a.track)
    print(f"{a.horses} horses, L={a.track}: {len(W)} states, {time.time() - t:.2f}s")
    print(f"expected number of rolls from the start: {W[0]:.6f}")
    np.savez_compressed(f"results/one_player_m{a.horses}_L{a.track}.npz", W=W, policy=policy, states=S)
