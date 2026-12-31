"""Run with: python -m pytest tests"""
import importlib.util
import itertools
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import src.one_player_solver as one
import src.self_play as sp
import src.two_player_fast as two
from src.Game import Game


def exact_one_player(m, F, may_pass=False):
    """Independent recursion on tuples with exact fractions."""
    W = {}
    for s in sorted(itertools.combinations_with_replacement(range(F + 1), m), key=lambda s: -sum(s)):
        if s[0] == F:
            W[s] = Fraction(0)
            continue
        best = []
        for d in range(1, 7):
            v = [W[tuple(sorted(s[:i] + ((1 if p == 0 else p + d),) + s[i + 1:]))]
                 for i, p in enumerate(s) if (d == 6 if p == 0 else p + d <= F)]
            if v:
                best.append(min(v))
        best.sort()
        ks = range(1, len(best) + 1) if may_pass else [len(best)]
        W[s] = min((6 + sum(best[:k])) / k for k in ks)
    return W


@pytest.mark.parametrize("m,L", [(1, 52), (2, 12), (3, 8)])
@pytest.mark.parametrize("may_pass", [False, True])
def test_one_player_against_fractions(m, L, may_pass):
    W, _, S = one.solve(m, L, may_pass)
    ref = exact_one_player(m, L + 5, may_pass)
    assert len(W) == len(ref)
    for s, w in zip(S, W):
        assert abs(w - float(ref[tuple(sorted(map(int, s)))])) < 1e-9


def test_two_horse_solver():
    """Two horses, full board: same values as the exact solver, optimal policy."""
    import runpy
    g = runpy.run_path(os.path.join(ROOT, "src", "1_player_solver.py"))
    ref, _, S = one.solve(2, 52)
    for s, w in zip(S, ref):
        s = tuple(map(int, s))
        if w > 0:
            assert abs(-g["W"](s) - w) < 1e-8
            q = [g["W"](g["next_state"](*s, d)[g["policy"][s, d]]) for d in range(1, 7)]
            assert abs(-1 + sum(q) / 6 - g["W"](s)) < 1e-8


def test_one_horse_closed_form():
    W, _, _ = one.solve(1, 52)
    assert np.allclose(W[51:57], 6)  # six expected rolls from any of the last six squares


@pytest.mark.parametrize("m,L", [(2, 52), (3, 20), (4, 20)])
def test_theorems_with_passing(m, L):
    W, _, S = one.solve(m, L, may_pass=True)
    count, _ = one.check_properties(m, L, W, S)
    assert count[0, 0] > 0 and count[0, 1] == 0
    assert count[1, 0] > 0 and count[1, 1] == 0


def test_home_rule_fails_with_five_horses_and_forced_moves():
    """Exact counterexample: remaining distances 3,3,3,5,9 and a roll of 5."""
    W = exact_one_player(5, 13)
    at = lambda *rest: W[tuple(sorted(13 - r for r in rest))]
    assert at(3, 3, 3, 0, 9) > at(3, 3, 3, 5, 4)


def test_one_player_simulation():
    W, policy, _ = one.solve(2, 12)
    C = one.binomials(19, 2)

    def optimal(g, d, moves):
        s = sorted(g.pos[0], reverse=True)
        return g.pos[0].index(s[policy[one.rank(np.array(s), 2, C), d - 1]])

    g = Game(2, 1, 12, seed=1)
    rolls = []
    for _ in range(4000):
        g.run([optimal])
        rolls.append(g.rolls)
    assert abs(np.mean(rolls) - W[0]) < 4 * np.std(rolls) / 4000 ** 0.5


def load_original():
    spec = importlib.util.spec_from_file_location("orig", os.path.join(ROOT, "src", "2_player_solver.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_transitions_match_original_solver():
    orig, L = load_original(), 16
    sol = two.solve(2, L, 1e-3)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        own, opp = (sorted(map(int, rng.integers(0, L + 6, 2)), reverse=True) for _ in range(2))
        if own[1] == L + 5 or opp[1] == L + 5:
            continue
        d = int(rng.integers(1, 7))
        acts = orig.valid_actions((*own, *opp), d, L + 5)
        ref = set() if acts == ["PASS"] else {orig.make_step((*own, *opp), d, a, L) for a in acts}
        assert {x + y for x, y in sol.action_values(own, opp, d)} == ref


def test_two_player_bounds_and_simulation():
    sol = two.solve(2, 12, 1e-9, certified=True)
    assert sol.info["converged"]
    plain = two.solve(2, 12, 1e-10)
    assert np.abs(sol.V - plain.V).max() < 1e-8

    def optimal(g, d, moves):
        me, best = g.player, None
        for i in moves:
            h = Game(2, 2, 12)
            h.pos, h.player = [list(p) for p in g.pos], me
            h.play(d, i)
            v = 1.0 if h.winner == me else (1 if h.player == me else -1) * sol.value(
                h.pos[h.player], h.pos[1 - h.player])
            if best is None or v > best[0]:
                best = v, i
        return best[1]

    g, n = Game(2, 2, 12, seed=3), 1500
    x = np.array([1 if g.run([optimal] * 2) == 0 else -1 for _ in range(n)])
    assert abs(x.mean() - sol.V[0, 0]) < 4 / n ** 0.5


@pytest.mark.parametrize("P,m", [(2, 2), (4, 4)])
def test_self_play_rules_match_reference(P, m):
    """Random games: move_horse and next_player give the same boards as Game.py."""
    rng = np.random.default_rng(0)
    g = Game(m, P, 52)
    for _ in range(6000):
        d = int(rng.integers(1, 7))
        boards = np.array([g.pos[g.player:] + g.pos[:g.player]])   # row 0 rolls next
        dice = np.array([d])
        moves = [sp.move_horse(boards, dice, h) for h in range(m)]
        ref = g.legal_moves(d)
        assert [h for h in range(m) if moves[h][1][0]] == ref
        h = int(rng.choice(ref)) if ref else 0      # an illegal horse does not move
        g.play(d, h if ref else None)
        if g.winner is not None:
            assert (moves[h][0][0, 0] == sp.HOME).all()
            g.reset()
            continue
        after = sp.next_player(moves[h][0], dice)
        assert after[0].tolist() == g.pos[g.player:] + g.pos[:g.player]


def test_players_choose_legal_moves():
    rng = np.random.default_rng(1)
    boards, dice = rng.integers(0, 57, (2000, 4, 4)), rng.integers(1, 7, 2000)
    legal = np.stack([sp.move_horse(boards, dice, h)[1] for h in range(4)], 1).any(1)
    for player in (sp.random_player, sp.leader_player, sp.rules_player, sp.Network().player):
        after = sp.choose_and_move(player, boards, dice)
        assert ((after[:, 0] != boards[:, 0]).any(1) == legal).all()


def test_labels_know_the_winner():
    """One horse per player, all one step from home: whoever rolls a one wins."""
    net = sp.Network(4)
    boards = np.full((400, 4, 1), 56)
    np.random.seed(0)
    x, y, _, finished = sp.play_and_label(net, boards, rolls=1)
    np.random.seed(0)
    dice = np.random.randint(1, 7, 400)
    assert finished == (dice == 1).sum()
    assert (y[dice == 1] == [1, 0, 0, 0]).all()
    # nothing moved: the label is the later guess, with the rows put back in place
    guess = net.chances(np.full((1, 4, 1), 56))[0]
    assert np.allclose(y[dice == 6], guess) and np.allclose(y[dice == 2], np.roll(guess, 1))
