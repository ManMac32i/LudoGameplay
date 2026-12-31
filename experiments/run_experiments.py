"""
Reproduce the numbers and figures of the report.

    python experiments/run_experiments.py one        # part 1, under a minute
    python experiments/run_experiments.py two        # part 2, a few minutes, 2 GB
    python experiments/run_experiments.py rl         # part 3, needs the trained nets
    python experiments/run_experiments.py figures tables   # redo from results/

The very large two-player boards of the report are separate commands, see README.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "report", "figures")


def dump(name, obj):
    with open(os.path.join(RES, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1)


def load(name):
    with open(os.path.join(RES, name + ".json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ part 1
def part_one():
    import src.one_player_solver as one
    one.solve(1, 8)  # compile
    rows, checks = [], []
    for m in (1, 2, 3, 4):
        for L in (12, 20, 28, 36, 44, 52):
            t = time.time()
            W, _, S = one.solve(m, L)
            sec = time.time() - t
            Wp, _, _ = one.solve(m, L, may_pass=True)
            row = dict(m=m, L=L, states=len(W), seconds=sec, W0=W[0], W0_may_pass=Wp[0])
            for rule in one.RULES:
                row[rule] = one.evaluate(m, L, rule)[0]
            rows.append(row)
            count, gap = one.check_properties(m, L, W, S)
            checks.append(dict(m=m, L=L, count=count.tolist(),
                               gap=[None if np.isinf(g) else g for g in gap]))
    for m, L in ((5, 8), (5, 20), (5, 52)):
        W, _, S = one.solve(m, L)
        count, gap = one.check_properties(m, L, W, S)
        checks.append(dict(m=m, L=L, count=count.tolist(), gap=gap.tolist()))
    dump("one_player", dict(rows=rows, checks=checks))

    # two horses, full board: which horse to move, and by how much
    W, _, S = one.solve(2, 52)
    C = one.binomials(59, 2)
    at = lambda a, b: W[one.rank(np.array(sorted((a, b), reverse=True)), 2, C)]
    grid = {d: [[at(a, b + d) - at(a + d, b) if 0 < b < a and a + d < 57 else None
                 for b in range(57)] for a in range(57)] for d in (2, 5)}
    dump("one_player_leader_map", grid)
    for r in rows:
        print(r)


# ------------------------------------------------------------------ part 2
POSITIONS = [
    ("six: enter or run", (7, 0), (30, 0), 6),
    ("capture the far horse", (20, 10), (41, 0), 5),
    ("capture or go home", (52, 10), (41, 20), 5),
    ("leave a safe square?", (40, 9), (30, 0), 3),
    ("run to a safe square", (30, 12), (50, 0), 2),
    ("home or bring up the last horse", (52, 30), (8, 0), 5),
]


def part_two():
    import src.two_player_fast as two
    two.solve(1, 8)
    rows = []
    for m, Ls in ((1, (12, 20, 36, 52)), (2, (12, 20, 28, 36, 44, 52)), (3, (12, 16, 20))):
        for L in Ls:
            big = m == 3 and L == 20
            sol = two.solve(m, L, 1e-6, certified=not big)
            rows.append(dict(m=m, L=L, V0=float(sol.V[0, 0]),
                             **{k: v for k, v in sol.info.items() if k != "history"}))
            print(rows[-1], flush=True)
            if (m, L) == (2, 52):
                hist = sol.info["history"]
                V52 = sol
    dump("two_player", dict(rows=rows, history=hist))
    np.save(os.path.join(RES, "two_player_m2_L52.npy"), V52.V)
    out = []
    for name, own, opp, d in POSITIONS:
        q = V52.action_values(own, opp, d)
        out.append(dict(name=name, own=own, opp=opp, roll=d,
                        moves=[dict(own=a, opp=b, win=(1 + v) / 2) for (a, b), v in q.items()]))
        print(out[-1])
    # how often the optimal move agrees with simple priorities, over all positions
    dump("two_player_positions", out)
    dump("two_player_statistics", strategy_statistics(V52))


def strategy_statistics(sol):
    """Over all states and rolls with a real choice: is an available capture /
    home move / entry / leader move optimal?"""
    import numba

    @numba.njit
    def run(V, S, nxt, land, cap, F):
        n = len(S)
        res = np.zeros((4, 2), dtype=np.int64)
        for i in range(n - 1):
            for d in range(6):
                if nxt[i, d, 1] < 0:
                    continue
                a, b = S[i, 0], S[i, 1]
                for j in range(n - 1):
                    q = np.zeros(2)
                    took = np.zeros(2, dtype=np.bool_)
                    for c in range(2):
                        j2 = cap[j, land[i, d, c]]
                        took[c] = j2 != j
                        i2 = nxt[i, d, c]
                        q[c] = 1.0 if i2 == n - 1 else (V[i2, j2] if d == 5 else -V[j2, i2])
                    if abs(q[0] - q[1]) < 1e-6:
                        continue
                    best = 0 if q[0] > q[1] else 1
                    if took[0] != took[1]:
                        k, move = 0, (0 if took[0] else 1)
                    elif a + d + 1 == F:
                        k, move = 1, 0
                    elif b == 0:
                        k, move = 2, 1
                    else:
                        k, move = 3, 0
                    res[k, 0] += 1
                    res[k, 1] += best == move
        return res

    r = run(sol.V, sol.S, sol.nxt, sol.land, sol.cap, sol.F)
    stats = {k: dict(cases=int(a), optimal=int(b), share=b / a) for k, (a, b) in
             zip(("capture", "home (no capture)", "enter (no capture)", "leader (otherwise)"), r)}
    print(stats)
    return stats


# ------------------------------------------------------------------ part 3
def dp_player(sol):
    """The exact two-player policy as a player for self_play: score 1 for the best horse."""
    def player(boards, dice, after, legal):
        scores = np.zeros((len(boards), sol.m))
        won = len(sol.V) - 1
        for h in range(sol.m):
            own = ranks(sol, after[h][:, 0])
            opp = ranks(sol, after[h][:, 1])
            value = np.where(dice == 6, sol.V[own, opp], -sol.V[opp, own])
            scores[:, h] = np.where(own == won, 1, value)
        return scores
    return player


def ranks(sol, positions):
    """Row of the value table for each set of positions."""
    p = -np.sort(-positions, axis=1)
    k = np.arange(sol.m)
    return sol.C[p + sol.m - 1 - k, sol.m - k].sum(1)


def wilson(p, n, z=1.96):
    """95 % confidence interval of a win rate p measured on n games."""
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def part_three():
    import src.self_play as sp
    import src.two_player_fast as two
    np.random.seed(7)
    r = {}

    def play(name, player, others, n, players=4, horses=4):
        p = sp.win_rate(player, others, n, players, horses)
        lo, hi = wilson(p, n)
        r[name] = dict(win=p, low=lo, high=hi, games=n)
        print(name, r[name], flush=True)

    # check of the method where the optimum is known: two players, two horses
    sol = two.solve(2, 52, 1e-7)
    dp = dp_player(sol)
    net2 = sp.load_network(os.path.join(RES, "self_play_2p.pt"))
    n = 40000
    play("2p: optimal vs rules", dp, sp.rules_player, n, 2, 2)
    play("2p: network vs rules", net2.player, sp.rules_player, n, 2, 2)
    play("2p: network vs optimal", net2.player, dp, n, 2, 2)
    play("2p: rules vs optimal", sp.rules_player, dp, n, 2, 2)
    idx = np.random.randint(0, len(sol.S) - 1, (20000, 2))
    boards = np.stack([sol.S[idx[:, 0]], sol.S[idx[:, 1]]], 1).astype(np.int64)
    exact = (1 + sol.V[idx[:, 0], idx[:, 1]]) / 2
    r["2p: value error"] = dict(
        mean_abs=float(np.abs(net2.chances(boards)[:, 0] - exact).mean()),
        start_net=float(net2.chances(np.zeros((1, 2, 2), dtype=np.int64))[0, 0]),
        start_exact=float((1 + sol.V[0, 0]) / 2))
    print(r["2p: value error"])

    n = 20000
    names = {"random": sp.random_player, "leader": sp.leader_player, "rules": sp.rules_player}
    nets = {"seed 0": sp.load_network(os.path.join(RES, "self_play_4p.pt")),
            "seed 1": sp.load_network(os.path.join(RES, "self_play_4p_seed1.pt"))}
    for tag, net in nets.items():
        for name, other in names.items():
            play(f"4p: network ({tag}) vs 3 {name}", net.player, other, n)
    play("4p: rules vs 3 random", sp.rules_player, sp.random_player, n)
    play("4p: rules vs 3 leader", sp.rules_player, sp.leader_player, n)
    play("4p: rules vs 3 network", sp.rules_player, nets["seed 0"].player, n)
    dump("self_play_eval", r)


# ------------------------------------------------------------------ figures
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2, "savefig.bbox": "tight"})

    rows = load("one_player")["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for m in (1, 2, 3, 4):
        r = [x for x in rows if x["m"] == m]
        ax[0].plot([x["L"] for x in r], [x["W0"] for x in r], color=BLUE, marker="o", ms=4)
        ax[0].text(53.2, r[-1]["W0"], f"{m} horse" + "s" * (m > 1), va="center", color=INK)
    ax[0].set(xlabel="track length L", ylabel="expected rolls", ylim=(0, 90), xlim=(10, 66),
              xticks=(12, 20, 28, 36, 44, 52))
    r = next(x for x in rows if x["m"] == 4 and x["L"] == 52)
    names = ["enter > home > leader", "enter > home > last", "random", "home > leader > enter"]
    y = np.arange(4)[::-1]
    extra = [r[k] - r["W0"] for k in names]
    ax[1].barh(y, extra, color=BLUE, height=0.55)
    ax[1].set(yticks=y, yticklabels=names, xlabel="extra rolls over the optimum (4 horses, L = 52)",
              xlim=(0, 13))
    ax[1].grid(axis="y", visible=False)
    for a, b in zip(y, extra):
        ax[1].text(b + 0.2, a, f"+{b:.2f}", va="center", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "one_player.pdf"))

    grid = load("one_player_leader_map")
    cmap = LinearSegmentedColormap.from_list("d", ["#f47230", "#efefef", "#257de0"])
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.1), sharey=True, constrained_layout=True)
    for a, d in zip(ax, ("2", "5")):
        z = np.array([[np.nan if v is None else v for v in row] for row in grid[d]], dtype=float)
        im = a.imshow(z.T, origin="lower", cmap=cmap, vmin=-1.5, vmax=1.5, interpolation="nearest")
        a.set(title=f"roll {d}", xlabel="leader position", xlim=(0, 56), ylim=(0, 56))
        a.grid(False)
    ax[0].set_ylabel("last horse position")
    fig.colorbar(im, ax=ax, label="rolls saved by moving the leader", shrink=0.85)
    fig.savefig(os.path.join(FIG, "leader_map.pdf"))

    h = np.array(load("two_player")["history"])
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
    ax[0].plot(h[:, 0], h[:, 3], color=BLUE)
    ax[0].plot(h[:, 0], h[:, 2], color=ORANGE)
    ax[0].text(42, 0.6, "upper bound", color=INK)
    ax[0].text(42, -0.65, "lower bound", color=INK)
    ax[0].set(xlabel="sweep", ylabel="value of the start position", ylim=(-1.05, 1.05))
    ax[1].semilogy(h[:, 0], h[:, 1], color=BLUE)
    ax[1].set(xlabel="sweep", ylabel="largest gap over all states")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "two_player_convergence.pdf"))

    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for f, c, name in (("self_play_4p_curve", BLUE, "seed 0"), ("self_play_4p_seed1_curve", ORANGE, "seed 1")):
        k = load(f)
        x = [p["games"] / 1000 for p in k]
        ax.plot(x, [100 * p["random"] for p in k], color=c, label=name)
        ax.plot(x, [100 * p["rules"] for p in k], color=c)
    end = k[-1]
    ax.text(x[-1] * 1.02, 100 * end["random"], "vs 3 random", va="center", color=INK)
    ax.text(x[-1] * 1.02, 100 * end["rules"], "vs 3 rule-based", va="center", color=INK)
    ax.axhline(25, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(x[-1] * 1.02, 21, "equal strength", va="center", color=MUTED)
    ax.set(xlabel="self-play games (thousands)", ylabel="wins of the network (%)", ylim=(0, 90))
    ax.set_xlim(0, x[-1] * 1.3)
    ax.legend(loc="upper left", ncols=2)
    fig.savefig(os.path.join(FIG, "self_play.pdf"))


# ------------------------------------------------------------------ LaTeX tables
def tables():
    import re
    out = os.path.join(ROOT, "report", "tables")

    def write(name, text):
        with open(os.path.join(out, name + ".tex"), "w") as f:
            f.write(text)

    num = lambda n: f"{n:,}".replace(",", "\\,")
    rows = load("one_player")["rows"]
    Ls = (12, 20, 28, 36, 44, 52)
    t = "\\begin{tabular}{r" + "r" * 6 + "r}\\toprule\n$m$ & " + " & ".join(f"$L={L}$" for L in Ls)
    t += " & states ($L=52$)\\\\\\midrule\n"
    for m in (1, 2, 3, 4):
        r = [next(x for x in rows if x["m"] == m and x["L"] == L) for L in Ls]
        t += f"{m} & " + " & ".join(f"{x['W0']:.3f}" for x in r) + f" & {num(r[-1]['states'])}\\\\\n"
    write("one_player", t + "\\bottomrule\\end{tabular}%\n")

    d = load("two_player")
    rows = [dict(r) for r in d["rows"] if r["m"] > 1 or r["L"] in (12, 52)]
    # larger boards: log of two_player_fast.py
    with open(os.path.join(RES, "two_player_large.log")) as f:
        log = f.read()
    for g in re.finditer(r"m=(\d+) L=(\d+): (\d+) states, (\d+) sweeps, ([\d.]+)s, converged=True\n"
                         r"value.*?: ([+-][\d.]+),", log):
        rows.append(dict(m=int(g[1]), L=int(g[2]), states=int(g[3]), sweeps=int(g[4]),
                         seconds=float(g[5]), V0=float(g[6]), certified=False, error=1e-5))
    rows.sort(key=lambda r: (r["m"], r["L"]))
    t = "\\begin{tabular}{rrrrrrr}\\toprule\n$m$ & $L$ & states & sweeps & error & time (s) & value\\\\\\midrule\n"
    for r in rows:
        err = "$<10^{%d}$" % (-5 if r["error"] >= 1e-5 else -6) + ("" if r["certified"] else "$^*$")
        t += (f"{r['m']} & {r['L']} & {num(r['states'])} & {r['sweeps']} & {err} & "
              f"{r['seconds']:.1f} & {r['V0']:.4f}\\\\\n")
    write("two_player", t + "\\bottomrule\\end{tabular}%\n")
    big = max(rows, key=lambda r: r["states"])
    write("largest", f"{big['m']} horses each on $L={big['L']}$, with {num(big['states'])} ")

    s = load("two_player_statistics")
    text = {"capture": "if exactly one move captures, it is optimal in",
            "home (no capture)": "otherwise, if a horse can go home, this is optimal in",
            "enter (no capture)": "otherwise, on a six with a horse in base, entering is optimal in",
            "leader (otherwise)": "in all other cases, moving the leader is optimal in"}
    t = "\\begin{itemize}\n"
    for k, v in text.items():
        t += f"\\item {v} {100 * s[k]['share']:.1f}\\,\\% of {num(s[k]['cases'])} cases;\n"
    write("two_stats", t[:-2] + ".\n\\end{itemize}\n")

    t = ("\\begin{tabular}{lcccll}\\toprule\nSituation & own & other & roll & move to & win prob.\\\\\\midrule\n")
    for p in load("two_player_positions"):
        best = max(x["win"] for x in p["moves"])
        for i, x in enumerate(p["moves"]):
            head = (f"{p['name']} & {tuple(p['own'])} & {tuple(p['opp'])} & {p['roll']}" if i == 0 else " & & &")
            hit = ", capture" if sorted(x["opp"]) != sorted(p["opp"]) else ""
            a, b = f"{tuple(x['own'])}{hit}", f"{x['win']:.3f}"
            if x["win"] == best:
                a, b = f"\\textbf{{{a}}}", f"\\textbf{{{b}}}"
            t += f"{head} & {a} & {b}\\\\\n"
    write("positions", t + "\\bottomrule\\end{tabular}%\n")

    r = load("self_play_eval")
    pc = lambda k: f"{100 * r[k]['win']:.1f}\\,\\% [{100 * r[k]['low']:.1f}, {100 * r[k]['high']:.1f}]"
    e = r["2p: value error"]
    write("rl_check", (
        "With two players and two horses each, the optimum is known from Part 2. We trained the same method "
        f"for 600 seconds and played {num(r['2p: network vs optimal']['games'])} games per pairing:\n"
        "\\begin{center}\\begin{tabular}{lll}\\toprule\nplayer & against & wins of the player\\\\\\midrule\n"
        f"optimal & rule-based & {pc('2p: optimal vs rules')}\\\\\n"
        f"network & rule-based & {pc('2p: network vs rules')}\\\\\n"
        f"network & optimal & {pc('2p: network vs optimal')}\\\\\n"
        f"rule-based & optimal & {pc('2p: rules vs optimal')}\\\\\\bottomrule\n\\end{{tabular}}\\end{{center}}\n"
        f"The predicted winning probability of the start position is {e['start_net']:.4f}, the exact one "
        f"{e['start_exact']:.4f}. Over 20\\,000 random positions, many of which never occur in good play, the mean "
        f"absolute error is {e['mean_abs']:.3f}.\n"))
    t = "\\begin{tabular}{llll}\\toprule\nplayer & against three & wins & games\\\\\\midrule\n"
    for k, a, b in (
            ("4p: network (seed 0) vs 3 random", "network, seed 0", "random"),
            ("4p: network (seed 0) vs 3 leader", "network, seed 0", "leader"),
            ("4p: network (seed 0) vs 3 rules", "network, seed 0", "rule-based"),
            ("4p: network (seed 1) vs 3 random", "network, seed 1", "random"),
            ("4p: network (seed 1) vs 3 leader", "network, seed 1", "leader"),
            ("4p: network (seed 1) vs 3 rules", "network, seed 1", "rule-based"),
            ("4p: rules vs 3 random", "rule-based", "random"),
            ("4p: rules vs 3 leader", "rule-based", "leader"),
            ("4p: rules vs 3 network", "rule-based", "network, seed 0")):
        t += f"{a} & {b} & {pc(k)} & {num(r[k]['games'])}\\\\\n"
    write("rl_four", t + "\\bottomrule\\end{tabular}%\n")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["one", "two", "rl", "figures", "tables"]
    for name in todo:
        {"one": part_one, "two": part_two, "rl": part_three, "figures": figures,
         "tables": tables}[name]()
