# LudoGameplay

Take-home project for Optimization Under Uncertainty: we model Ludo, compute optimal
strategies with dynamic programming, and train a four-player agent by self-play.
This file answers each point of the [assignment](ASSIGNMENT.md) in short. The full
derivations and all tables are in the [report](report/main.pdf).

| Main result | |
|---|---|
| One player, full board, 4 horses | 80.23 rolls on average with optimal play |
| Two players, full board, 2 horses each | the player who starts wins 51.06 % of the games |
| Four players, full board, 4 horses each | our agent wins 39 % against three rule-based players (25 % is equal strength) |

**Contents:** [Rules](#rules-and-board-size) · [One player](#1-one-player) ·
[Two players](#2-two-players) · [Four players](#3-bonus-four-player-self-play) ·
[How to run](#how-to-run)

## Rules and board size

$N$ is the number of squares on the shared track. Each player counts positions from their own start:

| Position | Meaning |
|---|---|
| 0 | base |
| 1 | entry square |
| 1 to $N-1$ | shared track |
| $N$ to $N+4$ | private lane, always 5 squares |
| $F=N+5$ | home (57 on the full board, $N=52$) |

- **Entering:** a horse needs a six to leave the base, and goes to square 1.
- **Movement:** a horse moves by the number rolled. Home needs the exact number.
- **No legal move:** the roll is lost. If a legal move exists, it must be played.
- **Extra roll:** a six gives another roll, with no limit.
- **Captures:** landing on an opponent sends all opponent horses on that square back to base.
- **Safe squares:** no captures on the four entry squares and four more squares, which are
  1, 9, 14, 22, 27, 35, 40, 48 on the full board. For other sizes they are
  $1+kN/4$ and $1+kN/4+\mathrm{round}(2N/13)$, for $k=0,1,2,3$.
- **Shared squares:** any number of horses can share a square. There are no blocks.
- **Starting squares:** with $P$ players they are $N/P$ squares apart. $N$ is a multiple of 4.

Simplifications: no blocks, and no penalty for three sixes in a row. The rules are the same in all parts.

## 1. One player

### 1.1 MDP model

- **State:** the sorted positions $s=(p_1\ge\dots\ge p_m)$ of the $m$ horses, and the roll $d$ when we choose.
- **Actions:** which horse moves, among those that can use $d$. If there is none, the roll is lost.
- **Transitions:** the chosen horse moves to $s'(s,d,a)$. The next roll is 1 to 6 with probability 1/6 each.
- **Cost:** 1 per roll, so extra rolls and lost rolls are counted.
- **Initial state:** $(0,\dots,0)$. **Terminal state:** $(F,\dots,F)$.

With $W(s)$ the smallest expected number of rolls from $s$, before rolling, the Bellman equation is

$$W(s)=1+\frac16\sum_{d=1}^{6}\min_{a}W\bigl(s'(s,d,a)\bigr),\qquad W(F,\dots,F)=0.$$

### 1.2 Optimal policy

We use two solvers:

- `src/1_player_solver.py` uses value iteration for two horses. It repeats the Bellman equation over all
  states and stops when no value changes by more than $10^{-12}$. Result: **44.77 rolls**.
- `src/one_player_solver.py` works for any number of horses. Every move brings the horses closer to home, so
  the states can be solved once, from the end to the start. The only loop is a lost roll. If $k$ of the six rolls
  are playable, solving for $W(s)$ gives

$$W(s)=\frac{6+\sum_{d\ \mathrm{playable}}\min_a W(s'(s,d,a))}{k}.$$

  This is exact, so it needs no stopping criterion.

Both store one value per sorted tuple of positions and give the same result for two horses.

### 1.3 Policy and computational limits

Expected number of rolls with optimal play:

| Horses | $N=12$ | $N=20$ | $N=28$ | $N=36$ | $N=44$ | $N=52$ | States ($N=52$) |
|---|---|---|---|---|---|---|---|
| 1 | 15.32 | 17.62 | 19.90 | 22.19 | 24.48 | 26.76 | 58 |
| 2 | 24.31 | 27.95 | 31.89 | 36.06 | 40.36 | 44.77 | 1,711 |
| 3 | 32.13 | 37.26 | 43.09 | 49.35 | 55.86 | 62.51 | 34,220 |
| 4 | 39.52 | 46.25 | 54.09 | 62.54 | 71.30 | 80.23 | 521,855 |

The full game with four horses takes less than a second. Memory is the limit, since the number of states grows
like $F^m/m!$.

What the optimal policy does, checked on every state for up to four horses and six board sizes from 12 to 52:

1. **With a six, enter a horse** if one is in base. No exception found.
2. **Otherwise, bring a horse home** if the roll is exact. No exception found.
3. **Otherwise, move the leader**, except near home. With two horses on the full board, moving the last horse is
   only better once the leader is on square 43 or later.

Always playing "enter, else home, else leader" costs only 0.18 rolls more than the optimum with four horses.
Example: with horses on 26 and in base and a six, the best move is to enter.

### 1.4 Bonus: proof

We prove properties 1 and 2 for a slightly easier game, in which the player may refuse a roll. The idea is to copy.
Take any strategy A that does not enter on a six. Strategy B enters, then copies every move of A. When A later
enters its horse with another six, B uses that six for the move A made earlier. Both boards are now the same, so B
needs exactly as many rolls as A. Entering is therefore never worse. Going home works in the same way.

With our forced moves, the proof does not apply, because B may have to move when A cannot. Property 2 does fail with
five horses: at distances 3, 3, 3, 5, 9 from home and a roll of 5, going home gives 16.79 more rolls and moving the
last horse 16.54. For up to four horses we rely on the complete check above. Full proofs: section 2.4 of the report.

## 2. Two players

### 2.1 Stochastic game

- **State:** the positions $x$ of player 1 and $y$ of player 2, whose turn it is, and the roll when a choice is made.
- **Actions:** the horses that can use the roll.
- **Chance:** a fair die. After a six the same player rolls again, otherwise the turn passes.
- **Payoff for player 1:** $+1$ for a win, $-1$ for a loss, $0$ if the game never ends.

**The game ends with probability one**, whatever the players do. A player who rolls enough sixes has all horses in
the private lane or home, where they cannot be captured, and then ones bring them home. From any state this has a
positive probability, so it happens sooner or later. The value is therefore $2P(\mathrm{win})-1$.

### 2.2 Dynamic programming

Let $v_1$ and $v_2$ be the value for player 1 when player 1 or player 2 is about to roll:

$$v_1(x,y)=\frac16\Bigl[\max_a v_1(x',y')\big|_{d=6}+\sum_{d=1}^{5}\max_a v_2(x',y')\Bigr],\qquad
v_2(x,y)=\frac16\Bigl[\min_a v_2(x',y')\big|_{d=6}+\sum_{d=1}^{5}\min_a v_1(x',y')\Bigr].$$

The board is the same for both, so $v_2(x,y)=-v_1(y,x)$. One table gives the value and the policy of both players.

- **Cycles:** captures send horses back, so one pass is not enough. We repeat the equations (value iteration).
- **Convergence:** `src/2_player_solver.py` stops when no value changes by more than $10^{-4}$.
  `src/two_player_fast.py` can also compute a lower and an upper bound, starting from $-1$ and $+1$. The true
  value is always between them, so their distance is a real error bound (below $10^{-6}$ in our runs with bounds).
- **Horizon and discount:** we use no finite horizon. The first solver has a discount of 0.9999, which changes the full
  board value slightly (0.0210 instead of 0.0211). The fast solver has none.

### 2.3 Larger instances

Value for the player who starts:

| Horses each | $N$ | States | Time (s) | Value | First player wins |
|---|---|---|---|---|---|
| 1 | 52 | 3,364 | 0.0 | 0.0378 | 51.9 % |
| 2 | 12 | 29,241 | 0.1 | 0.0367 | 51.8 % |
| 2 | 28 | 354,025 | 1.3 | 0.0312 | 51.6 % |
| 2 | 52 | 2,927,521 | 15.9 | 0.0211 | 51.1 % |
| 3 | 12 | 1,299,600 | 5.8 | 0.0319 | 51.6 % |
| 3 | 20 | 10,732,176 | 24.8 | 0.0308 * | 51.5 % |
| 3 | 36 | 175,403,536 | 755.9 | 0.0223 * | 51.1 % |
| 4 | 12 | 35,820,225 | 84.6 | 0.0288 * | 51.4 % |
| 4 | 16 | 160,022,500 | 737.0 | 0.0294 * | 51.5 % |

`*` stopped when no value changed by more than the tolerance, without bounds. Times are for two cores.
The full board with two horses each took 17 minutes with the first solver.
The full game with four horses each has about $2.7\cdot10^{11}$ states, which is too many to store.

Examples on the full board, two horses each (positions counted from each player's own start):

| Situation | Own | Other | Roll | Best move | Win chance | Other move | Win chance |
|---|---|---|---|---|---|---|---|
| six: enter or run | (7, 0) | (30, 0) | 6 | (7, 1) | 57.0 % | (13, 0) | 45.0 % |
| capture the far horse | (20, 10) | (41, 0) | 5 | (20, 15) with capture | 78.7 % | (25, 10) | 58.6 % |
| capture or go home | (52, 10) | (41, 20) | 5 | (52, 15) with capture | 79.5 % | (57, 10) | 56.0 % |
| leave a safe square? | (40, 9) | (30, 0) | 3 | (43, 9) | 72.2 % | (40, 12) | 70.2 % |
| run to a safe square | (30, 12) | (50, 0) | 2 | (30, 14) | 59.2 % | (32, 12) | 58.7 % |
| home or bring up the last horse | (52, 30) | (8, 0) | 5 | (52, 35) | 90.7 % | (57, 30) | 86.9 % |

Entering is still right in 97.5 % of the cases and capturing in 98.8 %. Going home is right in only 64.7 %,
because a horse in the private lane is already safe.

## 3. Bonus: four-player self-play

### 3.1 Method

We use temporal-difference learning with a neural network, as in TD-Gammon (`src/self_play.py`). The network looks at
a board and guesses each player's chance of winning. To move, it tries every legal horse and keeps the board
with its best chance. We chose this over deep Q-learning and PPO because the rules are known, so we can look at
the result of each move directly.

### 3.2 Training and results

Four copies of the network play 500 games at the same time. Every 32 rolls the network is corrected: its guess for
a board should match its guess one roll later, and the real winner when the game ends. The only reward is winning; we
did not need reward shaping. Training took 30 minutes on one CPU core (about 250,000 games).

| One player | Against three | Wins (seed 0) | Wins (seed 1) |
|---|---|---|---|
| our agent | random | 77.6 % | 76.9 % |
| our agent | leader first | 59.5 % | 60.3 % |
| our agent | rule-based | 38.9 % | 39.0 % |
| rule-based | our agent | 14.8 % | |

Each number comes from 20,000 games. Equal strength is 25 %.

- The rule-based player captures if it can, else goes home, else enters, else prefers safe squares, else moves the leader.
- **Check with a known optimum:** with two players and two horses, the same method wins 48.8 % against the exact
  optimal policy (50 % would be perfect).
- **What did not work:** in a short trial we trained only on the final winner of complete games. After about 7,000
  games this agent won 18 % against three rule-based players, and the final method 25 %.
- **Limit:** we know that the agent beats our simple strategies, not how close it is to perfect play.

## Conclusions

- One player is solved exactly on the full board. The best policy is close to a simple rule.
- Two players are solved on the full board with two horses each. With more horses only smaller boards fit in memory.
- Four players are too large for exact methods, but self-play finds a good strategy in 30 minutes.

## How to run

### Dependencies

Python 3.11 or newer, with NumPy, Numba, PyTorch, Matplotlib and pytest:

    pip install -r requirements.txt

A CPU is enough for everything. The trained networks were made with PyTorch 2.16.

### Files

| File | Content |
|---|---|
| `main.py` | runs the two first solvers and tests the four-player network |
| `src/1_player_solver.py` | one player, two horses, full board (value iteration, value and policy) |
| `src/2_player_solver.py` | two players, two horses each (value iteration) |
| `src/one_player_solver.py` | exact one-player solver for any number of horses, used for the four-horse results |
| `src/two_player_fast.py` | compiled two-player solver, any number of horses, certified bounds, policy |
| `src/self_play.py` | four-player simulator, value network, self-play training, matches |
| `src/Game.py` | readable reference implementation of the rules, used by the tests |
| `experiments/run_experiments.py` | regenerates all tables and figures |
| `results/` | numbers, training curves, trained networks |
| `tests/` | cross-checks between the solvers, simulators and exact fractions |

### Commands

Run every command from the main folder.

| Experiment | Command | Time (2 to 4 cores) |
|---|---|---|
| quick run of all three parts, small two-player board | `python main.py` | 30 s |
| tests | `python -m pytest tests` | 10 s |
| part 1 tables | `python experiments/run_experiments.py one` | 30 s |
| part 2 tables | `python experiments/run_experiments.py two` | 2 min |
| part 2, larger boards | `python -m src.two_player_fast -m 3 -L 36 --float32 --eps 1e-5` (also `-m 4 -L 12`, `-m 3 -L 28`, `-m 4 -L 16`) | 1.5 to 13 min each |
| part 3 training | `python -m src.self_play --seconds 1800 --seed 0` | 30 min |
| second seed | `python -m src.self_play --seconds 1800 --seed 1 --out results/self_play_4p_seed1` | 30 min |
| two-player check of part 3 | `python -m src.self_play --players 2 --horses 2 --seconds 600 --out results/self_play_2p` | 10 min |
| part 3 matches | `python experiments/run_experiments.py rl` | 5 min |
| figures and LaTeX tables | `python experiments/run_experiments.py figures tables`, then `latexmk -pdf main` in `report/` | 20 s |

Another board: `python -m src.one_player_solver -m 4 -L 52`.

### Parameters

| Experiment | Parameters |
|---|---|
| `src/1_player_solver.py` | 2 horses, $N=52$, stop at $10^{-12}$ |
| `src/one_player_solver.py` | 1 to 5 horses, $N$ from 8 to 52, no tolerance needed |
| `src/2_player_solver.py` | 2 horses each, any $N$ (`L` in `main.py`), discount 0.9999, stop at $10^{-4}$, at most 100 sweeps |
| `src/two_player_fast.py` | 1 to 4 horses each, $N$ from 12 to 52, stop at $10^{-6}$ ($10^{-5}$ for the largest boards), no discount |
| `src/self_play.py` | 4 players, 4 horses, $N=52$, 500 games at a time, 32 rolls per update, trust 0.9, batches of 2048, Adam with learning rate from $10^{-3}$ to $5\cdot10^{-5}$, layers of 256 and 128 |

In the code and the report, $N$ is called `L`.

### Random seeds

Dynamic programming uses no randomness. Training uses seeds 0 and 1, the final matches
seed 7. Training stops after a fixed time, so a rerun gives similar but not identical networks; the networks of the report are in `results/`.
