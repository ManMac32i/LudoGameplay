"""
Part 3: a neural network learns Ludo by playing against itself.

The idea in four steps:
  1. The network looks at a board and guesses each player's chance of winning.
  2. To choose a move, we try every legal horse and keep the board where the
     network gives us the best chance.
  3. Four copies of the network play many games against each other.
  4. We correct the network: its guess for a board should agree with its guess
     one roll later, and with the real winner when the game ends. Then we go
     back to step 3. (This is called temporal-difference learning.)

A board is a table with one row per player and one column per horse.
0 = base, 1 to 51 = track, 52 to 56 = private lane, 57 = home.
Row 0 is always the player who rolls next, row 1 plays after them, and so on.
We play many games at the same time, so "boards" has shape (games, players, horses).
"""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

TRACK = 52
HOME = 57
SAFE = np.zeros(HOME + 7, dtype=bool)           # SAFE[p] is True if square p is safe
SAFE[[1, 9, 14, 22, 27, 35, 40, 48]] = True


# ---------------------------------------------------------------- rules
def move_horse(boards, dice, h):
    """The player in row 0 moves horse h in every game. Returns new boards, legal or not."""
    old = boards[:, 0, h]
    new = np.where(old == 0, 1, old + dice)
    legal = np.where(old == 0, dice == 6, new <= HOME)

    after = boards.copy()
    after[:, 0, h] = np.where(legal, new, old)

    # Captures: write the opponents' squares as we count them, then compare
    can_capture = legal & (new < TRACK) & ~SAFE[new]
    players = boards.shape[1]
    for k in range(1, players):
        theirs = boards[:, k]
        on_track = (theirs >= 1) & (theirs < TRACK)
        square = (theirs - 1 + k * TRACK // players) % TRACK + 1
        hit = can_capture[:, None] & on_track & (square == new[:, None])
        after[:, k][hit] = 0
    return after, legal


def next_player(boards, dice):
    """After a six the same player rolls again. Otherwise the rows shift up by one."""
    return np.where((dice == 6)[:, None, None], boards, np.roll(boards, -1, axis=1))


def choose_and_move(player, boards, dice):
    """Let the player choose a horse in every game and move it."""
    after, legal = zip(*[move_horse(boards, dice, h) for h in range(boards.shape[2])])
    scores = np.where(np.stack(legal, 1), player(boards, dice, after, legal), -np.inf)
    best = scores.argmax(1)                 # no legal move: the board stays the same
    return np.stack(after)[best, np.arange(len(boards))]


# ---------------------------------------------------------------- players
# A player gives a score to each horse. The legal horse with the best score moves.
# after[h] and legal[h] say what happens if horse h moves.
def random_player(boards, dice, after, legal):
    return np.random.rand(len(boards), boards.shape[2])


def leader_player(boards, dice, after, legal):
    return boards[:, 0]


def rules_player(boards, dice, after, legal):
    """Capture, else go home, else enter, else stay on safe squares, else leader."""
    scores = np.zeros((len(boards), boards.shape[2]))
    for h in range(boards.shape[2]):
        old, new = boards[:, 0, h], after[h][:, 0, h]
        captured = boards[:, 1:].sum(axis=(1, 2)) - after[h][:, 1:].sum(axis=(1, 2))
        scores[:, h] = (old
                        + 4000 * (captured > 0) + captured
                        + 2000 * (new == HOME)
                        + 1000 * (old == 0)
                        + 100 * (SAFE[new] | (new >= TRACK))
                        - 50 * (SAFE[old] | (old >= TRACK)))
    return scores


class Network(nn.Module):
    """Board -> one number per player. Softmax turns them into chances of winning."""

    def __init__(self, players=4):
        super().__init__()
        self.players = players
        # one list of 256 learned numbers for each (player, position)
        # (EmbeddingBag looks up the list of every horse and adds them up)
        self.table = nn.EmbeddingBag(players * (HOME + 1), 256, mode="sum")
        nn.init.normal_(self.table.weight, std=0.1)
        self.layers = nn.Sequential(nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, players))

    def forward(self, boards):
        row = torch.arange(self.players)[None, :, None] * (HOME + 1)
        return self.layers(self.table((boards + row).flatten(1)))

    def chances(self, boards):
        with torch.no_grad():
            return torch.softmax(self(torch.from_numpy(boards)), 1).numpy()

    def player(self, boards, dice, after, legal):
        """Score of a horse = our chance of winning after moving it."""
        scores = np.zeros((len(boards), len(after)))
        for h in range(len(after)):
            g = np.nonzero(legal[h])[0]
            if len(g) == 0:
                continue
            chance = self.chances(next_player(after[h][g], dice[g]))
            # we are still row 0 after a six, otherwise we are now the last row
            scores[g, h] = np.where(dice[g] == 6, chance[:, 0], chance[:, -1])
        return scores


# ---------------------------------------------------------------- test matches
def win_rate(player_a, player_b, games, players=4, horses=4):
    """How often does player_a (seat 0) win if all other seats are player_b?"""
    boards = np.zeros((games, players, horses), dtype=np.int64)
    seat = np.arange(games) % players       # seat of row 0: every seat starts equally often
    wins = 0
    while len(boards) > 0:
        dice = np.random.randint(1, 7, len(boards))
        a = seat == 0
        boards[a] = choose_and_move(player_a, boards[a], dice[a])
        boards[~a] = choose_and_move(player_b, boards[~a], dice[~a])

        won = (boards[:, 0] == HOME).all(1)
        wins += (won & a).sum()
        boards = next_player(boards, dice)
        seat = np.where(dice == 6, seat, (seat + 1) % players)
        boards, seat = boards[~won], seat[~won]     # keep the games still running
    return float(wins / games)


# ---------------------------------------------------------------- learning
def play_and_label(net, boards, rolls=32, trust=0.9):
    """
    The network plays against itself for some rolls. Returns the boards it saw,
    the chances it should have guessed, the boards to continue from, and the
    number of finished games.
    """
    winner_is_row_0 = np.eye(net.players, dtype=np.float32)[0]
    seen, dices, wons = [], [], []
    for _ in range(rolls):
        dice = np.random.randint(1, 7, len(boards))
        seen.append(boards)
        boards = choose_and_move(net.player, boards, dice)
        won = (boards[:, 0] == HOME).all(1)
        boards = next_player(boards, dice)
        boards[won] = 0                     # start a new game
        dices.append(dice)
        wons.append(won)

    # Go backwards: a good guess now is what we know one roll later
    later_guess = net.chances(boards)
    later_target = later_guess
    targets = []
    for x, dice, won in zip(seen[::-1], dices[::-1], wons[::-1]):
        target = (1 - trust) * later_guess + trust * later_target
        # undo the shift of the rows made by next_player
        target = np.where((dice == 6)[:, None], target, np.roll(target, 1, axis=1))
        target[won] = winner_is_row_0       # the game is over, we know who won
        targets.append(target)
        later_guess, later_target = net.chances(x), target
    return np.concatenate(seen), np.concatenate(targets[::-1]), boards, int(np.sum(wons))


def train(seconds, players=4, horses=4, games=500, start_rate=0.001):
    net = Network(players)
    optimizer = torch.optim.Adam(net.parameters(), lr=start_rate)
    boards = np.zeros((games, players, horses), dtype=np.int64)
    curve, played, next_test = [], 0, 0
    start = time.time()

    while True:
        # test every minute and at the end
        now = time.time() - start
        if now >= min(next_test, seconds):
            next_test = now + 60
            curve.append(dict(seconds=round(now), games=played,
                              random=win_rate(net.player, random_player, 1000, players, horses),
                              rules=win_rate(net.player, rules_player, 1000, players, horses)))
            print(curve[-1], flush=True)
        if now >= seconds:
            return net, curve

        x, y, boards, finished = play_and_label(net, boards)
        played += finished
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        optimizer.param_groups[0]["lr"] = start_rate * (1 - 0.95 * now / seconds)  # smaller and smaller steps
        for batch in torch.randperm(len(x)).split(2048):
            loss = nn.functional.cross_entropy(net(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def load_network(path):
    weights = torch.load(path, weights_only=True)
    net = Network(weights["table.weight"].shape[0] // (HOME + 1))
    net.load_state_dict(weights)
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=1300)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--horses", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default="results/self_play_4p")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    net, curve = train(args.seconds, args.players, args.horses)
    torch.save(net.state_dict(), args.out + ".pt")
    with open(args.out + "_curve.json", "w") as f:
        json.dump(curve, f, indent=1)
