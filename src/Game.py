"""
Reference implementation of the rules, for any number of players and horses.

Written for clarity, not speed: the compiled solvers and the self-play simulator
are checked against it in tests/.

Positions are relative to each player: 0 = base, 1 = entry square, 1..L-1 shared
track, L..L+4 private lane, F = L+5 home. Player k enters the track L/P squares
after player k-1.
"""
import random

from src.two_player_fast import LANE, safe_squares


class Game:
    def __init__(self, n_horses=4, n_players=4, L=52, seed=None):
        if L % 4 or L % n_players:
            raise ValueError("L must be a multiple of 4 and of the number of players")
        self.n_horses, self.n_players, self.L, self.F = n_horses, n_players, L, L + LANE
        self.safe = set(safe_squares(L))
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.pos = [[0] * self.n_horses for _ in range(self.n_players)]
        self.player = 0
        self.rolls = 0
        self.winner = None

    def square(self, player, p):
        """Square of the common track (0..L-1), or None in base, lane or home."""
        if 1 <= p <= self.L - 1:
            return (p - 1 + player * self.L // self.n_players) % self.L
        return None

    def legal_moves(self, d):
        """Indices of the horses of the current player that can use roll d."""
        return [i for i, p in enumerate(self.pos[self.player])
                if (d == 6 if p == 0 else p + d <= self.F)]

    def play(self, d, i):
        """Current player uses roll d on horse i (None if there is no legal move)."""
        moves = self.legal_moves(d)
        if (i is None) != (not moves) or (i is not None and i not in moves):
            raise ValueError("illegal move")
        self.rolls += 1
        me = self.player
        if i is not None:
            mine = self.pos[me]
            mine[i] = 1 if mine[i] == 0 else mine[i] + d
            sq = self.square(me, mine[i])
            if sq is not None and mine[i] not in self.safe:
                for k in range(self.n_players):
                    if k != me:
                        self.pos[k] = [0 if self.square(k, p) == sq else p for p in self.pos[k]]
            if all(p == self.F for p in mine):
                self.winner = me
                return
        if d != 6:
            self.player = (me + 1) % self.n_players

    def run(self, policies):
        """Play a full game. policies[k](game, d, moves) returns a horse index."""
        self.reset()
        while self.winner is None:
            d = self.rng.randint(1, 6)
            moves = self.legal_moves(d)
            self.play(d, policies[self.player](self, d, moves) if moves else None)
        return self.winner


if __name__ == "__main__":
    game = Game(seed=0)
    first = lambda g, d, moves: max(moves, key=lambda i: g.pos[g.player][i])
    print("winner:", game.run([first] * 4), "rolls:", game.rolls, "positions:", game.pos)
