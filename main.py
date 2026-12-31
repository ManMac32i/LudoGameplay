from src import *

# Number of squares on the two-player board (a multiple of 4).
# 12 takes a few seconds. 52 is the full board, but it takes about 15 minutes.
L = 12

# Number of test games for the four-player network
GAMES = 1000

print("ONE PLAYER, two horses, full board")
solve_one_player()

print()
print("TWO PLAYERS, two horses each, board with", L, "squares")
solve_two_players(L)

print()
print("FOUR PLAYERS, four horses each, full board")
play_four_players(GAMES)
