from src import solve_one_player, solve_two_players

# Number of squares on the two-player board (a multiple of 4).
# 12 takes a few seconds. 52 is the full board, but it takes about 15 minutes.
L = 12

print("ONE PLAYER, two horses, full board")
solve_one_player()

print()
print("TWO PLAYERS, two horses each, board with", L, "squares")
solve_two_players(L)
