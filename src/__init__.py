import os
from importlib import import_module


def solve_one_player():
    # this file is a script: importing it runs it
    import_module("src.1_player_solver")


def solve_two_players(L):
    solver = import_module("src.2_player_solver")
    solver.solve(L=L)


def play_four_players(games):
    self_play = import_module("src.self_play")
    self_play.torch.set_num_threads(1)      # faster than many threads for a small network

    # use the trained network if we have it, otherwise train a weaker one now
    file = "results/self_play_4p.pt"
    if os.path.exists(file):
        net = self_play.load_network(file)
    else:
        print("No trained network found, training a new one for 1 minute")
        net, curve = self_play.train(seconds=60)

    # one network plays against three copies of a simple player
    wins = self_play.win_rate(net.player, self_play.random_player, games)
    print("wins against 3 random players:    ", round(100 * wins, 1), "%")
    wins = self_play.win_rate(net.player, self_play.rules_player, games)
    print("wins against 3 rule-based players:", round(100 * wins, 1), "%")
    print("(25 % would mean equal strength)")
