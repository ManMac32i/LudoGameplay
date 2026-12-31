from importlib import import_module


def solve_one_player():
    # this file is a script: importing it runs it
    import_module("src.1_player_solver")


def solve_two_players(L):
    solver = import_module("src.2_player_solver")
    solver.solve(L=L)
