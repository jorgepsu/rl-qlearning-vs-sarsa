"""Synchronous Q-learning vs SARSA (ε = 0) on a 4×4 cliff.

    row 0:  .  .  .  .
    row 1:  .  .  .  .
    row 2:  .  .  .  .
    row 3:  S  X  X  G      X = cliff (−100, back to S)

Edge path S → up → right → right → right → down → G is 5 steps (−5).

α = 0.5, γ = 1 match src/cliff_walking.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grid import ACTIONS, MOVES, Grid

grid = Grid("""
. . . .
. . . .
. . . .
S X X G
""", alpha=0.5, n_iters=4)

ROWS, COLS = grid.rows, grid.cols
NAMES = grid.names
START, GOAL = grid.start, grid.goal
CLIFF = grid.cliffs
STATES = grid.states
square_id = grid.square_id
step = grid.step
sweep = grid.sweep
run = grid.run
value = grid.value
greedy_path = grid.greedy_path
print_history = grid.print_history
