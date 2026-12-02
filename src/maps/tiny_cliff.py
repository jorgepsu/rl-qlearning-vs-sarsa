"""Iteration-by-iteration Q-tables on a tiny deterministic 3x3 cliff.

    row 0:  A  B  C
    row 1:  D  E  F
    row 2:  S  X  G      X = cliff (-100, back to S), G = goal (episode ends)

Q-learning sweeps: each iteration updates every (state, action) once, using the previous table.
Settings chosen for fastest convergence in a deterministic world: alpha = 1 (the reward for a
move never changes, so the update can copy the target), gamma = 1, Q starts at 0.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grid import ACTIONS, MOVES, Grid

grid = Grid("""
A B C
D E F
S X G
""", alpha=1.0)

ROWS, COLS = grid.rows, grid.cols
NAMES = grid.names
START, GOAL = grid.start, grid.goal
CLIFF = next(iter(grid.cliffs))
STATES = grid.states
square_id = grid.square_id
step = grid.step
sweep = grid.sweep
run = grid.run
value = grid.value
greedy_path = grid.greedy_path
print_history = grid.print_history

if __name__ == "__main__":
    print_history(run(), "Q-learning")
