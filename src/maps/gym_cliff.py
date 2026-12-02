"""Gymnasium CliffWalking-v1 as a Grid so it shares the map interface.

    row 0:  .  .  .  .  .  .  .  .  .  .  .  .
    row 1:  .  .  .  .  .  .  .  .  .  .  .  .
    row 2:  .  .  .  .  .  .  .  .  .  .  .  .
    row 3:  S  X  X  X  X  X  X  X  X  X  X  G

make_env() returns the real Gymnasium env (gym_id=CliffWalking-v1).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grid import ACTIONS, MOVES, Grid

grid = Grid("""
. . . . . . . . . . . .
. . . . . . . . . . . .
. . . . . . . . . . . .
S X X X X X X X X X X G
""", alpha=0.5, gym_id="CliffWalking-v1")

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
make_env = grid.make_env
