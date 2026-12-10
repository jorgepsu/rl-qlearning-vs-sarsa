"""Gymnasium-style cliff, stretched to 4×40 like the other long maps.

    row 0:  .  .  .  …  .  .  .
    row 1:  .  .  .  …  .  .  .
    row 2:  .  .  .  …  .  .  .
    row 3:  S  X  X  …  X  X  G
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grid import Grid

grid = Grid("""
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
S X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X G
""", alpha=0.5, max_iters=200)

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


if __name__ == "__main__":
    print(f"{ROWS}×{COLS}, cliffs={len(CLIFF)}, start={START}, goal={GOAL}")
    print(greedy_path(run()[-1]))
