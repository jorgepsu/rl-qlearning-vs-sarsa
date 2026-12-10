"""Jagged cliff on the top and the bottom: 7×40. S and G on the bottom row.

For a 12-column version (same width as Gymnasium CliffWalking), use jagged_both12.

    XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    ...XX...XXX....XXX....XX...XX..XX...X...
    ........XX............X........XX.......
    ........................................
    ........XX............X........XX.......
    ...XX...XXX....XXX....XX...XX..XX...X...
    SXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXG
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grid import Grid

grid = Grid("""
X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X
. . . X X . . . X X X . . . . X X X . . . . X X . . . X X . . X X . . . X . . .
. . . . . . . . X X . . . . . . . . . . . . X . . . . . . . . . X X . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . X X . . . . . . . . . . . . X . . . . . . . . . X X . . . . . .
. . . X X . . . X X X . . . . X X X . . . . X X . . . X X . . X X . . . X . . .
S X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X X G
""", alpha=1.0, max_iters=200)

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


def print_greedy_trace(q):
    s, visited = START, {START}
    for _ in range(ROWS * COLS * 2):
        s, _, done = step(s, int(q[s].argmax()))
        visited.add(s)
        if done:
            break
    for r in range(ROWS):
        line = []
        for c in range(COLS):
            cell = (r, c)
            if cell in CLIFF:
                line.append("X")
            elif cell == GOAL:
                line.append("G")
            elif cell == START:
                line.append("S")
            elif cell in visited:
                line.append("*")
            else:
                line.append(".")
        print("".join(line))


if __name__ == "__main__":
    history = run()
    q = history[-1]
    print(f"{ROWS}×{COLS}, {len(history) - 1} sweeps")
    print_greedy_trace(q)
    print("steps:", greedy_path(q).count("→"))
