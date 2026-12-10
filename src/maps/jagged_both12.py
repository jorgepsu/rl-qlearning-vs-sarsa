"""Jagged cliff on top and bottom at original CliffWalking width: 7×12.

S and G on the bottom row.

    XXXXXXXXXXXX
    .XX.XX.XX.X.
    ...XX...X...
    ............
    ...XX...X...
    .XX.XX.XX.X.
    SXXXXXXXXXXG
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grid import Grid

grid = Grid("""
X X X X X X X X X X X X
. X X . X X . X X . X .
. . . X X . . . X . . .
. . . . . . . . . . . .
. . . X X . . . X . . .
. X X . X X . X X . X .
S X X X X X X X X X X G
""")
