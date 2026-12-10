"""One-cell ridge between cliffs at original CliffWalking width: 5×12.

Bottom wall before G forces the ridge; no straight corridor to the goal.

    XXXXXXXXXXXX
    XXXXXXX....X
    S....XX.XX.X
    XXXX....XX.G
    XXXXXXXXXXXX
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grid import Grid

grid = Grid("""
X X X X X X X X X X X X
X X X X X X X . . . . X
S . . . . X X . X X . X
X X X X . . . . X X . G
X X X X X X X X X X X X
""")
