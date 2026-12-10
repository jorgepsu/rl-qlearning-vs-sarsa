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
from grid import Grid

grid = Grid("""
. . . . . . . . . . . .
. . . . . . . . . . . .
. . . . . . . . . . . .
S X X X X X X X X X X G
""", gym_id="CliffWalking-v1")
