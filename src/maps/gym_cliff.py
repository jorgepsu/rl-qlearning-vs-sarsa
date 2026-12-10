"""4×12 CliffWalking layout (Sutton & Barto Example 6.6).

    row 0:  .  .  .  .  .  .  .  .  .  .  .  .
    row 1:  .  .  .  .  .  .  .  .  .  .  .  .
    row 2:  .  .  .  .  .  .  .  .  .  .  .  .
    row 3:  S  X  X  X  X  X  X  X  X  X  X  G

Training uses CliffEnv unless --engine gymnasium.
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
""")
