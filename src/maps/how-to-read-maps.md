# How to read the maps

The layout is the `Grid("""...""")` string in each map file (spaces are ignored).

Files for the local 12-column runs:

- `gym_cliff.py`
- `jagged_cliff12.py`
- `jagged_both12.py`
- `knife_edge12.py`

## Legend

| Character | Meaning |
|---|---|
| `S` | start |
| `G` | goal (episode ends, reward −1) |
| `X` | cliff (reward −100, send back to start) |
| `.` | open (reward −1 per step) |

Row 0 is the top of the string. Column 0 is the left.

## Q-table index

State index in `q_history` = `row * ncols + col`.

Actions: `0` up, `1` right, `2` down, `3` left.

NPZ files are `<map>_eps{EE}_{N}_{kind}.npz`. See `results/naming-convention.md`.

## Result directory → map file

| Directory suffix | Map file |
|---|---|
| `_gym_cliff` | `gym_cliff.py` (CliffEnv) |
| `_gym_cliff_gymnasium` | `gym_cliff.py` (Farama CliffWalking-v1) |
| `_jagged_cliff12` | `jagged_cliff12.py` |
| `_jagged_both12` | `jagged_both12.py` |
| `_knife_edge12` | `knife_edge12.py` |
