# NPZ naming convention (local runs)

Directory: `results/YYYY-MM-DD_HHMMSS_<map>/`

`<map>` is the module name: `gym_cliff`, `jagged_cliff12`, `jagged_both12`, `knife_edge12`.

Gymnasium confidence runs (Farama `CliffWalking-v1`, not the experiment engine) use `_gym_cliff_gymnasium` instead of `_gym_cliff`.

## Filenames

`<map>_eps{EE}_{N}_{kind}.npz`

`<map>` is the same slug as the directory suffix (`gym_cliff`, `gym_cliff_gymnasium`, `jagged_cliff12`, …). Keep it in the file name so a loose npz still names its map.

`EE` is ε × 100, zero-padded two digits:

| EE | ε |
|---|---|
| `00` | 0 |
| `05` | 0.05 |
| `10` | 0.1 |
| `20` | 0.2 |
| `30` | 0.3 |

| N | kind | contents |
|---|---|---|
| `4` | `q_history` | Q after each episode, seed 0 only |
| `5` | `rewards` | per-episode return, all seeds |
| `6` | `reached_g` | True if that episode hit G |

Example: `jagged_cliff12_eps10_5_rewards.npz` is jagged_cliff12, ε = 0.1, rewards.

Gymnasium book/sweep check: `gym_cliff_gymnasium_eps10_5_rewards.npz`.

## Arrays inside every file

Keys (exact strings): `SARSA` and `Q-learning`.

| kind | shape | dtype |
|---|---|---|
| `rewards` | `(50, 500)` seeds × episodes | float64 |
| `reached_g` | `(50, 500)` seeds × episodes | bool |
| `q_history` | `(500, n_states, 4)` episodes × states × actions | float32 |

Actions: `0` up, `1` right, `2` down, `3` left. State index = `row * ncols + col`. See `src/maps/how-to-read-maps.md`.

```python
import numpy as np
data = np.load("jagged_cliff12_eps10_5_rewards.npz")
sarsa = data["SARSA"]       # (50, 500)
qlearn = data["Q-learning"]
```
