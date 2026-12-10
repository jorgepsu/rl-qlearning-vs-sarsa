# Q-Learning vs. SARSA on CliffWalking

Paper experiment: α = 0.5, γ = 1, ε ∈ {0, 0.05, 0.1, 0.2, 0.3}, 500 episodes, 50 seeds.

Needs Python 3.10+. Run from this directory. About 5–10 minutes on a laptop. Each map writes `results/<timestamp>_<map>/`. Published arrays are already in:

- `results/2026-12-09_203954_gym_cliff`
- `results/2026-12-09_172704_jagged_cliff12`
- `results/2026-12-09_172813_jagged_both12`
- `results/2026-12-09_173002_knife_edge12`

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

for map in gym_cliff jagged_cliff12 jagged_both12 knife_edge12; do
  .venv/bin/python src/cliff_walking.py --map "$map" --epsilons 0 0.05 0.1 0.2 0.3
done
```
