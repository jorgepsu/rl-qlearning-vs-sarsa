# Q-Learning vs. SARSA on CliffWalking

RL Final Project, Fall 2026. Project #2 from the course workbook. The full workbook row is in [`docs/project-spec.md`](docs/project-spec.md).

## Goal

Reproduce the CliffWalking comparison from Sutton & Barto (*Reinforcement Learning: An Introduction*, 2nd ed., Example 6.6, Figure 6.4). Then extend it with an ε sweep on CliffWalking and on three harder 12-column maps.

## Protocol

α = 0.5, γ = 1, ε ∈ {0, 0.05, 0.1, 0.2, 0.3}, 500 episodes, 50 seeds. α is `--alpha` on `src/cliff_walking.py` (default 0.5), not a field on the map files.

| Map | Module |
|---|---|
| CliffWalking | `gym_cliff` |
| Jagged cliff | `jagged_cliff12` |
| Jagged both | `jagged_both12` |
| Knife edge | `knife_edge12` |

## How to Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Core reproduction (ε = 0.1)
.venv/bin/python src/cliff_walking.py

# Full ε sweep on one map
.venv/bin/python src/cliff_walking.py --map gym_cliff --epsilons 0 0.05 0.1 0.2 0.3

# Rebuild PNGs from npz
bash scripts/rebuild_plots.sh
bash scripts/rebuild_plots.sh results/2026-12-09_172607_gym_cliff

# Rebuild the results slides
.venv/bin/python slides/build_results_slides.py
```

## Project Layout

```
src/cliff_walking.py     Q-learning + SARSA training loop
src/plots.py             Learning curves and policy-evolution figures
src/grid.py              Layout parser + Gymnasium env
src/maps/                Four paper maps (layout strings only)
results/                 Paper npz + PNGs
slides/results.pptx      Final talk
slides/proposal.pdf      Proposal deck
docs/project-spec.md     Workbook row 2 + course timeline
```

## References

1. C. J. C. H. Watkins and P. Dayan, "Q-learning," *Machine Learning*, vol. 8, pp. 279–292, 1992.
2. G. A. Rummery and M. Niranjan, "On-line Q-learning using connectionist systems," Tech. Rep. CUED/F-INFENG/TR 166, Cambridge Univ., 1994. (Origin of SARSA)
3. R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018, Sec. 6.4–6.5.
4. Farama Foundation, *Gymnasium*, https://gymnasium.farama.org
