# Project Spec — Row 2 of the RL Project Options Workbook

Copied from `RL_Project_Options_Recommended_Feasible_Set_Clean.xlsx` (Fall 2026).

| Field | Value |
|---|---|
| ID | 2 |
| Topic Area | Tabular Model-Free RL |
| Project / Paper | Q-Learning vs. SARSA |
| Reference URL | https://doi.org/10.1007/BF00992698 (Watkins & Dayan, "Q-learning," *Machine Learning*, 1992) |
| Compute | 🟢 Green — CPU |
| Course Complexity | Low |
| Typical Runtime | Minutes |
| Course-Sized Reproduction Task | Implement Q-learning and SARSA on the same small environment and compare learning and policy behavior. |
| Minimum Deliverable | Both algorithms + learning curves + final-policy comparison. |
| Possible Extensions | Vary ε; reward structure; stochasticity; cliff penalty; learning rate. |
| What You Need to Learn First | On-policy vs off-policy learning; TD target; ε-greedy. |
| Suggested LLM / AI Use | Use an LLM to explain the update difference, produce pseudocode/code, and then identify exactly where the targets differ. |
| Environment / Dataset | CliffWalking-v0 / FrozenLake-v1 / custom GridWorld |
| Scope Guardrail | Use tabular states; do not add neural networks. |
| Backup Plan | Use deterministic FrozenLake or a tiny custom grid. |

Note: Gymnasium 1.x renamed `CliffWalking-v0` to `CliffWalking-v1`. The environment is the same 4×12 grid.

## Course Timeline (tentative)

| Milestone | Date |
|---|---|
| Project selection | Oct 12, 2026 |
| Proposal / approval (5 min, 3–4 slides) | Oct 28, 2026 |
| Final presentations (10–15 min) | Nov 30 & Dec 2, 2026 |
| Final IEEE-format report + code | Dec 10, 2026 |
