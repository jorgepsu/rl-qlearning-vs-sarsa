"""Tabular Q-learning vs. SARSA on Gymnasium CliffWalking-v1.

Reproduces the comparison in Sutton & Barto, Example 6.6 / Figure 6.4.

Usage:
    python src/cliff_walking.py                  # core reproduction (epsilon = 0.1)
    python src/cliff_walking.py --epsilons 0 0.05 0.1 0.2   # extension sweep
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

N_ROWS, N_COLS = 4, 12
ACTION_ARROWS = ["↑", "→", "↓", "←"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def epsilon_greedy(q_row, epsilon, rng):
    """Pick an action for one state.

    With probability epsilon, return a random action. Otherwise return the
    action with the highest Q-value in q_row (random among ties).

    Args:
        q_row: Q-values for the current state (one row of the Q-table).
            This row corresponds to one square on the grid.
            The length of the row is the number of actions.
        epsilon: probability of taking a random action.
        rng: NumPy random generator used for the explore/exploit choice
            and for breaking ties.

    Returns:
        Integer action index: 0 up, 1 right, 2 down, 3 left.
    """
    if rng.random() < epsilon:
        return int(rng.integers(len(q_row)))
    best = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best))


def run(algorithm, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0,
        max_steps=1000, record_q=False):
    """Train one agent. Returns (rewards, final Q-table, Q after each episode or None)."""
    env = gym.make("CliffWalking-v1", max_episode_steps=max_steps)
    rng = np.random.default_rng(seed)
    # line belowbuilds the Q-table: 48 rows (states) by 4 columns (actions).
    # Every Q(s, a) starts at 0, then training fills it in.
    q = np.zeros((env.observation_space.n, env.action_space.n))
    episode_rewards = np.zeros(episodes)
    q_history = np.zeros((episodes, *q.shape), dtype=np.float32) if record_q else None

    for ep in range(episodes):
        state, _ = env.reset(seed=seed * 10_000 + ep)
        action = epsilon_greedy(q[state], epsilon, rng)
        total = 0.0
        done = False
        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            next_action = epsilon_greedy(q[next_state], epsilon, rng)

            if terminated:
                target = reward
            elif algorithm == "q_learning":
                target = reward + gamma * q[next_state].max()
            elif algorithm == "sarsa":
                target = reward + gamma * q[next_state, next_action]
            else:
                raise ValueError(algorithm)

            q[state, action] += alpha * (target - q[state, action])
            state, action = next_state, next_action
            done = terminated or truncated
        episode_rewards[ep] = total
        if q_history is not None:
            q_history[ep] = q

    env.close()
    return episode_rewards, q, q_history


def main():
    from plots import plot_learning_curves, plot_paths, plot_policy_evolution

    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.1])
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    for epsilon in args.epsilons:
        curves, q_tables, q_histories = {}, {}, {}
        for algorithm, label in [("sarsa", "SARSA"), ("q_learning", "Q-learning")]:
            runs = [run(algorithm, args.episodes, args.alpha, epsilon=epsilon, seed=s,
                        record_q=(s == 0))
                    for s in range(args.seeds)]
            curves[label] = np.array([r for r, _, _ in runs])
            q_tables[label] = runs[0][1]
            q_histories[label] = runs[0][2]
            last = curves[label][:, -100:].mean()
            print(f"eps={epsilon:<5} {label:<11} mean reward, last 100 episodes: {last:7.1f}")

        tag = f"eps{epsilon:g}"
        np.savez(RESULTS_DIR / f"rewards_{tag}.npz", **curves)
        np.savez(RESULTS_DIR / f"q_history_{tag}.npz", **q_histories)
        plot_learning_curves(curves, f"CliffWalking, ε = {epsilon:g}, α = {args.alpha:g}, "
                             f"{args.seeds} seeds", f"learning_curves_{tag}.png")
        plot_paths(q_tables, f"paths_{tag}.png", epsilon=epsilon)
        plot_policy_evolution(q_histories, f"policy_evolution_{tag}.png")


if __name__ == "__main__":
    main()
