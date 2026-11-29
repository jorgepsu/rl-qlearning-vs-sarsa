"""Tabular Q-learning vs. SARSA on Gymnasium CliffWalking-v1.

Reproduces the comparison in Sutton & Barto, Example 6.6 / Figure 6.4.

Usage:
    python src/cliff_walking.py                  # core reproduction (epsilon = 0.1)
    python src/cliff_walking.py --epsilons 0 0.05 0.1 0.2   # extension sweep
"""

import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

N_ROWS, N_COLS = 4, 12
ACTION_ARROWS = ["↑", "→", "↓", "←"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def epsilon_greedy(q_row, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(q_row)))
    best = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best))


def run(algorithm, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0, max_steps=1000):
    """Train one agent. Returns (sum of rewards per episode, final Q-table)."""
    env = gym.make("CliffWalking-v1", max_episode_steps=max_steps)
    rng = np.random.default_rng(seed)
    q = np.zeros((env.observation_space.n, env.action_space.n))
    episode_rewards = np.zeros(episodes)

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

    env.close()
    return episode_rewards, q


def greedy_path(q, max_steps=100):
    """Follow the greedy policy from the start cell; returns the visited cells."""
    row, col = N_ROWS - 1, 0
    path = [(row, col)]
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    for _ in range(max_steps):
        a = int(np.argmax(q[row * N_COLS + col]))
        row = min(max(row + moves[a][0], 0), N_ROWS - 1)
        col = min(max(col + moves[a][1], 0), N_COLS - 1)
        path.append((row, col))
        if (row, col) == (N_ROWS - 1, N_COLS - 1):
            break
        if row == N_ROWS - 1 and 0 < col < N_COLS - 1:
            break
    return path


def smooth(x, window=10):
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_learning_curves(curves, title, filename):
    plt.figure(figsize=(8, 4.5))
    for label, rewards in curves.items():
        mean = rewards.mean(axis=0)
        plt.plot(smooth(mean), label=label)
    plt.ylim(-100, 0)
    plt.xlabel("Episode")
    plt.ylabel("Sum of rewards during episode")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close()


def plot_paths(q_tables, filename):
    fig, axes = plt.subplots(len(q_tables), 1, figsize=(8, 2.2 * len(q_tables)))
    for ax, (label, q) in zip(np.atleast_1d(axes), q_tables.items()):
        grid = np.zeros((N_ROWS, N_COLS))
        grid[N_ROWS - 1, 1:N_COLS - 1] = -1
        ax.imshow(grid, cmap="Reds_r", vmin=-1.5, vmax=0)
        path = greedy_path(q)
        rows, cols = zip(*path)
        ax.plot(cols, rows, "o-", color="tab:blue", linewidth=2)
        ax.text(0, N_ROWS - 1, "S", ha="center", va="center", fontsize=12, weight="bold")
        ax.text(N_COLS - 1, N_ROWS - 1, "G", ha="center", va="center", fontsize=12, weight="bold")
        ax.set_title(f"{label}: learned greedy path")
        ax.set_xticks(np.arange(-0.5, N_COLS), minor=True)
        ax.set_yticks(np.arange(-0.5, N_ROWS), minor=True)
        ax.grid(which="minor", color="gray", linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.1])
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    for epsilon in args.epsilons:
        curves, q_tables = {}, {}
        for algorithm, label in [("sarsa", "SARSA"), ("q_learning", "Q-learning")]:
            runs = [run(algorithm, args.episodes, args.alpha, epsilon=epsilon, seed=s)
                    for s in range(args.seeds)]
            curves[label] = np.array([r for r, _ in runs])
            q_tables[label] = runs[0][1]
            last = curves[label][:, -100:].mean()
            print(f"eps={epsilon:<5} {label:<11} mean reward, last 100 episodes: {last:7.1f}")

        tag = f"eps{epsilon:g}"
        np.savez(RESULTS_DIR / f"rewards_{tag}.npz", **curves)
        plot_learning_curves(curves, f"CliffWalking, ε = {epsilon:g}, α = {args.alpha:g}, "
                             f"{args.seeds} seeds", f"learning_curves_{tag}.png")
        plot_paths(q_tables, f"paths_{tag}.png")


if __name__ == "__main__":
    main()
