"""Figures for the CliffWalking Q-learning vs SARSA experiment."""

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from cliff_walking import ACTION_ARROWS, N_COLS, N_ROWS, RESULTS_DIR, epsilon_greedy


def epsilon_greedy_episode(q, epsilon, rng, max_steps=200):
    """One episode with the same ε-greedy policy used in training.

    Returns path segments. A new segment starts after a fall so the plot
    does not draw a line across the cliff.
    """
    env = gym.make("CliffWalking-v1", max_episode_steps=max_steps)
    state, _ = env.reset()
    segments = []
    current = [divmod(int(state), N_COLS)]
    action = epsilon_greedy(q[int(state)], epsilon, rng)
    done = False
    while not done:
        next_state, reward, terminated, truncated, _ = env.step(action)
        cell = divmod(int(next_state), N_COLS)
        if reward <= -100:
            segments.append(current)
            current = [cell]
        else:
            current.append(cell)
        action = epsilon_greedy(q[int(next_state)], epsilon, rng)
        done = terminated or truncated
    segments.append(current)
    env.close()
    return segments


def smooth(x, window=10):
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_learning_curves(curves, title, filename):
    plt.figure(figsize=(8, 4.5))
    means = []
    for label, rewards in curves.items():
        mean = rewards.mean(axis=0)
        means.append(smooth(mean))
        plt.plot(means[-1], label=label)
    lo = min(-100.0, float(np.min(means)) - 10.0)
    plt.ylim(lo, 0)
    plt.xlabel("Episode")
    plt.ylabel("Sum of rewards during episode")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close()


def _draw_policy(ax, q):
    """Draw the greedy action in each square. A dot means all four Q-values are still tied."""
    grid = np.zeros((N_ROWS, N_COLS))
    grid[N_ROWS - 1, 1:N_COLS - 1] = -1
    ax.imshow(grid, cmap="Reds_r", vmin=-1.5, vmax=0)
    for state in range(q.shape[0]):
        row, col = divmod(state, N_COLS)
        if row == N_ROWS - 1 and 0 < col < N_COLS - 1:
            continue
        if (row, col) == (N_ROWS - 1, N_COLS - 1):
            ax.text(col, row, "G", ha="center", va="center", fontsize=9, weight="bold")
            continue
        if np.allclose(q[state], q[state, 0]):
            mark = "·"
        else:
            mark = ACTION_ARROWS[int(np.argmax(q[state]))]
        if (row, col) == (N_ROWS - 1, 0):
            mark = "S" if mark == "·" else mark
        ax.text(col, row, mark, ha="center", va="center", fontsize=9)
    ax.set_xticks(np.arange(-0.5, N_COLS), minor=True)
    ax.set_yticks(np.arange(-0.5, N_ROWS), minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(which="both", length=0)


def plot_policy_evolution(q_histories, filename, snapshots=(1, 5, 10, 25, 50, 100, 500)):
    """Greedy action in every square after selected episodes (seed 0)."""
    labels = list(q_histories)
    fig, axes = plt.subplots(len(labels), len(snapshots),
                             figsize=(2.15 * len(snapshots), 2.15 * len(labels)))
    axes = np.atleast_2d(axes)
    for i, label in enumerate(labels):
        hist = q_histories[label]
        for j, ep in enumerate(snapshots):
            ax = axes[i, j]
            _draw_policy(ax, hist[min(ep, len(hist)) - 1])
            if i == 0:
                ax.set_title(f"ep {ep}", fontsize=10)
            if j == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.suptitle("Greedy action per square  ·  · = still tied", fontsize=12)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close()


def plot_paths(q_tables, filename, epsilon=0.0, n_rollouts=8, seed=0):
    """Plot n_rollouts episodes using the same ε as training."""
    fig, axes = plt.subplots(len(q_tables), 1, figsize=(8, 2.2 * len(q_tables)))
    for ax, (label, q) in zip(np.atleast_1d(axes), q_tables.items()):
        grid = np.zeros((N_ROWS, N_COLS))
        grid[N_ROWS - 1, 1:N_COLS - 1] = -1
        ax.imshow(grid, cmap="Reds_r", vmin=-1.5, vmax=0)
        for i in range(n_rollouts):
            rng = np.random.default_rng(seed * 1_000 + i)
            for segment in epsilon_greedy_episode(q, epsilon, rng):
                rows, cols = zip(*segment)
                ax.plot(cols, rows, "-", color="tab:blue", alpha=0.45, linewidth=1.8)
        ax.text(0, N_ROWS - 1, "S", ha="center", va="center", fontsize=12, weight="bold")
        ax.text(N_COLS - 1, N_ROWS - 1, "G", ha="center", va="center", fontsize=12, weight="bold")
        ax.set_title(f"{label}: {n_rollouts} episodes, ε = {epsilon:g}")
        ax.set_xticks(np.arange(-0.5, N_COLS), minor=True)
        ax.set_yticks(np.arange(-0.5, N_ROWS), minor=True)
        ax.grid(which="minor", color="gray", linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close()
