"""Figures for the CliffWalking Q-learning vs SARSA experiment."""

import matplotlib.pyplot as plt
import numpy as np

from cliff_walking import ACTION_ARROWS, epsilon_greedy
from grid import MOVES


def epsilon_greedy_episode(q, epsilon, rng, env_fn, spec):
    """One episode with the same ε-greedy policy used in training.

    Returns path segments. A fall is drawn into the cliff cell, then a new
    segment starts at S so the teleport is not drawn as a walk across the cliff.
    """
    env = env_fn()
    state, _ = env.reset()
    segments = []
    current = [divmod(int(state), spec.cols)]
    action = epsilon_greedy(q[int(state)], epsilon, rng)
    done = False
    while not done:
        next_state, reward, terminated, truncated, _ = env.step(action)
        cell = divmod(int(next_state), spec.cols)
        if reward <= -100:
            r, c = current[-1]
            cliff = (
                min(max(r + MOVES[action][0], 0), spec.rows - 1),
                min(max(c + MOVES[action][1], 0), spec.cols - 1),
            )
            current.append(cliff)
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


def plot_learning_curves(curves, title, path):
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
    plt.savefig(path, dpi=200)
    plt.close()


def _paint_cliffs(ax, spec):
    grid = np.zeros((spec.rows, spec.cols))
    for r, c in spec.cliffs:
        grid[r, c] = -1
    ax.imshow(grid, cmap="Reds_r", vmin=-1.5, vmax=0)
    ax.set_xticks(np.arange(-0.5, spec.cols), minor=True)
    ax.set_yticks(np.arange(-0.5, spec.rows), minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(which="both", length=0)


def _draw_policy(ax, q, spec):
    """Draw the greedy action in each square. A dot means all four Q-values are still tied."""
    _paint_cliffs(ax, spec)
    fontsize = 9 if spec.cols <= 12 else 6
    for state in range(q.shape[0]):
        row, col = divmod(state, spec.cols)
        if (row, col) in spec.cliffs:
            continue
        if (row, col) == spec.goal:
            ax.text(col, row, "G", ha="center", va="center", fontsize=fontsize, weight="bold")
            continue
        if np.allclose(q[state], q[state, 0]):
            mark = "·"
        else:
            mark = ACTION_ARROWS[int(np.argmax(q[state]))]
        if (row, col) == spec.start:
            mark = "S" if mark == "·" else mark
        ax.text(col, row, mark, ha="center", va="center", fontsize=fontsize)


def plot_policy_evolution(q_histories, path, spec, snapshots=(1, 5, 10, 25, 50, 100, 500)):
    """Greedy action in every square after selected episodes (seed 0)."""
    labels = list(q_histories)
    subplot_w = max(2.15, spec.cols * 0.18)
    subplot_h = max(2.15, spec.rows * 0.4)
    fig, axes = plt.subplots(len(labels), len(snapshots),
                             figsize=(subplot_w * len(snapshots), subplot_h * len(labels)))
    axes = np.atleast_2d(axes)
    for i, label in enumerate(labels):
        hist = q_histories[label]
        for j, ep in enumerate(snapshots):
            ax = axes[i, j]
            _draw_policy(ax, hist[min(ep, len(hist)) - 1], spec)
            if i == 0:
                ax.set_title(f"ep {ep}", fontsize=10)
            if j == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.suptitle("Greedy action per square  ·  · = still tied", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_paths(q_tables, path, spec, env_fn, epsilon=0.0, n_rollouts=8, seed=0):
    """Plot n_rollouts episodes using the same ε as training."""
    fig_w = max(8.0, spec.cols * 0.35)
    fig_h = max(2.2, spec.rows * 0.5) * len(q_tables)
    fig, axes = plt.subplots(len(q_tables), 1, figsize=(fig_w, fig_h))
    for ax, (label, q) in zip(np.atleast_1d(axes), q_tables.items()):
        _paint_cliffs(ax, spec)
        for i in range(n_rollouts):
            rng = np.random.default_rng(seed * 1_000 + i)
            for segment in epsilon_greedy_episode(q, epsilon, rng, env_fn, spec):
                rows, cols = zip(*segment)
                ax.plot(cols, rows, "-", color="tab:blue", alpha=0.45, linewidth=1.8)
        sr, sc = spec.start
        gr, gc = spec.goal
        ax.text(sc, sr, "S", ha="center", va="center", fontsize=12, weight="bold")
        ax.text(gc, gr, "G", ha="center", va="center", fontsize=12, weight="bold")
        ax.set_title(f"{label}: {n_rollouts} episodes, ε = {epsilon:g}")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
