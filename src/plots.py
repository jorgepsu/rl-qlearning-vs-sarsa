"""Figures for the CliffWalking Q-learning vs SARSA experiment."""

import matplotlib.pyplot as plt
import numpy as np

from cliff_walking import ACTION_ARROWS, first_reached_g_episode
from grid import MOVES


def fibonacci_snapshots(n_episodes):
    """Episode indices: 1, Fibonacci numbers ≤ n, and n."""
    if n_episodes < 1:
        return []
    snaps = {1, n_episodes}
    a, b = 1, 2
    while a <= n_episodes:
        snaps.add(a)
        a, b = b, a + b
    return sorted(snaps)


def greedy_fingerprint(q):
    """Per-state greedy mark as drawn: -1 = still tied, else argmax action."""
    out = np.empty(q.shape[0], dtype=np.int8)
    for s in range(q.shape[0]):
        if np.allclose(q[s], q[s, 0]):
            out[s] = -1
        else:
            out[s] = int(np.argmax(q[s]))
    return out


def greedy_reaches_g(q, spec, max_steps=None):
    """True if following argmax (breaking ties as · / no move) reaches G without cliffs."""
    if max_steps is None:
        max_steps = spec.rows * spec.cols * 2
    r, c = spec.start
    seen = set()
    for _ in range(max_steps):
        if (r, c) == spec.goal:
            return True
        if (r, c) in seen or (r, c) in spec.cliffs:
            return False
        seen.add((r, c))
        state = r * spec.cols + c
        if np.allclose(q[state], q[state, 0]):
            return False
        dr, dc = MOVES[int(np.argmax(q[state]))]
        r = min(max(r + dr, 0), spec.rows - 1)
        c = min(max(c + dc, 0), spec.cols - 1)
    return False


def first_greedy_reaches_g_episode(hist, spec):
    """1-based episode when the drawn greedy policy first walks S→G."""
    for i, q in enumerate(hist):
        if greedy_reaches_g(q, spec):
            return i + 1
    return None


def first_final_greedy_episode(hist):
    """1-based Fibonacci episode when drawn greedy marks first match the final Q."""
    final = greedy_fingerprint(hist[-1])
    for ep in fibonacci_snapshots(len(hist)):
        if np.array_equal(greedy_fingerprint(hist[ep - 1]), final):
            return ep
    return len(hist)


def policy_evolution_milestones(hist, spec, reached_seed0=None):
    """Return (end_episode, extra_snapshot_episodes).

    Upper edge is the first episode whose greedy policy reaches G. Also keep the
    first training hit of G (seed 0) when it exists. If neither ever happens,
    fall back to the first final-greedy Fibonacci episode.
    """
    extras = set()
    ends = []
    if reached_seed0 is not None:
        train_g = first_reached_g_episode(reached_seed0)
        if train_g is not None:
            extras.add(train_g)
            ends.append(train_g)
    policy_g = first_greedy_reaches_g_episode(hist, spec)
    if policy_g is not None:
        extras.add(policy_g)
        ends.append(policy_g)
    if ends:
        return max(ends), extras
    end = first_final_greedy_episode(hist)
    return end, extras


def trim_trailing_duplicate_policies(hist, snapshots):
    """Drop trailing Fibonacci panels whose drawn greedy marks match the previous panel."""
    if len(snapshots) <= 1:
        return snapshots
    greeds = [greedy_fingerprint(hist[min(ep, len(hist)) - 1]) for ep in snapshots]
    last = len(snapshots) - 1
    while last > 0 and np.array_equal(greeds[last], greeds[last - 1]):
        last -= 1
    return snapshots[: last + 1]


def smooth(x, window=10):
    return np.convolve(x, np.ones(window) / window, mode="valid")


def learning_curve_ylim(means):
    """Y-limits tight on the curves; include 0 only when data is near 0."""
    ymin = float(np.min(means))
    ymax = float(np.max(means))
    span = max(ymax - ymin, 1.0)
    pad = max(10.0, 0.1 * span)
    lo = ymin - pad
    # Include 0 only when the curve actually settles near 0 (textbook cliff ~−25/−50).
    if ymax >= -200.0:
        hi = 0.0
    else:
        hi = ymax + pad
    return lo, hi


def plot_learning_curves(curves, title, path):
    plt.figure(figsize=(8, 4.5))
    means = []
    for label, rewards in curves.items():
        mean = rewards.mean(axis=0)
        means.append(smooth(mean))
        plt.plot(means[-1], label=label)
    plt.ylim(*learning_curve_ylim(means))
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


def _seed0_reached(reached_g, label):
    if reached_g is None or label not in reached_g:
        return None
    row = reached_g[label]
    return row[0] if row.ndim > 1 else row


def _fmt_first_g(ep):
    return "never" if ep is None else f"ep {ep}"


def plot_policy_evolution(q_histories, path, spec, snapshots=None, reached_g=None,
                          map_label=None, epsilon=None, alpha=None):
    """Greedy action in every square after selected episodes (seed 0).

    Default snapshots are Fibonacci from episode 1 through the upper edge:
    first episode whose greedy policy reaches G (and the first training hit
    of G is force-included when it differs). If G is never reached, fall back
    to the first final-greedy Fibonacci episode and trim trailing duplicates.
    """
    labels = list(q_histories)
    first_train = {}
    first_greedy = {}
    if snapshots is None:
        ends = []
        extras = set()
        has_g_milestone = False
        for label in labels:
            hist = q_histories[label]
            seed0 = _seed0_reached(reached_g, label)
            first_train[label] = first_reached_g_episode(seed0) if seed0 is not None else None
            first_greedy[label] = first_greedy_reaches_g_episode(hist, spec)
            end, more = policy_evolution_milestones(hist, spec, seed0)
            ends.append(min(end, len(hist)))
            extras.update(ep for ep in more if ep <= len(hist))
            if more:
                has_g_milestone = True
        end = max(ends)
        snapshots = sorted(set(fibonacci_snapshots(end)) | extras)
        if not has_g_milestone:
            last_keep = 0
            for label in labels:
                trimmed = trim_trailing_duplicate_policies(q_histories[label], snapshots)
                last_keep = max(last_keep, snapshots.index(trimmed[-1]))
            snapshots = snapshots[: last_keep + 1]
    else:
        for label in labels:
            hist = q_histories[label]
            seed0 = _seed0_reached(reached_g, label)
            first_train[label] = first_reached_g_episode(seed0) if seed0 is not None else None
            first_greedy[label] = first_greedy_reaches_g_episode(hist, spec)

    subplot_w = max(2.15, spec.cols * 0.18)
    subplot_h = max(2.15, spec.rows * 0.4)
    fig, axes = plt.subplots(len(labels), len(snapshots),
                             figsize=(subplot_w * len(snapshots), subplot_h * len(labels)))
    # subplots squeezes length-1 dimensions; reshape so axes[i, j] always works.
    axes = np.asarray(axes).reshape(len(labels), len(snapshots))
    for i, label in enumerate(labels):
        hist = q_histories[label]
        for j, ep in enumerate(snapshots):
            ax = axes[i, j]
            _draw_policy(ax, hist[min(ep, len(hist)) - 1], spec)
            if i == 0:
                ax.set_title(f"ep {ep}", fontsize=10)
            if j == 0:
                ax.set_ylabel(
                    f"{label}\ntrain G {_fmt_first_g(first_train[label])}"
                    f"\ngreedy G {_fmt_first_g(first_greedy[label])}",
                    fontsize=9,
                )
    head = []
    if map_label is not None:
        head.append(str(map_label))
    if epsilon is not None:
        head.append(f"ε = {epsilon:g}")
    if alpha is not None:
        head.append(f"α = {alpha:g}")
    head.append("· = still tied")
    fig.suptitle("  ·  ".join(head), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
