"""Tabular Q-learning vs. SARSA on Gymnasium CliffWalking-v1.

Reproduces the comparison in Sutton & Barto, Example 6.6 / Figure 6.4.

Usage:
    python src/cliff_walking.py                  # core reproduction (epsilon = 0.1)
    python src/cliff_walking.py --epsilons 0 0.05 0.1 0.2   # extension sweep
    python src/cliff_walking.py --map jagged_cliff          # same protocol, maps/jagged_cliff.py

Each run writes results/<timestamp>_<map>/ and points results/latest at it.
Filenames sort by ε (eps00, eps05, eps10, …) then by figure (1 curves, 2 paths, 3 policy).
"""

import argparse
import importlib
from datetime import datetime
from pathlib import Path

import numpy as np

from maps.gym_cliff import grid as GYM_GRID

N_ROWS, N_COLS = GYM_GRID.rows, GYM_GRID.cols
ACTION_ARROWS = ["↑", "→", "↓", "←"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Sort key: epsilon (hundredths, zero-padded) then figure order.
_ARTIFACTS = {
    "learning_curves": (1, "png"),
    "paths": (2, "png"),
    "policy_evolution": (3, "png"),
    "q_history": (4, "npz"),
    "rewards": (5, "npz"),
}


def eps_code(epsilon):
    return f"eps{int(round(epsilon * 100)):02d}"


def artifact_name(epsilon, kind):
    seq, ext = _ARTIFACTS[kind]
    return f"{eps_code(epsilon)}_{seq}_{kind}.{ext}"


def new_run_dir(map_slug):
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = RESULTS_DIR / f"{stamp}_{map_slug}"
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = RESULTS_DIR / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir.name, target_is_directory=True)
    return run_dir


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
        max_steps=1000, record_q=False, env_fn=None):
    """Train one agent. Returns (rewards, final Q-table, Q after each episode or None)."""
    env = env_fn() if env_fn is not None else GYM_GRID.make_env(
        max_episode_steps=max_steps)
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


def load_grid(module_name):
    name = module_name.removeprefix("maps.")
    return importlib.import_module(f"maps.{name}").grid


def main():
    from plots import plot_learning_curves, plot_paths, plot_policy_evolution

    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.1])
    parser.add_argument("--map", default="gym_cliff",
                        help="maps/ module (gym_cliff, tiny_cliff, tiny_cliff4, jagged_cliff, jagged_both, knife_edge)")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    grid = load_grid(args.map)
    map_label = "CliffWalking" if args.map == "gym_cliff" else args.map
    run_dir = new_run_dir(args.map)
    print(f"writing {run_dir}")

    def env_fn():
        return grid.make_env()

    for epsilon in args.epsilons:
        curves, q_tables, q_histories = {}, {}, {}
        for algorithm, label in [("sarsa", "SARSA"), ("q_learning", "Q-learning")]:
            runs = [run(algorithm, args.episodes, args.alpha, epsilon=epsilon, seed=s,
                        record_q=(s == 0), env_fn=env_fn)
                    for s in range(args.seeds)]
            curves[label] = np.array([r for r, _, _ in runs])
            q_tables[label] = runs[0][1]
            q_histories[label] = runs[0][2]
            last = curves[label][:, -100:].mean()
            print(f"eps={epsilon:<5} {label:<11} mean reward, last 100 episodes: {last:7.1f}")

        np.savez(run_dir / artifact_name(epsilon, "rewards"), **curves)
        np.savez(run_dir / artifact_name(epsilon, "q_history"), **q_histories)
        plot_learning_curves(curves, f"{map_label}, ε = {epsilon:g}, α = {args.alpha:g}, "
                             f"{args.seeds} seeds",
                             run_dir / artifact_name(epsilon, "learning_curves"))
        plot_paths(q_tables, run_dir / artifact_name(epsilon, "paths"),
                   epsilon=epsilon, env_fn=env_fn, spec=grid)
        plot_policy_evolution(q_histories, run_dir / artifact_name(epsilon, "policy_evolution"),
                              spec=grid)


if __name__ == "__main__":
    main()
