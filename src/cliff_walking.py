"""Tabular Q-learning vs. SARSA on Gymnasium CliffWalking-v1.

Reproduces the comparison in Sutton & Barto, Example 6.6 / Figure 6.4.

Usage:
    python src/cliff_walking.py                  # core reproduction (epsilon = 0.1)
    python src/cliff_walking.py --epsilons 0 0.05 0.1 0.2   # extension sweep
    python src/cliff_walking.py --map jagged_cliff          # same protocol, maps/jagged_cliff.py
    python src/cliff_walking.py --algorithm sarsa --epsilons 0.1 --run-dir results/run
    python src/cliff_walking.py --plot-only --run-dir results/run --map knife_edge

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
    "reached_g": (6, "npz"),
}
ALGORITHMS = [("sarsa", "SARSA"), ("q_learning", "Q-learning")]


def eps_code(epsilon):
    return f"eps{int(round(epsilon * 100)):02d}"


def artifact_name(epsilon, kind):
    seq, ext = _ARTIFACTS[kind]
    return f"{eps_code(epsilon)}_{seq}_{kind}.{ext}"


def partial_path(run_dir, epsilon, algorithm):
    return Path(run_dir) / f"{eps_code(epsilon)}_{algorithm}.npz"


def discover_epsilons(run_dir):
    run_dir = Path(run_dir)
    codes = {p.name[:5] for p in run_dir.glob("eps*_5_rewards.npz")}
    if not codes:
        codes = {p.name[:5] for p in run_dir.glob("eps*_sarsa.npz")}
    return sorted(int(code[3:]) / 100 for code in codes)


def load_plot_data(run_dir, epsilon):
    """Load curves, final Q, Q history, and optional reached-G flags for one ε.

    Prefers combined ``epsXX_5_rewards.npz`` + ``epsXX_4_q_history.npz``.
    Falls back to per-algorithm files from a cluster train job.
    """
    run_dir = Path(run_dir)
    rewards_path = run_dir / artifact_name(epsilon, "rewards")
    history_path = run_dir / artifact_name(epsilon, "q_history")
    reached_path = run_dir / artifact_name(epsilon, "reached_g")
    if rewards_path.exists() and history_path.exists():
        rewards = np.load(rewards_path)
        history = np.load(history_path)
        curves = {key: rewards[key] for key in rewards.files}
        q_histories = {key: history[key] for key in history.files}
        q_tables = {key: hist[-1] for key, hist in q_histories.items()}
        reached = {}
        if reached_path.exists():
            data = np.load(reached_path)
            reached = {key: data[key] for key in data.files}
        return curves, q_tables, q_histories, reached

    curves, q_tables, q_histories, reached = {}, {}, {}, {}
    missing = []
    for algorithm, label in ALGORITHMS:
        path = partial_path(run_dir, epsilon, algorithm)
        if not path.exists():
            missing.append(str(path))
            continue
        data = np.load(path)
        curves[label] = data["rewards"]
        q_tables[label] = data["q"]
        q_histories[label] = data["q_history"]
        if "reached_g" in data.files:
            reached[label] = data["reached_g"]
    if not curves:
        raise FileNotFoundError(
            "need combined rewards+q_history npz or per-algorithm npz; "
            f"missing {', '.join(missing)}"
        )
    return curves, q_tables, q_histories, reached


def first_reached_g_episode(reached_g):
    """1-based episode index of first G hit, or None if never."""
    hits = np.flatnonzero(reached_g)
    if len(hits) == 0:
        return None
    return int(hits[0]) + 1


def summarize_reached_g(reached_g):
    """Return (last-100 fraction, median first-G episode or None, n_never)."""
    last_frac = float(reached_g[:, -100:].mean())
    firsts = []
    n_never = 0
    for row in reached_g:
        ep = first_reached_g_episode(row)
        if ep is None:
            n_never += 1
        else:
            firsts.append(ep)
    median_first = int(np.median(firsts)) if firsts else None
    return last_frac, median_first, n_never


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
    """Train one agent.

    Returns (rewards, final Q-table, Q after each episode or None, reached_g).
    reached_g[ep] is True when that episode hit G (terminated), False if cancelled
    at the step cap (truncated).
    """
    env = env_fn() if env_fn is not None else GYM_GRID.make_env(
        max_episode_steps=max_steps)
    rng = np.random.default_rng(seed)
    # line belowbuilds the Q-table: 48 rows (states) by 4 columns (actions).
    # Every Q(s, a) starts at 0, then training fills it in.
    q = np.zeros((env.observation_space.n, env.action_space.n))
    episode_rewards = np.zeros(episodes)
    reached_g = np.zeros(episodes, dtype=bool)
    q_history = np.zeros((episodes, *q.shape), dtype=np.float32) if record_q else None

    for ep in range(episodes):
        state, _ = env.reset(seed=seed * 10_000 + ep)
        action = epsilon_greedy(q[state], epsilon, rng)
        total = 0.0
        done = False
        hit_goal = False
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
            hit_goal = terminated
            done = terminated or truncated
        episode_rewards[ep] = total
        reached_g[ep] = hit_goal
        if q_history is not None:
            q_history[ep] = q

    env.close()
    return episode_rewards, q, q_history, reached_g


def load_grid(module_name):
    name = module_name.removeprefix("maps.")
    return importlib.import_module(f"maps.{name}").grid


def train_algorithm(algorithm, label, epsilon, args, env_fn):
    runs = [run(algorithm, args.episodes, args.alpha, epsilon=epsilon, seed=s,
                max_steps=args.max_steps, record_q=(s == 0), env_fn=env_fn)
            for s in range(args.seeds)]
    rewards = np.array([r for r, _, _, _ in runs])
    reached = np.array([g for _, _, _, g in runs])
    last = rewards[:, -100:].mean()
    last_frac, median_first, n_never = summarize_reached_g(reached)
    first_txt = "never" if median_first is None else str(median_first)
    print(
        f"eps={epsilon:<5} {label:<11} mean reward, last 100 episodes: {last:7.1f}  "
        f"reached G last 100: {100 * last_frac:5.1f}%  "
        f"first G median: {first_txt}  never: {n_never}/{args.seeds}",
        flush=True,
    )
    return rewards, runs[0][1], runs[0][2], reached


def write_plots(run_dir, epsilon, curves, q_tables, q_histories, map_label, args, env_fn, grid,
                reached_g=None):
    from plots import plot_learning_curves, plot_paths, plot_policy_evolution

    np.savez(run_dir / artifact_name(epsilon, "rewards"), **curves)
    np.savez(run_dir / artifact_name(epsilon, "q_history"), **q_histories)
    if reached_g:
        np.savez(run_dir / artifact_name(epsilon, "reached_g"), **reached_g)
    n_seeds = next(iter(curves.values())).shape[0]
    plot_learning_curves(curves, f"{map_label}, ε = {epsilon:g}, α = {args.alpha:g}, "
                         f"{n_seeds} seeds",
                         run_dir / artifact_name(epsilon, "learning_curves"))
    plot_paths(q_tables, run_dir / artifact_name(epsilon, "paths"),
               epsilon=epsilon, env_fn=env_fn, spec=grid)
    plot_policy_evolution(q_histories, run_dir / artifact_name(epsilon, "policy_evolution"),
                          spec=grid)


def selected_algorithms(name):
    if name == "both":
        return list(ALGORITHMS)
    return [pair for pair in ALGORITHMS if pair[0] == name]


def main():
    import matplotlib
    matplotlib.use("Agg")

    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=1000,
                        help="Cancel episode if G is not reached within this many steps.")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilons", type=float, nargs="+", default=None)
    parser.add_argument("--algorithm", choices=["sarsa", "q_learning", "both"], default="both")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--plot-only", action="store_true",
                        help="Rebuild PNGs from npz files in --run-dir.")
    parser.add_argument("--map", default="gym_cliff",
                        help="maps/ module (gym_cliff, tiny_cliff, tiny_cliff4, jagged_cliff, jagged_both, knife_edge)")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    grid = load_grid(args.map)
    map_label = "CliffWalking" if args.map == "gym_cliff" else args.map
    run_dir = Path(args.run_dir) if args.run_dir else new_run_dir(args.map)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"writing {run_dir}", flush=True)

    def env_fn():
        return grid.make_env(max_episode_steps=args.max_steps)

    if args.plot_only:
        epsilons = args.epsilons if args.epsilons is not None else discover_epsilons(run_dir)
        if not epsilons:
            raise SystemExit(f"no npz files in {run_dir}")
        for epsilon in epsilons:
            curves, q_tables, q_histories, reached = load_plot_data(run_dir, epsilon)
            write_plots(run_dir, epsilon, curves, q_tables, q_histories,
                        map_label, args, env_fn, grid, reached_g=reached or None)
        return

    epsilons = args.epsilons if args.epsilons is not None else [0.1]
    algos = selected_algorithms(args.algorithm)
    for epsilon in epsilons:
        curves, q_tables, q_histories, reached_curves = {}, {}, {}, {}
        for algorithm, label in algos:
            rewards, q, q_history, reached = train_algorithm(
                algorithm, label, epsilon, args, env_fn)
            if args.algorithm == "both":
                curves[label] = rewards
                q_tables[label] = q
                q_histories[label] = q_history
                reached_curves[label] = reached
            else:
                np.savez(partial_path(run_dir, epsilon, algorithm),
                         rewards=rewards, q=q, q_history=q_history, reached_g=reached)
        if args.algorithm == "both":
            write_plots(run_dir, epsilon, curves, q_tables, q_histories,
                        map_label, args, env_fn, grid, reached_g=reached_curves)


if __name__ == "__main__":
    main()
