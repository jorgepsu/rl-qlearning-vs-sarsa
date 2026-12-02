"""Deterministic cliff grid. A map is one character per cell (spaces ignored).

    S    start
    G    goal (episode ends, reward −1)
    X    cliff (reward −100, send back to start)
    .    empty
    A–Z  empty, named so you can look up Q-values with value(q, "D", "up")

Example:

    from grid import Grid
    m = Grid('''
        S . .
        . X .
        . . G
    ''')
    q = m.run()[-1]
    print(m.greedy_path(q))
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ACTIONS = ["up", "right", "down", "left"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]


class Grid:
    def __init__(self, layout, alpha=1.0, gamma=1.0, n_iters=None, tol=0.05, max_iters=50,
                 gym_id=None):
        rows = ["".join(line.split()) for line in layout.strip().splitlines()]
        rows = [row for row in rows if row]
        if not rows:
            raise ValueError("empty layout")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("all rows must have the same length")

        starts = [(r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "S"]
        goals = [(r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "G"]
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("layout needs exactly one S and one G")

        self.rows = len(rows)
        self.cols = width
        self.names = [list(row) for row in rows]
        self.start = starts[0]
        self.goal = goals[0]
        self.cliffs = frozenset(
            (r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "X"
        )
        self.states = [
            (r, c) for r in range(self.rows) for c in range(self.cols)
            if (r, c) not in self.cliffs and (r, c) != self.goal
        ]
        self.alpha = alpha
        self.gamma = gamma
        self.n_iters = n_iters
        self.tol = tol
        self.max_iters = max_iters
        self.gym_id = gym_id

    def square_id(self, state):
        return state[0] * self.cols + state[1]

    def make_env(self, max_episode_steps=1000, render_mode=None):
        if self.gym_id:
            kwargs = {"max_episode_steps": max_episode_steps}
            if render_mode is not None:
                kwargs["render_mode"] = render_mode
            return gym.make(self.gym_id, **kwargs)
        return CliffEnv(self, max_episode_steps=max_episode_steps, render_mode=render_mode)

    def step(self, state, action):
        r = min(max(state[0] + MOVES[action][0], 0), self.rows - 1)
        c = min(max(state[1] + MOVES[action][1], 0), self.cols - 1)
        if (r, c) in self.cliffs:
            return self.start, -100, False
        return (r, c), -1, (r, c) == self.goal

    def sweep(self, q, alpha=None, gamma=None, on_policy=False):
        """One synchronous update of every (state, action).

        on_policy=False: Q-learning (max). on_policy=True: SARSA with ε = 0
        (bootstrap Q(s′, argmax), which equals max when there are ties).
        """
        alpha = self.alpha if alpha is None else alpha
        gamma = self.gamma if gamma is None else gamma
        new_q = {s: v.copy() for s, v in q.items()}
        for s in self.states:
            for a in range(4):
                s2, reward, done = self.step(s, a)
                if done:
                    target = reward
                elif on_policy:
                    target = reward + gamma * q[s2][int(np.argmax(q[s2]))]
                else:
                    target = reward + gamma * q[s2].max()
                new_q[s][a] = q[s][a] + alpha * (target - q[s][a])
        return new_q

    def run(self, tol=None, max_iters=None, on_policy=False, n_iters=None, alpha=None, gamma=None):
        """Synchronous sweeps. Pass n_iters to run a fixed count; otherwise stop when Q is stable."""
        tol = self.tol if tol is None else tol
        max_iters = self.max_iters if max_iters is None else max_iters
        n_iters = self.n_iters if n_iters is None else n_iters
        alpha = self.alpha if alpha is None else alpha
        gamma = self.gamma if gamma is None else gamma
        q = {s: np.zeros(4) for s in self.states}
        history = [{s: v.copy() for s, v in q.items()}]
        fixed = n_iters is not None
        for _ in range(n_iters if fixed else max_iters):
            new_q = self.sweep(q, alpha=alpha, gamma=gamma, on_policy=on_policy)
            if not fixed and max(np.abs(new_q[s] - q[s]).max() for s in self.states) < tol:
                break
            q = new_q
            history.append({s: v.copy() for s, v in q.items()})
        return history

    def value(self, q, name, action):
        """Q-value for a square given by its letter and an action name, e.g. value(q, "D", "up")."""
        r = next(i for i, row in enumerate(self.names) if name in row)
        return q[(r, self.names[r].index(name))][ACTIONS.index(action)]

    def greedy_path(self, q):
        s, path = self.start, [self.names[self.start[0]][self.start[1]]]
        for _ in range(self.rows * self.cols * 2):
            s, _, done = self.step(s, int(np.argmax(q[s])))
            path.append(self.names[s[0]][s[1]])
            if done:
                break
        return " → ".join(path)

    def print_history(self, history, title):
        print(f"\n=== {title} ===")
        for i, q in enumerate(history):
            print(f"-- iteration {i}")
            for s in self.states:
                vals = "  ".join(f"{ACTIONS[a]:>5} {q[s][a]:7.1f}" for a in range(4))
                print(f"  {self.names[s[0]][s[1]]}: {vals}")
        print("greedy path:", self.greedy_path(history[-1]))


class CliffEnv(gym.Env):
    """Gymnasium wrapper around a Grid so cliff_walking.run can train on any map."""

    metadata = {"render_modes": []}

    def __init__(self, grid, max_episode_steps=1000, render_mode=None):
        super().__init__()
        self.grid = grid
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode  # no-op; Gymnasium CliffWalking uses this
        self.observation_space = spaces.Discrete(grid.rows * grid.cols)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self._cell = None
        self._steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._cell = self.grid.start
        self._steps = 0
        return self.grid.square_id(self._cell), {}

    def step(self, action):
        self._cell, reward, terminated = self.grid.step(self._cell, int(action))
        self._steps += 1
        truncated = (not terminated) and self._steps >= self.max_episode_steps
        return self.grid.square_id(self._cell), float(reward), terminated, truncated, {}
