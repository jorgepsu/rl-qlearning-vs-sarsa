"""Deterministic cliff grid. A map is one character per cell (spaces ignored).

    S    start
    G    goal (episode ends, reward −1)
    X    cliff (reward −100, send back to start)
    .    empty
"""

import gymnasium as gym
from gymnasium import spaces

ACTIONS = ["up", "right", "down", "left"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]


class Grid:
    def __init__(self, layout, gym_id=None):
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
