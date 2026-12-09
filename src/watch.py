"""Watch what an agent has learned after 1, 10, 50 and 500 training episodes.

Usage:
    python src/watch.py q_learning
    python src/watch.py sarsa
"""

import sys
import time

import numpy as np

from cliff_walking import ACTION_ARROWS, N_COLS, N_ROWS, run
from maps.gym_cliff import grid as gym_grid


def print_q_table(q):
    """The full Q-table on the grid. Each square shows its four values around it
    (up on top, left and right at the sides, down underneath) and its best move in the middle.
    The greedy action's value is in [brackets]. Ties keep every max value bracketed.
    S marks the start. Cliff (C) and goal (G) squares are never visited, so they have no values."""
    width = 15

    def fmt(v, is_best):
        s = f"{v:.0f}"
        return f"[{s}]" if is_best else s

    border = "+" + "+".join(["-" * width] * N_COLS) + "+"
    print(border)
    for r in range(N_ROWS):
        top, middle, bottom = [], [], []
        for c in range(N_COLS):
            values = q[r * N_COLS + c]
            if r == N_ROWS - 1 and c > 0:
                label = "G" if c == N_COLS - 1 else "C"
                top.append(" " * width)
                middle.append(label.center(width))
                bottom.append(" " * width)
                continue
            shown = np.round(values)
            best = shown.max()
            up, right, down, left = (fmt(v, v == best) for v in shown)
            arrow = ACTION_ARROWS[int(np.argmax(values))]
            top.append(up.center(width))
            middle.append(f"{left} {arrow} {right}".center(width))
            bottom.append(
                f"S {down}".center(width) if (r, c) == (N_ROWS - 1, 0) else down.center(width)
            )
        for line in (top, middle, bottom):
            print("|" + "|".join(line) + "|")
        print(border)


algorithm = sys.argv[1] if len(sys.argv) > 1 else "q_learning"

for episodes in [1, 10, 50, 500]:
    _, q, _, _ = run(algorithm, episodes=episodes, seed=0)
    print(f"\n{algorithm}: after {episodes} episodes of training")
    print_q_table(q)

    # The greedy policy can loop forever early in training, so cap the episode at 30 steps.
    env = gym_grid.make_env(render_mode="human", max_episode_steps=30)
    state, _ = env.reset()
    total, done, truncated = 0, False, False
    while not done:
        action = int(np.argmax(q[state]))
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
    print(f"  total reward {total:.0f}" + ("  (gave up after 30 steps)" if truncated else ""))
    time.sleep(1.5)
    env.close()
