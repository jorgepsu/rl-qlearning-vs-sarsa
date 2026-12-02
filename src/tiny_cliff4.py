"""Synchronous Q-learning vs SARSA (ε = 0) on a 4×4 cliff.

    row 0:  .  .  .  .
    row 1:  .  .  .  .
    row 2:  .  .  .  .
    row 3:  S  X  X  G      X = cliff (−100, back to S)

Edge path S → up → right → right → right → down → G is 5 steps (−5).
"""

import numpy as np

ROWS, COLS = 4, 4
ACTIONS = ["up", "right", "down", "left"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
START, GOAL = (3, 0), (3, 3)
CLIFF = frozenset({(3, 1), (3, 2)})
STATES = [(r, c) for r in range(ROWS) for c in range(COLS)
          if (r, c) not in CLIFF and (r, c) != GOAL]


def step(state, action):
    r = min(max(state[0] + MOVES[action][0], 0), ROWS - 1)
    c = min(max(state[1] + MOVES[action][1], 0), COLS - 1)
    if (r, c) in CLIFF:
        return START, -100, False
    return (r, c), -1, (r, c) == GOAL


def square_id(state):
    return state[0] * COLS + state[1]


def sweep(q, alpha=0.5, gamma=1.0, on_policy=False):
    new_q = {s: v.copy() for s, v in q.items()}
    for s in STATES:
        for a in range(4):
            s2, reward, done = step(s, a)
            if done:
                target = reward
            elif on_policy:
                target = reward + gamma * q[s2][int(np.argmax(q[s2]))]
            else:
                target = reward + gamma * q[s2].max()
            new_q[s][a] = q[s][a] + alpha * (target - q[s][a])
    return new_q


def run(n_iters=4, on_policy=False, alpha=0.5, gamma=1.0):
    """α = 0.5, γ = 1 match src/cliff_walking.py."""
    q = {s: np.zeros(4) for s in STATES}
    history = [{s: v.copy() for s, v in q.items()}]
    for _ in range(n_iters):
        q = sweep(q, alpha=alpha, gamma=gamma, on_policy=on_policy)
        history.append({s: v.copy() for s, v in q.items()})
    return history
