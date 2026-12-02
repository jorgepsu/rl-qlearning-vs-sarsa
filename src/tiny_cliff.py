"""Iteration-by-iteration Q-tables on a tiny deterministic 3x3 cliff.

    row 0:  A  B  C
    row 1:  D  E  F
    row 2:  S  X  G      X = cliff (-100, back to S), G = goal (episode ends)

Q-learning sweeps: each iteration updates every (state, action) once, using the previous table.
Settings chosen for fastest convergence in a deterministic world: alpha = 1 (the reward for a
move never changes, so the update can copy the target), gamma = 1, Q starts at 0.
"""

import numpy as np

ROWS, COLS = 3, 3
NAMES = [["A", "B", "C"], ["D", "E", "F"], ["S", "X", "G"]]
ACTIONS = ["up", "right", "down", "left"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
START, CLIFF, GOAL = (2, 0), (2, 1), (2, 2)
STATES = [(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in (CLIFF, GOAL)]


def square_id(state):
    return state[0] * COLS + state[1]


def step(state, action):
    r = min(max(state[0] + MOVES[action][0], 0), ROWS - 1)
    c = min(max(state[1] + MOVES[action][1], 0), COLS - 1)
    if (r, c) == CLIFF:
        return START, -100, False
    return (r, c), -1, (r, c) == GOAL


def sweep(q, alpha=1.0, gamma=1.0, on_policy=False):
    """One synchronous update of every (state, action).

    on_policy=False: Q-learning (max). on_policy=True: SARSA with ε = 0
    (bootstrap Q(s′, argmax), which equals max when there are ties).
    """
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


def run(tol=0.05, max_iters=50, on_policy=False, n_iters=None, alpha=1.0, gamma=1.0):
    q = {s: np.zeros(4) for s in STATES}
    history = [{s: v.copy() for s, v in q.items()}]
    steps = n_iters if n_iters is not None else max_iters
    for _ in range(steps):
        new_q = sweep(q, alpha=alpha, gamma=gamma, on_policy=on_policy)
        if n_iters is None and max(np.abs(new_q[s] - q[s]).max() for s in STATES) < tol:
            break
        q = new_q
        history.append({s: v.copy() for s, v in q.items()})
    return history


def value(q, name, action):
    """Q-value for a square given by its letter and an action name, e.g. value(q, "D", "up")."""
    r = next(i for i, row in enumerate(NAMES) if name in row)
    return q[(r, NAMES[r].index(name))][ACTIONS.index(action)]


def greedy_path(q):
    s, path = START, [NAMES[START[0]][START[1]]]
    for _ in range(10):
        s, _, done = step(s, int(np.argmax(q[s])))
        path.append(NAMES[s[0]][s[1]])
        if done:
            break
    return " → ".join(path)


def print_history(history, title):
    print(f"\n=== {title} ===")
    for i, q in enumerate(history):
        print(f"-- iteration {i}")
        for s in STATES:
            vals = "  ".join(f"{ACTIONS[a]:>5} {q[s][a]:7.1f}" for a in range(4))
            print(f"  {NAMES[s[0]][s[1]]}: {vals}")
    print("greedy path:", greedy_path(history[-1]))


if __name__ == "__main__":
    print_history(run(), "Q-learning")
