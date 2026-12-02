# Q-Learning vs. SARSA

**On-policy vs. off-policy learning on CliffWalking**

Jorge Prado · RL Final Project Proposal · Fall 2026

---

## Why I Chose This Project

### Why this project

- Encopasses several topics we have learned in class so far into a concrete use case
- It isolates one core RL idea: on-policy vs. off-policy learning
- Q-learning is off-policy because its equation uses $\max_a Q(s', a)$, rather than the action actually taken.
- SARSA is on-policy because its equation uses $Q(s', a')$, updating values based on the exact action $a'$ selected by its current exploratory policy.
- The two methods differ by one term in one equation, yet learn very different paths

### Update equations

SARSA (on-policy):

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \cdot Q(s', a') - Q(s, a) \right]$$

Q-learning (off-policy):

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \cdot \max_a Q(s', a) - Q(s, a) \right]$$

$s'$ = next square, $a'$ = next move actually taken, $\max_a Q(s', a)$ = value of the best move from $s'$, $\alpha$ = learning rate, $\gamma$ = discount

### How each method uses $\varepsilon$

- Both methods choose moves based on probability of $\varepsilon$, then based on best Q value from Q table.
- The difference is in how the look-ahead updates the Q value

---

## The Problem: Walking Along a Cliff

### Setup (Sutton & Barto, Ex. 6.6)

- **State:** grid cell ($4 \times 12 = 48$ states)
- **Actions:** up, down, left, right
- **Reward:** $-1$ per step, $-100$ for falling off the cliff (back to start)
- **Q-table:** $Q(\text{state}, \text{action})$ = expected total future reward
- **Policy:** $\varepsilon$-greedy — best action, except a random one with probability $\varepsilon = 0.1$

### Update equations

**Q-learning:**

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \cdot \max_a Q(s', a) - Q(s, a) \right]$$

$s'$ = next square, $a'$ = next move actually taken, $\max_a Q(s', a)$ = value of the best move from $s'$; $\alpha$ = learning rate, $\gamma$ = discount (1 here)

```
Q-learning: expected path (edge)
+---+---+---+---+---+---+---+---+---+---+---+---+
|   |   |   |   |   |   |   |   |   |   |   |   |
+---+---+---+---+---+---+---+---+---+---+---+---+
|   |   |   |   |   |   |   |   |   |   |   |   |
+---+---+---+---+---+---+---+---+---+---+---+---+
| ->| ->| ->| ->| ->| ->| ->| ->| ->| ->| ->| v |
+---+---+---+---+---+---+---+---+---+---+---+---+
| S |  C L I F F                            | G |
+---+---+---+---+---+---+---+---+---+---+---+---+

SARSA: expected path (safe)
+---+---+---+---+---+---+---+---+---+---+---+---+
| ->| ->| ->| ->| ->| ->| ->| ->| ->| ->| ->| v |
+---+---+---+---+---+---+---+---+---+---+---+---+
| ^ |   |   |   |   |   |   |   |   |   |   | v |
+---+---+---+---+---+---+---+---+---+---+---+---+
| ^ |   |   |   |   |   |   |   |   |   |   | v |
+---+---+---+---+---+---+---+---+---+---+---+---+
| S |  C L I F F                            | G |
+---+---+---+---+---+---+---+---+---+---+---+---+
```

**The paper's fundamental question:** If an agent learns only from trial and error, with no map of the world, is Q-learning guaranteed to end up with the truly optimal values, and therefore the best possible policy?

---

## Q-Learning: How One Update Works

Tiny $3 \times 3$ version of the cliff (the real grid is $4 \times 12$). Values from the next slide's table, iteration $2 \to 3$; $\alpha = 1$, $\gamma = 1$.

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \cdot \max_a Q(s', a) - Q(s, a) \right]$$

```
Q-learning always uses the best next move
+---------+---------+---------+
| A       | B       | C       |
|         |   -2    |         |
+---------+---------+---------+
| D = s   | E = s'  | F       |
|  right, |   ->    |   -2    |
|  r = -1 |         |         |
+---------+---------+---------+
| S       | cliff   | G       |
|         |  -101   |         |
+---------+---------+---------+
```

1. Agent is in D, moves right, gets $r = -1$, lands in E. Old $Q(D, \text{right}) = -2$
2. Values of every move from E: up $-2$, right $-2$, left $-2$, down (cliff) $-101$
3. Q-learning uses the BEST one: $\max_a Q(E, a) = -2$
4. Substitute into the equation:

$$Q(D, \text{right}) = -2 + 1 \times \left[ -1 + 1 \times (-2) - (-2) \right] = -3$$

### Result

The cliff value ($-101$) is never used, even when the next move is random. Squares next to the cliff stay cheap, so Q-learning keeps the shortest path, along the edge.

---

## SARSA: How One Update Works

Same tiny grid, values from the finished table (iteration 5); $\alpha = 0.5$, $\gamma = 1$.

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \cdot Q(s', a') - Q(s, a) \right]$$

```
SARSA uses the next move it actually takes
+---------+---------+---------+
| A       | B       | C       |
|         |   -4    |         |
+---------+---------+---------+
| D = s   | E = s'  | F       |
|  right, |   ->    |   -2    |
|  r = -1 |         |         |
+---------+---------+---------+
| S       | cliff   | G       |
|         |  -104   |         |
+---------+---------+---------+
```

1. Same step: D $\to$ right, $r = -1$ $\to$ E. Old $Q(D, \text{right}) = -3$
2. Pick the next move $a'$ the way the agent really acts ($\varepsilon$-greedy, $\varepsilon = 0.1$): usually the best move (right), but 2.5% of the time a random down
3. Substitute $Q(E, a')$ for the move it actually takes:
   - $a' = \text{right}$, $Q(E, \text{right}) = -2$:
     $$Q(D, \text{right}) = -3 + 0.5 \times \left[ -1 + 1 \times (-2) - (-3) \right] = -3$$
   - $a' = \text{down}$, $Q(E, \text{down}) = -104$:
     $$Q(D, \text{right}) = -3 + 0.5 \times \left[ -1 + 1 \times (-104) - (-3) \right] = -54$$

### Result

A random fall gets written into the value of the square before the cliff. Q-learning would use $\max_a Q(E, a) = -2$ either way, so it stays $-3$.

---

## When to Use Each

### Q-learning (off-policy)

**Use when mistakes during training are cheap and you act greedily afterward**

- Game AI and simulators: train in simulation, deploy the best policy (DQN on Atari)
- Learning from logged data: past decisions, other agents' or humans' experience
- Vulnerable to volatile environments since $\max(s', a')$ causes Q values to take several iterations to update.

### SARSA (on-policy)

**Use when the agent learns while acting and mistakes are costly**

- Robots learning on real hardware near hazards (stairs, edges, people)
- Live systems that must keep exploring: energy/HVAC control, trading with real money

**Why Q-learning fails here**

It plans as if it will never make a mistake, so it takes risky actions while still exploring. In Sutton & Barto's experiment: about $-50$ vs. $-25$ reward per episode.

---

## Expected Result: Shortest Path vs. Safest Path

**Reproduction:**
Implement Q-learning and SARSA on the same small environment and compare learning and policy behavior

### Q-learning: edge path, shorter

- Optimal if it never makes a mistake
- In practice, it falls more often since max may take several iterations to change

### SARSA: safe path, longer path

- Best path given that it keeps exploring
- Random moves only cost an extra step or two

**Metric:** sum of rewards per episode

### Success criterion

After learning levels off, SARSA consistently scores better than Q-learning per episode. (Q-learning falls more often)

---

## Extension: How Much Does Exploration Matter?

### Change

Sweep the exploration rate $\varepsilon \in \{0, 0.05, 0.1, 0.2\}$; keep $\alpha$, $\gamma$, episodes and seeds fixed. (Toggle as backup plan)

### Research question

The paper does not ask "how well the agent performs while it's learning".

We want to investigate whether changing $\varepsilon$ affects the reward gap between SARSA and Q-learning, because the two algorithms differ only in how they account for exploratory moves.

### Prediction (before running)

- The gap grows as $\varepsilon$ increases: more random moves make the cliff-edge path riskier for Q-learning, while SARSA shifts to paths farther from the edge.
- At $\varepsilon = 0$ both should learn the same shortest path since there is not exploration

### Evaluation

Reward during training (with exploration) and greedy-policy reward ($\varepsilon = 0$ at test time), averaged over 50 seeds.

---

## Implementation, Feasibility and Backup

### Resources

- Python, Gymnasium (`CliffWalking-v1`), NumPy, Matplotlib
- AI was used to create the worked-example Q-tables on the tiny $3 \times 3$ grid; every value follows from the update equations shown.

### Compute

- Laptop CPU only.
- Core reproduction: ~1 minute for 50 seeds × 2 algorithms.
- Full $\varepsilon$ sweep: ~5 minutes.

### Backup plan

- Test on a tiny hand-checkable grid, or switch to deterministic FrozenLake.
- Sweep the learning rate instead: $\alpha$
- Additional extensions if time allows: cliff penalty size, learning rate $\alpha$, or a slippery (stochastic) grid.
