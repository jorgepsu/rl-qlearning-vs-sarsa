# How an episode works (6×3 cliff)

Same rules as Gymnasium CliffWalking-v1. The real experiment is a 4×12 grid, 500 episodes, 50 seeds. This note uses a **6×3** grid: 6 columns, 3 rows, so the cliff has **length 4**.

```
row 0:  .  .  .  .  .  .
row 1:  .  .  .  .  .  .
row 2:  S  X  X  X  X  G
```

`S` is start `(2, 0)`. The cliff is `(2, 1)` through `(2, 4)`. `G` is the goal `(2, 5)`.

Actions: up, right, down, left. Walking into a wall stays in the same square.

---

## 1. A step

One step is one move: the agent is on a square, picks a direction, and lands on the neighbor (or stays if it hits the wall).

- Empty square or `G`: reward **−1**.
- Cliff `X`: reward **−100**, then teleport back to `S`. That is still one step. The episode does **not** end.
- Landing on `G`: reward **−1**, episode over.

Example: from `S`, action **up**.

```
. . . . . .          . . . . . .
. . . . . .    →     A . . . . .      A is the agent; reward −1
S X X X X G          S X X X X G
```

Example: from the square above the first cliff cell, action **down**.

```
. . . . . .          . . . . . .
. A . . . .    →     . . . . . .      reward −100, agent sent back to S
S X X X X G          S X X X X G
```

---

## 2. An episode is one walk

An **episode** starts at `S` and keeps taking steps until the agent hits `G`, or until 1000 steps (the cap). Then the agent is placed back on `S` for the next episode.

There is no single special walk. Episode 1 is a walk. Episode 2 is a walk. Episode 5 is a walk.

A clean **edge** walk (7 steps, return −7): up, five rights along the row above the cliff, down onto `G`.

```
start           1               2               3
. . . . . .     . . . . . .     . . . . . .     . . . . . .
. . . . . .     A . . . . .     . A . . . .     . . A . . .
S X X X X G     S X X X X G     S X X X X G     S X X X X G
                −1              −1              −1

4               5               6               7 (done)
. . . . . .     . . . . . .     . . . . . .     . . . . . .
. . . A . .     . . . . A .     . . . . . A     . . . . . .
S X X X X G     S X X X X G     S X X X X G     S X X X X G
−1              −1              −1              −1  (on G)
```

A **top** walk (up to row 0, across, down) is longer: 9 steps, return −9 if it never falls.

The 1000-step cap almost never matters on this tiny map. It exists so a looping policy cannot run forever. On the real 4×12 run it is the same cap.

---

## 3. Episode return

**Return** is the sum of the step rewards for **that** episode only.

| Walk | Return |
|---|---|
| Edge, no fall (7 steps) | 7 × (−1) = **−7** |
| Top, no fall (9 steps) | 9 × (−1) = **−9** |
| Edge plus one fall | the −1s, plus **−100**, plus more −1s until `G` |

Fall example: up, right, **down** (onto the first `X`), then the full edge.

```
. . . . . .     . . . . . .     . . . . . .     . . . . . .
. . . . . .     A . . . . .     . A . . . .     . . . . . .
S X X X X G     S X X X X G     S X X X X G     S X X X X G
                −1              −1              −100, back to S
```

Then the 7-step edge from `S` to `G` again (−1 each). Return: −1 −1 −100 −7 = **−109**.

Training is still exploring (`ε`-greedy). A late episode can fall and score worse than an earlier one.

---

## 4. Q carries over; position does not

Before episode 1, every Q-value is **0**.

At the start of each episode, the agent is put on `S` again. The Q-table is **not** reset. Every step of every episode updates the same table:

```
Q(s, a) ← Q(s, a) + α [ target − Q(s, a) ]
```

Q-learning’s target uses `max Q` at the next square. SARSA’s target uses the action actually taken next, including a random fall.

So episode 5 starts on `S` with whatever Q episode 4 left behind. The last episode has the most-trained Q, not necessarily the best return.

---

## 5. What we record

After each episode we store:

- that episode’s **return** (every seed)
- the **full Q-table** (seed 0 only)

We do **not** store each step’s Q or each step’s reward.

A 5-episode toy run, one seed, looks like:

| Episode | Return (example) | Q-table after the episode |
|---|---|---|
| 1 | −40 | snapshot 1 |
| 2 | −20 | snapshot 2 |
| 3 | −9 | snapshot 3 |
| 4 | −109 | snapshot 4 |
| 5 | −7 | snapshot 5 |

The learning curve is those returns, in order. On the real experiment there are 500 of them, averaged over 50 seeds.

---

## 6. Last-100 (and the toy version)

The number printed as “mean reward, last 100 episodes” is the mean return of **episodes 401–500**, averaged over all **50 seeds** (5,000 walks). Still with training `ε`, not a greedy test after training.

Same idea on this 5-episode toy: **last 2** would be the mean of episodes 4 and 5.

Example, one seed: (−109 + −7) / 2 = **−58**.

Over 3 seeds, last 2:

| Seed | Ep 4 | Ep 5 |
|---|---|---|
| 0 | −109 | −7 |
| 1 | −9 | −7 |
| 2 | −7 | −7 |

Last-2 mean = (−109 −7 −9 −7 −7 −7) / 6 = **−24.3**.

On the 4×12 experiment, replace “5 episodes, last 2, 3 seeds” with “500 episodes, last 100, 50 seeds.”
