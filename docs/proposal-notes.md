# Proposal Presentation Notes (Oct 28, 2026)

12 slides plus an appendix. The proposal slot is about 5 minutes, so move quickly through slides 5, 6 and 8 (the tables).

## Slide 1: Title
Hi, I'm Jorge. My project compares two of the most fundamental RL algorithms, Q-learning and SARSA, on the CliffWalking problem.

## Slide 2: Why I Chose This Project
I picked this project because it isolates one of the core ideas in RL, on-policy vs. off-policy learning, in the smallest possible setting. The two methods differ by one term in one equation, and yet they learn visibly different paths. It's tabular, so it runs on a laptop and I can check every update by hand, and there's a well-known result in Sutton & Barto to reproduce.

Both methods choose moves the same way, with ε-greedy: with probability 1 − ε take the best move, and with probability ε take a random one. With ε = 0.1, one move in ten is random, and since there are four directions, a random "down" happens 2.5% of the time.

On the right are the two update equations. They are identical except for the term after γ. SARSA plugs in Q(s′, a′), the value of the move it actually takes next. Q-learning plugs in maxₐ Q(s′, a), the value of the best move from s′.

That's where ε comes in differently. In SARSA, ε-greedy picks the move it takes and also the a′ in its update, so random moves, including falls, get written into the Q-table. In Q-learning, ε-greedy only decides what the agent does; the update always uses the best move, so it learns as if it never explores. That one difference is the whole project.

## Slide 3: The Problem
An agent has to learn, by trial and error, how to get from S to G. The shortest route runs right along the edge of a cliff. Every step costs 1 point, and falling off costs 100 and sends you back to the start. So the agent wants to be fast, but not fall.

RL fits because nobody tells the agent the right path; it only gets rewards. The agent keeps a table of Q-values: for each cell and each move, how good is it. It mostly picks the best move, but 10% of the time it picks a random move to explore. The slide shows both update equations. They are identical except for one term: SARSA plugs in the value of the move it actually takes next, Q(s′, a′), and Q-learning plugs in the value of the best move, maxₐ Q(s′, a). To show the updates with small numbers, the next five slides use a tiny 3×3 version of the cliff.

## Slide 4: Q-Learning, One Update
A tiny 3×3 version of the cliff: S, the cliff, and G on the bottom row, squares A–F above. This is the exact step from the next slide's table where D → right changes, iteration 2 to iteration 3, with α = 1 and γ = 1.

The agent is in D, moves right, gets −1, and lands in E, right above the cliff. The old value of Q(D, right) is −2. At this point E's values are: up −2, right −2, left −2, and down into the cliff −101. Q-learning plugs in the best of those, −2:

Q(D, right) = −2 + 1 × [−1 + 1 × (−2) − (−2)] = −3.

Key point: the cliff value is never used, even when the agent's next move happens to be random. So squares next to the cliff stay cheap, and Q-learning keeps the shortest path along the edge.

## Slide 5: Q-Learning, Watching the Q-Table Converge
Same tiny grid. Nothing is random here, so α = 1 converges fastest: each update jumps all the way to the new value. Each iteration updates every square once, using the previous table. The equation at the bottom shows one cell worked out: from iteration 1 to 2, Q(D, right) = −1 + 1 × [−1 + 1 × (−1) − (−1)] = −2.

Watch the green cells: information about the goal travels back one square per iteration. F knows the goal is 1 step away after iteration 1, E after 2, D after 3, S after 4. After iteration 5 nothing changes, and every value is exactly −(steps to the goal). The −2 → −3 step for D → right is the one worked out on the last slide, and −3 is where it settles. The cliff value, −104, never spreads because the max ignores it. At D, right (−3) beats up (−5), so Q-learning keeps the edge path.

## Slide 6: Q-Learning, What Happens After a Fall
Same tiny grid, and the same seven next moves as the SARSA table on slide 8, including one random fall. I use α = 0.5 here so the two tables match.

Each row is one time the agent moves right from D. The calculation column shows the full equation for every row. On update 2 the agent really does fall, but Q-learning plugs in E's best move (right, −2), not the move it took. So every row is −3 + 0.5 × [−1 + 1 × (−2) − (−3)] = −3: the bracket is 0, and Q(D, right) never changes. The fall never shows up in that value, so the edge keeps looking best and Q-learning stays on the shortest path.

## Slide 7: SARSA, One Update
Same grid, now with the finished values from iteration 5: Q(D, right) = −3, and from E, right is −2 and down into the cliff is −104 (−100 for falling plus −4 to walk back from S). Before updating, SARSA first picks its next move the way the agent really acts: usually the best move (right), but with ε = 0.1 sometimes a random one. A random move goes down into the cliff 2.5% of the time (10% random, split over 4 directions).

SARSA uses α = 0.5, the value from the real experiment, so each update moves the value halfway. Then it plugs in the value of the move it actually takes:
- If the next move is right: Q(D, right) = −3 + 0.5 × [−1 + 1 × (−2) − (−3)] = −3. It stays −3, same as Q-learning.
- If the next move is a random down: Q(D, right) = −3 + 0.5 × [−1 + 1 × (−104) − (−3)] = −54.

Key point: a random fall gets written into the value of the square before the cliff. Q-learning would plug in maxₐ Q(E, a) = −2 either way, so it stays −3.

## Slide 8: SARSA, What Happens After a Fall
Each row is one time the agent moves right from D. It starts at −3, which beats going up (−5). Then one random fall drops it to −54: the bracket is −1 + (−104) − (−3) = −102, and half of that is −51. Each normal update after that moves it halfway back to −3, and the calculation column shows each one: −54 + 0.5 × [−1 + (−2) − (−54)] = −28.5, then −15.8, −9.4, −6.2. During those updates, up (−5) looks better, so the agent takes the safe route. It takes about 5 normal updates before right wins again.

Falls keep happening at every square next to the cliff, so the edge keeps getting knocked down, and SARSA learns to go along the top: S → D → A → B → C → F → G. Q-learning never sees any of this, because its equation always plugs in the best move and ignores the fall.

## Slide 9: Expected Result, Shortest vs. Safest Path
Q-learning learns the 13-step edge path, which is optimal if you never make a mistake. But it keeps exploring, and on about 11 of those steps a random "down" drops it off the cliff. SARSA's 17-step path is longer, but random moves up there only cost an extra step or two.

This is the result I'm reproducing: Figure 6.4 in Sutton & Barto. 500 episodes, α = 0.5, ε = 0.1, 50 random seeds, measuring total reward per episode. In the book, SARSA averages about −25 per episode and Q-learning about −50; my reproduction should show the same ordering.

## Slide 10: When to Use Each
**Q-learning** is the right choice when mistakes during training are cheap, like in a simulator or a video game, and you'll stop exploring once it's deployed. It's also off-policy, so it can learn from data someone else collected, like logs of past decisions. DQN, which learned to play Atari games, is Q-learning with a neural network.
*Why SARSA fails there:* it learns the value of whatever policy produced the data. With someone else's data it's evaluating the wrong policy, and it would settle for an unnecessarily cautious route.

**SARSA** is the right choice when the agent learns while acting in the real world and mistakes are costly, like a robot learning on real hardware near stairs, or a live system that has to keep exploring.
*Why Q-learning fails there:* it plans as if it never makes mistakes, so it walks the cliff edge while still exploring. In the book's experiment that's about −50 versus −25 per episode.

## Slide 11: Extension
I'll run the whole experiment four times, once for each ε: 0 (never random), 0.05 (1 move in 20), 0.1 (1 in 10, the book's setting) and 0.2 (1 in 5). Everything else stays fixed, so any change in the results comes from ε alone. This matters because, as slide 2 showed, the whole difference between the methods is how they treat random exploratory moves.

The "gap" is SARSA's average reward per episode minus Q-learning's. In the book, at ε = 0.1, that's about −25 vs. −50, so a gap of about 25 points in SARSA's favor. The question is how that gap changes with ε.

My prediction is that the gap grows with ε. Q-learning's edge path passes about 11 squares where a random move drops it off the cliff, and each one has an ε/4 chance. That's roughly a 13% chance of at least one fall per episode at ε = 0.05, 24% at 0.1 and 43% at 0.2, and each fall costs −100. SARSA's updates include those falls, so it moves farther from the edge instead. At ε = 0 the gap should be zero: with no random moves, the next move SARSA takes is always the best move, so its equation becomes identical to Q-learning's.

I'll also evaluate both learned paths greedily, with no exploration. There I expect the opposite: Q-learning's edge path scores −13, and SARSA's safer path about −15 to −17. That separates "what it learned" from "how it behaved while learning."

## Slide 12: Feasibility
If asked about the AI line: I used AI to generate the worked-example Q-tables on the tiny grid; every value comes from the update equations on the slides, so you can check any cell by hand.

Python with Gymnasium, NumPy and Matplotlib; no neural networks, so it runs on a laptop CPU in about a minute. If results are noisy, I'll add seeds. If something doesn't match the book, I'll check against a tiny hand-made grid, or switch to deterministic FrozenLake (the workbook's backup).

## Equations on Slides 4–8
- **SARSA:** Q(s, a) ← Q(s, a) + α [ r + γ · Q(s′, a′) − Q(s, a) ], where a′ is the move actually taken next.
  Example (slide 7, random fall, α = 0.5): Q(D, right) = −3 + 0.5 × [−1 + 1 × (−104) − (−3)] = −54.
- **Q-learning:** Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ Q(s′, a) − Q(s, a) ], where maxₐ Q(s′, a) is the value of the best move from s′.
  Example (slide 4, iteration 2 → 3, α = 1): Q(D, right) = −2 + 1 × [−1 + 1 × (−2) − (−2)] = −3.

s′ is the next square, r = −1 is the step reward, γ = 1. The bracket is the "surprise": how far the old value was from what the step just showed. α decides how much of that surprise to apply.

Lowercase s and a mean "any square" and "any move". Capital letters (A, D, E, S…) are the names of specific squares on the tiny grid.

## Slide 13: Appendix
Only if asked: the full converged Q-learning table for every square of the tiny cliff. Following the green (best) moves from S gives the path S → D → E → F → G.

## Likely Questions

**Which algorithm is "better"?**
It depends on what you measure. Q-learning learns the optimal path (better final policy if you stop exploring). SARSA gets more reward *while learning* because it accounts for its own exploration. That's the on-policy vs. off-policy tradeoff.

**What does "off-policy" mean?**
The policy it learns about (greedy, always the best action) is different from the policy it follows (ε-greedy, sometimes random).

**Where do the example numbers (−4, −2, −104) come from?**
Slides 6–8 use the finished Q-learning values for square E on the tiny grid (slide 5, iteration 5). Slide 4 uses E's values one step earlier (iteration 2: −2, −2, −2, −101), because it shows the iteration 2 → 3 update. From E the goal is 2 steps away going right (−2). Going up or left adds two steps (−4). Falling costs −100, plus −4 to walk back from S (−104).

**Why α = 1 on slides 4–5 but α = 0.5 on slides 6–8?**
In the deterministic convergence table nothing random happens, so jumping all the way to the new value (α = 1) is fastest. SARSA's update depends on a random next move, so with α = 1 one fall would wipe out the old value completely (−3 would become −105). α = 0.5 is the value used in the real experiment.

**What are α, γ, ε?**
- α (learning rate, 0.5): what fraction of the bracket each update applies (0.5 = halfway).
- γ (discount, 1.0): how much future rewards count. 1 means all steps count equally; fine here because every episode ends.
- ε (exploration, 0.1): probability of taking a random action.

**Why does Q-learning do worse if it learns the optimal path?**
Because it follows that path with ε-greedy actions. One random "down" move next to the cliff costs −100. SARSA's update includes those random moves, so it learns the edge is risky.

**What happens if ε decays to 0 over time?**
Both should converge to the optimal path. (Good follow-up extension.)

**Why 50 seeds?**
RL results are noisy; a single run can be misleading. Averaging shows the real trend.
