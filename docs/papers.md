# From a doorway to a decision

From the top left, it takes 13 moves to reach the doorway at (8, 5) with a perfect motor. One actor chooses every step. Another picks a doorway, walks six steps, picks the next doorway and walks seven more. Same route length, **13 decisions versus 2**. What happens when the goal is somewhere those skills usually walk past?

I came back to this question from my BTech project on options in reinforcement learning. The code, maps and measurements here are new. Each actor runs in its own copy of the maze. Sharing a noise seed lets me compare their paths. They have no shared reward or interaction. [Xiao, Tan and Amato (2022)](https://arxiv.org/abs/2209.10113) study a different question about cooperating agents whose actions finish at different times.

## What can an actor choose?

I used the Markov options in [Sutton, Precup and Singh (1999), sections 2 and 3](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf). An option has three parts. Its **initiation set** says where it can start, its **policy** picks a command from the current cell, and its **termination rule** gives the chance of stopping after a move. A single step fits the same definition with a stopping probability of one.

In [my map](../options_lab/rooms.py), four rooms of 25 cells share four doorways. Each room offers a skill for each exit, giving eight directed skills in total. A skill can start inside its room or at the opposite doorway. It follows shortest paths computed by breadth-first search. A slip changes the next cell, so the skill reads the map again on its next move. The paper favors paths that avoid the other exit. I break shortest-path ties in the order up, right, down, left.

The motor either obeys every command or obeys with probability 2/3 and takes each other direction with probability 1/9. A wall hit consumes one move. After that move the skill stops if the actor is outside its room, including either doorway. This order matters. A skill selected in a doorway gets a chance to enter the room. A slip into the wall there can end it immediately. Reaching the goal always ends the episode, even halfway through a skill.

| Menu | Choices at a decision |
| --- | --- |
| Steps | Four one-move commands |
| Doors | Two applicable doorway skills |
| Both | All six local choices |
| Gated | Steps in the destination room and at both its entrances, Both elsewhere. A doorway goal leaves Both unchanged. |
| Custom | Four steps plus any locally applicable skills from the chosen subset of eight. Available in the planner. |

## What if I already know the map?

The [planner](../options_lab/plan.py) has the transition probabilities and the goal. I used the idea of a price for deliberation from [Harb et al. (2018), Figure 1 and equation 9](https://cdn.aaai.org/ojs/11831/11831-13-15359-1-2-20201228.pdf). My convention charges $c$ each time the selector runs, including the first call and any reselection of the same skill. Continuing costs only the move. I use the same discount for both costs.

Let $C(s,o)$ be the expected discounted cost with option $o$ already selected. Let $V(s)$ include the cost of making a fresh choice from menu $M(s)$. With both values zero at the goal, I iterate

$$
\begin{aligned}
C(s,o) &= 1 + \gamma\,\mathbb E_{s'}\big[(1-\beta_o(s'))C(s',o)+\beta_o(s')V(s')\big],\\
V(s) &= c+\min_{o\in M(s)} C(s,o).
\end{aligned}
$$

Here $\gamma=0.95$ and $c$ is 0 or 2. I stop when the largest change in $C$ falls below $10^{-10}$. For policy selection only, I round costs to eight decimal places and take the first minimum, with skills in table order before steps. The [browser](../demo/engine.js) solves Custom locally. A replay ends at the goal, a detected deterministic loop or 100 moves. The planner itself has no 100-move horizon.

At zero charge an optimal Steps policy can match the best cost of any menu containing every step. Every skill ultimately issues those same commands. The tie rule can still put a long skill on screen. A separate limit appears with Doors alone. With no slips, its routes from the start miss the far corner entirely. Discounting gives even an endless walk a finite cost.

## What can an actor learn from a move?

In [the learning runs](../options_lab/learn.py) the skills stay fixed. I learn their values from experience. A goal arrival pays 1, all other moves pay 0, and the next episode starts at (0, 0) for free. There is no selection charge. I use one-third slip, $\gamma=0.99$, $\alpha=0.125$ and zero initial values. At each decision I sample uniformly from the menu with probability 0.1 and uniformly among the highest-valued choices otherwise.

For Steps, Doors, Both and Gated I use [semi-Markov Q-learning, section 3.2](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf#page=15). After an option lasts $k$ moves, I update its starting entry by $\alpha[Y-Q(s,o)]$. With $B(s')$ the maximum value available at the next decision, or zero at the goal, the target is

$$
Y=\sum_{i=0}^{k-1}\gamma^i r_{t+i+1}+\gamma^k B(s_{t+k}).
$$

If a six-move skill reaches the goal on its last move, its reward contributes $\gamma^5$. A future decision would be six moves away and discounted by $\gamma^6$.

**Intra** keeps Both's menu and changes the update. Following [Sutton, Precup and Singh (1998), equation 14](https://web.eecs.umich.edu/~baveja/Papers/ICML98_SPS.pdf#page=9), I update every available option that would issue the command just sent. If the actor commands right and slips down, the experience still teaches every option that commanded right. Each matching option gets its own target

$$
Y_o=r_{t+1}+\gamma\big[(1-\beta_o(s'))Q(s',o)+\beta_o(s')B(s')\big].
$$

I set the future term to zero at the goal and compute all targets before changing any entry. That keeps the update order from affecting wall hits.

The [two-goal study](../results/learning.json) uses seeds 0–31. I hold the learning rate and physical move budget fixed across menus. Spending one move can buy several Intra updates, so equal moves need different amounts of computation. Arrival counts include exploration and runs with zero arrivals. First-hit times describe only runs that reached the goal. The demo plays a greedy snapshot with ties drawn once from a separate random stream.

At 20,000 moves, Both recorded a median of 635 arrivals at the doorway and 2 at the corner. Steps recorded 364.5 and 157.5 respectively. That reversal led me to [try restricting where a skill can start](question.md). [Khetarpal et al. (2020), equation 1](https://arxiv.org/abs/2001.00271) learn interest functions that weight the selector's probabilities. I supplied a binary rule by hand, using knowledge of the destination room.

## Can the actors learn their own skills?

For a separate experiment I used [Bacon, Harb and Precup (2017), equations 1–4 and Theorems 1–2](https://arxiv.org/abs/1609.05140). Their option-critic gradients tell us how to change both the commands inside a skill and the probability of giving control back. I adapted them to a small model where I can compute values and gradients directly.

In [actors.py](../options_lab/actors.py) four corner goals share two skills available everywhere. A softmax selector $\mu_g$ sees the cell and goal. Each skill's softmax action policy and sigmoid stopping probability see only the cell. The actor starts uniformly over the 103 cells outside its goal. I average the four tasks equally, using one-third slip, $\gamma=0.95$, reward −1 per move and the same selection charge convention as the planner.

After arriving at a nonterminal cell, continuing is worth $Q_g(s,o)$. Calling the selector is worth $V_g(s)=\sum_j\mu_g(j\mid s)Q_g(s,j)-c$. The gradient for the stopping logit is the discounted arrival weight times $\beta_o(s)(1-\beta_o(s))[V_g(s)-Q_g(s,o)]$. A charge makes handing back control less attractive at a given set of values.

I enumerate the 208 cell–skill pairs for each task. For their transition matrix $P$ with goal arrivals removed, solving $(I-\gamma P)q=r$ gives values including discounted future charges. Solving the transposed system with the starting distribution gives discounted visits. I check one gradient direction per parameter group by central differences, then use 140 Adam updates at learning rate 0.085 for each of eight initializations per charge. This model-based calculation uses known dynamics throughout. The original four-rooms experiment estimated values from sampled experience and moved the goal during training.

The [results](../results/actors.json) evaluate the stochastic policies. I average over tasks within each run, then take medians over initializations. The skill maps show seed 0 and the most probable command at each cell. **The time window changes the conclusion.** At charges 0 and 2, expected decisions within 100 moves have medians of 22.51 and 1.48. The chance of reaching the goal in that window falls from 99.79% to 36.15%. Counting all the way to arrival gives 22.56 and 305.80 expected decisions. An actor can spend a very long time following a poor choice.
