# Pinball · Does the agent need to choose again?

In my [first four-option replay](../results/pinball-replay.json), the ball reaches the goal in 48 moves. The selector runs 11 times but changes the active option just **once**, after move two. I wanted to know how much the agent gained from those chances to reconsider.

I built a continuous navigation task based on [Konidaris and Barto (2009), §5](https://all.cs.umass.edu/pubs/2009/konidaris_b_09d.pdf#page=5). I trained the [Option-Critic architecture of Bacon, Harb and Precup (2017), Algorithm 1 and pp. 4–5](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=4) on a new arrangement of four polygonal obstacles. The maps, integration choices and evaluation protocol differ from the papers, so I compare agents within this experiment.

## What changed during training?

I trained one, two, three or four options from scratch for **60,000 physical moves each** on seeds 0–15. One option gives me a single learned action policy with the same critic and features. I also tried a uniform random policy, which took 665.8 moves by the measure below.

At each training budget I froze the weights and ran 32 episodes per seed. The four training budgets show the **median over seeds of mean episode length**. I counted each timeout as 10,000 moves. The other columns describe the final checkpoint. Returns are undiscounted, with the median and mean taken over seed averages. The two counts cover all 512 final episodes per row.

| Options | 5,000 | 10,000 | 25,000 | 60,000 | Median return | Mean return | Hit by 100 | Timeouts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 385.1 | 211.9 | 78.3 | 56.5 | 9734.4 | 6937.9 | 480 | 32 |
| 2 | 596.6 | 316.8 | 111.0 | 56.9 | 9727.8 | 9713.9 | 500 | 0 |
| 3 | 479.4 | 282.3 | 79.9 | 55.6 | 9729.2 | 9723.0 | 499 | 0 |
| 4 | 489.7 | 354.5 | 135.2 | 54.7 | 9733.5 | 9731.9 | 511 | 0 |

The one-option agent was quicker at 25,000 moves. By 60,000 all four medians were within three moves. **One run changed the mean.** On seed 7 the single policy finished all 32 tests at 25,000 moves. Its last training success came at move 30,746. It then timed out twice in training, spent the remaining 9,254 moves on an unfinished episode and timed out in all 32 final tests. I kept that run. Sixteen seeds on a single map give limited evidence about how often this happens.

## Was switching useful?

I tested the same final weights with two interventions. **First only** keeps the initial option throughout. **Every move** lets the greedy selector choose after each move. The latter is a follow-up check I added after seeing the first results. Both keep the primitive action draws paired with the learned policy. I report the same median lengths as above. The last two columns count seeds where learned stopping had a higher, equal or lower mean return, in that order.

| Options | First only | Learned | Every move | vs first | vs every move |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 146.5 | 56.9 | 57.6 | 12/3/1 | 6/8/2 |
| 3 | 192.4 | 55.6 | 55.6 | 12/3/1 | 1/11/4 |
| 4 | 151.8 | 54.7 | 54.8 | 11/5/0 | 1/11/4 |

With four options, keeping the first one reduced finishes within 100 moves from 511 to 221. Letting the selector run every move brought that count back to 511. Learned stopping used **13,644 selector calls against 28,556** for selection every move, with equal returns in 499 of the 512 paired episodes. Those counts include the first call and reselection of the same option. The learned agent switched 1,151 times. It used a single option throughout 160 episodes and never used all four in one final episode.

Here the chance to switch helped more than fine control over *when* to switch. This tests how the trained policies behave. It leaves open how an agent trained from scratch with forced reselection would perform. There is no charge for calling the selector, and fewer calls do not imply a matching reduction in computation.

## How I built it

**Physics.** In [pinball.py](../options_lab/pinball.py), the ball starts at rest at $(0.10,0.10)$ in a unit square, with $y$ increasing downward. I can increase or decrease either velocity component by $0.2$ or let the ball coast. I cap speed at one and integrate for $0.035$ time units. I sweep the center of the radius-$0.015$ ball against offset faces and rounded corners, reflect the normal component and use the remaining time after each impact. Drag multiplies velocity by $0.995$ once per nonterminal move. A thrust costs 5 and coasting costs 1. The first crossing into the radius-$0.068$ goal around $(0.89,0.88)$ pays 10,000 in place of the move cost. The layout and these dimensions are my choices.

**Learning.** The [online learner](../options_lab/pinball_study.py) observes only $(x,y,v_x,v_y)$. It maps velocities to $[0,1]$, then computes all 256 order-three features $\phi_c(s)=\cos(\pi c^\top s)$ for $c\in\{0,1,2,3\}^4$ on the rescaled state. Each option has its own linear action values $Q_U$, softmax policy $\pi_o$ and logistic termination $\beta_o$. All options are available everywhere. At the beginning and after a sampled termination I select uniformly with probability 0.01 and otherwise maximize $Q_o(s)=\sum_a\pi_o(a\mid s)Q_U(s,o,a)$, breaking ties uniformly.

I update the sampled option and action toward

$$
Y = r/100 + 0.99\left[(1-\beta_o(s'))Q_o(s') + \beta_o(s')\max_j Q_j(s')\right].
$$

I drop the future term at the goal. At the external time limit I bootstrap from the arrival state and then reset. For policy ascent I multiply the log-policy gradient by the updated action value minus the previous $Q_o(s)$. For stopping I subtract the gradient of $\beta_o(s')$ times $Q_o(s')-\max_j Q_j(s')$, using values from before the update. The termination draw uses the updated parameters.

The paper gives base rates of 0.01 for the critic and 0.001 for both actors. I divide each by $\max(1,\lVert c\rVert_2)$, scale training rewards by 1/100, use unit softmax temperature and start with zero weights except for a −1.5 stopping bias. These choices and the action baseline affect learning. I used seed 777 for implementation trials, outside the reported comparison. I matched moves instead of episode counts and removed selector exploration for evaluation. Action and termination draws remain stochastic. Separate random streams keep evaluation from changing the training sequence.

## Reproduce the run

From the repository root with the [pinned packages](../requirements.txt) installed, run

```sh
VECLIB_MAXIMUM_THREADS=1 python -m options_lab.pinball_study --jobs 2 --out tmp
python -m options_lab.pinball_report tmp/pinball.json
python -m pytest -q tests/test_pinball.py
```

The [report script](../options_lab/pinball_report.py) reads the supplied [episode data](../results/pinball.json) when called without a path. Each run includes training lengths, returns and hits, partial progress at every budget and per-episode evaluation columns. The supplementary probes had 22, 6 and 0 timeouts for commitment with two, three and four options respectively, and zero for reselection every move. The [tests](../tests/test_pinball.py) check the supplied artifacts, physics and updates.

I saved [final weights for seed 0](../results/pinball.npz) and the first evaluation of each option count. The replay records the starting state followed by each arrival. Actions and options use zero-based IDs, and `starts` lists action indices where the selector ran. I reran the full training comparison after adding the second probe and got identical weights, logs and replays on the same machine. Floating-point differences on other machines can change sampled trajectories.

```python
from options_lab.pinball_study import Agent, rollout

agent = Agent.load("results/pinball.npz", count=4)
stats, trace = rollout(agent, seed=0, episode=1, record=True)
print(stats["steps"], stats["calls"], stats["switches"])  # 48 11 1
```
