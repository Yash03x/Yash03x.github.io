# When the door stops being the goal

My first learner chose between [skills I had written](papers.md). This time the actor starts with no door policies. It sees a cell ID, picks an option, samples a move and observes its reward and next cell. I train its moves, option values and stopping rules together.

I based this on [Bacon, Harb and Precup (2017), Algorithm 1 and Figure 2](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=4). Their experiment moved the goal after 1,000 episodes. I changed it after **60,000 physical moves**. This gives each learner the same amount of interaction even when some finish an episode sooner.

## The experiment

I trained on the east doorway, then reset the episode and moved the goal to one of the 25 interior squares of the bottom right room. Each new goal has four distinct training seeds. I start every episode uniformly outside the current goal. Hitting the goal gives 1 and ends the episode. Everything else gives zero.

For each method and new destination I continued with the existing actor and separately started an untrained one. The two have the same goal and post-switch budgets. The continuing actor has 60,000 extra moves of experience on the old task. Each arm gets its own random streams for starts, slips, option choices, command sampling and stopping. Starts are paired by episode number and slips by physical move. I retained the [same motor](papers.md#what-can-an-actor-choose) as in the first experiment. The original paper describes slips to open neighbors. My slips can hit walls.

| Method | Available skills | How control returns |
| --- | --- | --- |
| Q | Four primitive commands, ε-greedy tabular Q-learning | Every move |
| OC1 | One learned action policy | Every move |
| OC2, OC4, OC8 | Two, four or eight learned action policies | Learned for each cell and option |
| Half4 | Four learned policies | Fixed probability 0.5 on arrival |
| Step4 | Four learned policies | Every move |

The simulator in [transfer.py](../options_lab/transfer.py) owns the map and goals. The [agents](../options_lab/online.py) receive samples only. The seven methods, 100 assignments and three phases (60k source, 30k transfer, 30k fresh) use **84 million** training transitions, excluding the pilot. The fresh arm handles the same new goal without any of the source experience.

## What did the actor learn?

For option $o$ at $s$, I store command values $Q_U(s,o,a)$ and a softmax policy $\pi_o$. I derive the option value by averaging command values under that policy. The selector picks uniformly with probability 0.1 and otherwise takes the highest-valued option, breaking ties uniformly.

For each sample I move the selected command value toward

$$
r+\gamma \Big[Q(s',o)+\beta_o(s')\big(\max_j Q(s',j)-Q(s',o)\big)\Big].
$$

The future term vanishes at a terminal. For the action update I use the log-softmax gradient times the updated command value minus its mean under the old policy. I then refresh the cached option value. For the stopping logit I add

$$
\alpha_\beta\,\beta_o(s')(1-\beta_o(s'))\big(\max_j Q(s',j)-Q(s',o)\big).
$$

Both updates use the old continuation values, including on wall hits. The stopping draw uses the updated logit. This max-based advantage is nonnegative, so learned termination probabilities can only rise from their initial 0.5 in this experiment. **Long commitments are hard to learn under this rule.** The [decision price experiment](papers.md#can-the-actors-learn-their-own-skills) has a different objective and can favor continuation.

I used zero logits and values, $\gamma=0.99$, critic rate 0.25, stopping rate 1 and unit softmax temperature. I tried policy rates 0.5, 2, 8 and 16 for OC4 on the source only, using seeds 410 and 411. Rate 8 had the most total arrivals and I used it for every policy. The [pilot counts](../results/transfer.json) are included. I used a baseline, my own step sizes and temperature, and a balanced set of target positions. The paper used a different temperature, sampling scheme and budget.

## Two ways of counting success

**Arrivals** count every training success including exploration during the first 10,000 moves on the new goal. **Finish** is the probability of hitting the goal in 100 moves when I freeze the actor at that point. The latter turns off selector exploration and preserves stochastic policies, stops and slips. For Q it uses a greedy command policy. Both columns average 100 matched trials per method.

| Method | Arrivals after transfer | Arrivals from scratch | Finish after transfer | Finish from scratch |
| --- | ---: | ---: | ---: | ---: |
| Q | 123.24 | 107.29 | 73.31% | 94.05% |
| OC1 | 53.02 | 25.87 | 29.67% | 43.99% |
| OC2 | 82.64 | 24.01 | 43.04% | 40.11% |
| OC4 | 137.91 | 22.40 | 60.08% | 37.25% |
| OC8 | 163.15 | 21.73 | 69.16% | 36.63% |
| Half4 | 115.79 | 22.61 | 56.62% | 37.81% |
| Step4 | 151.29 | 24.63 | 63.14% | 43.12% |

Eight options produced more arrivals during early transfer, but Q was more reliable when frozen at 10,000 moves. By 30,000 moves Q had also overtaken OC8 on cumulative arrivals, 873.67 versus 778.30. Learning eight policies from scratch carried a cost.

The mean gain of OC4 over its own fresh runs was 115.51 arrivals. The paired bootstrap interval was 99.49 to 131.13. Compared with Step4 the difference was −13.38, with an interval from −35.29 to 7.77. These are descriptive 95% percentile intervals from 5,000 resamples of paired seeds within each of the 25 fixed goals. There are only four repetitions per goal. No interval covers a change of map or corrects for multiple comparisons. The [trial records](../results/transfer.jsonl) include all checkpoints and failures.

## What if I change only the stopping rule?

After seeing the Step4 result I [retrained and checked](../options_lab/interventions.py) all 200 transferred OC4 and OC8 snapshots at 10,000 moves. I froze the learned tables and overrode one rule at a time. The selector can choose the same option again. I averaged each probability and expected count over 100 fits per row.

| Skills | Learned stop | Choose each move | Keep first option | Learned calls | Calls if choosing every move |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 60.08% | 60.26% | 31.69% | 44.36 | 57.24 |
| 8 | 69.16% | 69.36% | 35.03% | 37.89 | 49.27 |

In this setting the learned rule used fewer decisions with a small drop in mean completion probability. Keeping the initial option for the entire episode produced a much larger drop. Each complete removal of one option also appears in [the intervention data](../results/interventions.json). With eight skills, removing a uniformly chosen one gave 63.94% mean completion. In 25 of the 100 fits at least one removal improved success by five percentage points or more. Picking the best removal after seeing all outcomes is a diagnostic that would require its own selection and evaluation data to deploy.

The [evaluator](../options_lab/measure.py) propagates probability over (cell, active option) pairs, absorbs goal arrivals, then distributes stopping mass back through the selector. It counts the first selection and any reselection before the next move, with no extra call after the last move. It also measures the effective number of active skills from occupancy entropy and the conditional mutual information between option and intended action given the cell. Multiple busy options can issue the same commands. These checks use the known dynamics only during evaluation.

I next [tried all 255 nonempty subsets](subsets.md), choosing a set on some starting areas and testing it on others.

## Reproduce or intervene

The [saved option sets](../options_lab/frozen.py) are from the first assigned seed, 10000, after 10,000 moves on goal (6, 6). Keep any subset, compare stopping rules, or add `--trace` to print the actual decisions, commands and slips for one run. Scores integrate over all starting positions and random outcomes.

```sh
python -m options_lab.frozen --skills 8
python -m options_lab.frozen --skills 8 --keep 0 2 6 --stop each
python -m options_lab.frozen --skills 4 --keep 0 2 --trace

python -m options_lab.transfer --out tmp --jobs 3
python -m options_lab.interventions --results tmp --jobs 2
```
