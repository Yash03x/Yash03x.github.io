# When do shortcuts backfire?

Two actors cross the same maze in 13 moves. One chooses every step. The other makes just **two decisions**. Now move the goal to a corner. The second actor can walk straight past the room it needs.

[![Four rooms with the same 13-move route. The rings mark each actor’s decisions.](../demo/preview.png)](https://yash03x.github.io/options/)

[Try the maze](https://yash03x.github.io/options/) · [Move the goal to the corner](https://yash03x.github.io/options/?goal=corner) · [Read the papers with the code](papers.md)

I revisited my BTech project on the options framework in reinforcement learning. These experiments, their code and the measurements are new. I wanted to see what changes when I give two actors different sets of skills.

## Build a set of options

An [option](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf) says where a skill can start, how to act while it runs and when to stop. My four rooms have eight doorway skills. Each heads to a particular exit from one side. The actor can also have four one-step options.

1. **Choose skills** under Actor A. Add the north door from the top left and the east door from the top right. [These two skills](https://yash03x.github.io/options/?a=custom-9) suffice for the first trip. You can build any of 256 subsets for each actor, keeping the steps.
2. Change the goal to **Corner**. Watch the actor with only door skills loop. Give it **Both** to let it finish the trip on foot.
3. Turn on slips, then step through the replay. Both actors get the same sequence of random draws in independent copies of the maze. A ring marks a new decision. Copy the address bar to share a setup.

The planner knows the map and the goal. It minimizes discounted movement and decision costs. The **Learned** mode uses stored greedy policies from tabular learning runs with a different objective.

## What helped during training?

I started each learner from scratch, rewarded reaching the goal and reset the actor after each arrival. The table shows median goal arrivals in 20,000 moves over 32 seeds, including exploration and failed runs. One in three attempted moves slips into another direction on average.

| Goal | Steps only | Doors only | Both | Intra | Gated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Doorway | 364.5 | 657 | 635 | 543 | 635 |
| Far corner | 157.5 | 2 | 2 | 9 | 373 |

[Compare two trained actors](https://yash03x.github.io/options/?goal=corner&mode=learned&a=both&b=gated) or inspect [all 320 runs](../results/learning.json). Intra uses the same options as Both and updates every compatible option after each move. Gated disables doorway skills in the goal room and at its entrances. This gives the learner extra information about the destination.

I [tested the gate at all 25 squares](https://yash03x.github.io/options/#map) in that room with 32 fresh seeds. At 20,000 moves it had a higher median arrival count than Both at **24 of 25** destinations. The [follow-up](question.md) includes the exception and three controls that put the gate in different rooms. These results describe one map and one start.

## Can the skills learn when to stop?

For a [second experiment](https://yash03x.github.io/options/#learned-options), I trained two shared skills across four possible corner goals. The selector knows the goal. Each skill sees only the current square. I adapted the [Option-Critic gradients](https://arxiv.org/abs/1609.05140) to compute values and gradients directly from the transition model.

Charging 2 per decision instead of 0 cut the median expected number of choices in the first 100 moves from 22.51 to 1.48. The median probability of finishing within that window fell from 99.79% to 36.15%. Counting all the way to arrival flips the comparison. See [how the objective works](papers.md#can-the-actors-learn-their-own-skills) and [the eight fits at each cost](../results/actors.json).

## Reproduce the maze experiments

To rerun the planner, training comparison, gate controls and shared skills without overwriting the supplied results, run these commands from the repository root. The control comparison uses the sweep’s paired runs. The export step solves the planner for all goals and bundles the demo data. The learned subset, Pinball and arcade panels use their supplied records. Pass the export command a separate `--games` folder containing `pinball-replay.json`, `switch-8.npz` and `sets.json` to replace them.

```sh
python -m options_lab.learn --out tmp
python -m options_lab.sweep --jobs 3 --out tmp/sweep.json
python -m options_lab.controls --jobs 3 --results tmp
VECLIB_MAXIMUM_THREADS=1 python -m options_lab.actors --out tmp
python -m options_lab.export --results tmp --out tmp/data.js
```

The [map and option tables](../options_lab/rooms.py) use zero-based (column, row) coordinates. The demo counts from 1. [learned.bin](../results/learned.bin) stores one unsigned byte per action or option ID in goal, method, seed, budget, state order, as listed in [learning.json](../results/learning.json). Each `actors-*.npz` stores the seed 0 selector, action and termination probabilities for one cost. Numerical optimization can vary slightly by platform.

The demo uses [DM Sans](../demo/dm-sans-LICENSE.txt) under the SIL Open Font License.
