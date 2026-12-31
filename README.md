# Do eight options mean eight useful skills?

I trained agents that can choose a skill, follow it for several moves and decide when to stop. Then I froze each agent and took skills away.

In **Seaquest**, eight-option agents trained on RAM scored **290** on average. Keeping only the busiest option gave **287.5**. Removing that one gave **145.8**. In **H.E.R.O.**, both restrictions hurt. Those are means over three training seeds and eight new episodes per seed. I picked each agent’s busiest option on separate episodes. [See all seven games and individual runs.](docs/sets.md)

[Go to decision 49 in H.E.R.O.](https://yash03x.github.io/options/?game=Hero&actor=2&decision=49#games) The actor has chosen skill 5 every time so far. On move 115 it explores, tries skill 6 and switches back two moves later. You can follow the recorded decisions of all 21 actors and [try any of their 255 sets](docs/menus.md).

I built these experiments while revisiting my BTech project on options in reinforcement learning. The code and measurements here are new.

[![Two actors take 13 steps across four rooms. One chooses 13 times, the other twice.](demo/preview.png)](https://yash03x.github.io/options/)

[Arcade scores](https://yash03x.github.io/options/#games) · [Pinball replay](https://yash03x.github.io/options/#pinball) · [Test a learned set](https://yash03x.github.io/options/#trained) · [Move the goal](https://yash03x.github.io/options/?goal=corner) · [Compare trained actors](https://yash03x.github.io/options/?goal=corner&mode=learned&a=both&b=gated)

## What does an actor get to choose?

An [option](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf) specifies where it can start, what to do and when to stop. One actor can have a set of options. Each time an option ends, the actor can pick the same one again. That distinction matters when counting decisions and switches.

In the maze above, you can give each actor any of **256 subsets** of eight directed doorway skills alongside its ordinary steps. [Two skills](https://yash03x.github.io/options/?a=custom-9) can handle the first trip. Each runs in its own copy of the maze. The two actors get the same random draws for slips. The browser can plan with a known map or replay a policy learned from experience.

For the [Option-Critic](https://arxiv.org/abs/1609.05140) experiments I also let the agents learn the skills themselves. Here’s how to give two actors different subsets of the same trained policies.

```python
from options_lab.frozen import OptionSet
from options_lab.rooms import INDEX

skills = OptionSet.load("results/switch-8.npz")
goal = INDEX[(6, 6)]
for actor in (skills.actor(), skills.actor([0, 2, 6])):
    print(actor.score(goal, horizon=100))
```

This [evaluator](options_lab/measure.py) sums probabilities over every possible move, slip, option selection and stop. For a single sampled path, use `actor.rollout(goal, seed=73)`.

Try the same three skills [in the browser](https://yash03x.github.io/options/#trained). With 0, 2 and 6 the chance of finishing in 100 moves is **58.70%**. Switch to [0, 1 and 3](https://yash03x.github.io/options/?skills=11#trained) and it becomes **96.69%**. The page recomputes both the hit probability and the expected number of decisions directly from the trained tables.

## What did the old goal teach the actor?

I trained an actor to reach a doorway, moved its goal and gave it 10,000 moves to adapt. Moving the *first* goal from west to east flipped the side where the actor did well. Without pretraining, most of that contrast disappeared. Each square is a destination. The gold dot marks the original goal.

[![Heatmaps for all 100 destinations. Changing the first goal from west to east flips the two highest-scoring rooms.](docs/room-check.svg)](docs/room-check.md)

With the east doorway as the original goal, the full set of eight skills averaged **37.47%** success. Choosing a subset using the known map, goal and other starting areas raised that to **51.80%**. Without pretraining, the gain was just 0.27 percentage points. [Inspect the 1,200 fits and controls.](docs/room-check.md)

## What changed across tasks?

| Experiment | What I changed | What happened |
| --- | --- | --- |
| [Four Rooms](docs/maze.md) | Give the actor fixed skills, then move the goal away from a door. | Two decisions suffice for a 13-move trip to a doorway. A doors-only actor can loop forever when the goal is in a corner. |
| [Learning after a goal change](docs/transfer.md) | Train from experience, move the goal and compare against fresh agents at 25 destinations. | In the first 10,000 moves the eight-option agent averaged 163 arrivals after transfer and 22 from scratch. By 30,000 moves primitive Q-learning had overtaken it. |
| [All 255 learned sets](docs/subsets.md) | Choose a subset using starts outside the area being tested. | Given the map and goal, the selected set averaged 79.24% success within 100 moves, versus 69.16% with all eight. |
| [Continuous Pinball](docs/pinball.md) | Override the stopping rule of a four-option agent. | Learned stopping and choosing every move both finished 511 of 512 tests within 100 moves. Keeping the first option finished only 221 in time. |
| [Seven arcade games](docs/arcade.md) | Learn from RAM with one policy or eight. Discourage early stopping, then force a fresh choice each step. | With a stopping margin of 0.01, eight beat one on median score in five games. Reselecting every move also improved the eight-option median in five games. |
| [Discounting future decisions](docs/cost.md) | Include the cost of stopping in the critic’s training target. | The median skill lasted longer in six games. Median game scores improved in two. |
| [Learning from pixels](docs/pixels.md) | Train 42 convolutional agents across all seven games with four frames as input and a replay critic. | At 65,536 training moves the median favored eight options in four games, two options in two games, with one tie. |
| [Eight times the budget](docs/horizon.md) | Follow two Seaquest skills over 524,288 training moves. | Median moves per decision rose from 1.97 to 53.55. Both skills still leaned downward on average in all three final fits. |
| [All 5,355 arcade sets](docs/menus.md) | Try every combination per actor, then test the winner on 32 fresh episodes. | The top set beat all eight for 19 of 21 actors during selection and 9 on fresh episodes. |
| [Remove a skill](docs/sets.md) | Restrict the available options without retraining. | The busiest skill carried much of the score in Seaquest. In Asterix the mean score went up when I removed it. |

The games are **Amidar, Asterix, Breakout, H.E.R.O., Ms. Pac-Man, Seaquest and Zaxxon**, drawn from [Bacon, Harb and Precup (2017)](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf) and [Harb et al. (2018)](https://cdn.aaai.org/ojs/11831/11831-13-15359-1-2-20201228.pdf). My runs are short experiments with different training budgets. Each write-up explains its inputs, controls, failure cases and reproduction commands. The [paper notes](docs/papers.md) cover the original options framework, intra-option updates and the price of making a decision.

## Run it

Use Python 3.12 from the repository root. The first three commands read the [saved episodes](results/arcade.json), [decisions](results/launches.json) and [subset scores](results/menus.json) using only the standard library.

```sh
python -m options_lab.arcade_summary
python -m options_lab.launches --game Seaquest --seed 0
python -m options_lab.menus --game Hero --seed 2 --keep 0 2 5
```

For the maze, Pinball and tests, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m options_lab.frozen --skills 8 --keep 0 2 6 --trace
python -m options_lab.subsets
python -m options_lab.pinball_report
python -m options_lab.pixels_report
python -m options_lab.horizon_report
python -m pytest -q
```

To run an arcade agent, install the optional [Arcade Learning Environment](https://ale.farama.org/getting-started/) and PyTorch dependencies. I included [trained RAM weights](assets/) from **all 21 fits** with a 0.01 margin. Add `--seed 1` or `--seed 2` for another actor. In the default Seaquest run, option 2 was the busiest.

```sh
python -m pip install -r requirements-arcade.txt
python -m options_lab.sets --game Seaquest
python -m options_lab.sets --game Seaquest --keep 2
python -m options_lab.sets --game Seaquest --keep 0 1 3 4 5 6 7
python -m options_lab.sets --game Hero --seed 2 --keep 0 2 5 --trace 1
python -m pytest -q
```

Open [demo/index.html](demo/index.html) directly for the offline maze, Pinball and arcade comparisons. With Node 18 or newer, `node tests/browser-data.cjs` checks exported data and replays. The demo uses [DM Sans](demo/dm-sans-LICENSE.txt).
