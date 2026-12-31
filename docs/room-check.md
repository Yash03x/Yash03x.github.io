# Move the first goal and the advantage moves with it

I trained an eight-option actor to reach the east doorway, then changed the goal. It had 10,000 moves to adapt. With all eight skills available, its chance of finishing the new task within 100 moves averaged **68.4%** on the right side of the maze and **6.5%** on the left.

Then I changed just the *first* goal to the west doorway. The pattern flipped. Completion averaged **66.5%** on the left and **5.6%** on the right. Without pretraining it was **34.5%** on the left and **35.8%** on the right.

![Six maps of 100 destinations. With the west doorway as the first goal, the two left rooms are lighter. Moving it east makes the right rooms lighter. The middle column has no pretraining and little left-right contrast.](room-check.svg)

A square shows an average over four separately trained actors with that square as their new goal. Each score averages uniformly over all 103 possible nonterminal starts. All agents share the same map. The gold dot marks the earlier goal. A gray dot is another doorway.

## Does the smaller set still help?

My [first comparison](subsets.md) used the 25 interior goals in just the bottom right room. I kept the same selection procedure, assigned new seeds 50,000 through 50,399 to all 100 interior goals and repeated the experiment with the east doorway as the source. I added the west and untrained controls after seeing the left-right gap.

The actor learns by sampling transitions. The person choosing the menu has extra information, including the map and the new goal. For each possible starting area I used the other four areas to pick the set with the highest expected success, then scored that choice on the excluded area. Each menu stays fixed for the trip. Five separate choices are possible within a fit. Training can visit any of those states.

**Random five** averages all 56 five-skill menus. **Chosen five** picks one of those 56. **Any size** picks from all 255 nonempty menus. **Gain** compares Any size with All eight for the same trained actor. The mean size of the chosen set weights every start equally.

| Target room | All eight | Random five | Chosen five | Any size | Mean size | Gain in points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top left | 5.41% | 9.49% | 19.52% | 25.87% | 2.03 | 20.45 (19.54 to 21.36) |
| Top right | 67.81% | 50.36% | 73.14% | 75.80% | 5.06 | 7.99 (6.36 to 9.66) |
| Bottom left | 7.59% | 10.92% | 22.08% | 28.65% | 2.28 | 21.06 (19.69 to 22.44) |
| Bottom right | 69.08% | 50.04% | 72.46% | 76.87% | 5.24 | 7.79 (5.71 to 10.07) |
| All | 37.47% | 30.20% | 46.80% | 51.80% | 3.65 | 14.32 (13.54 to 15.12) |

With the east doorway as the first goal, the mean difference favored subset selection at 86 of the 100 new goals. Across the 400 fits, 263 improved by at least five percentage points and eight lost at least that much. Choosing a subset recovered some of the performance in the left rooms. In both of those rooms the result still trailed training on the new task from scratch.

## Two additional controls

I held the destination, training seed and post-switch budget fixed, changing the pretraining task or skipping it entirely.

| First goal | All eight | Any size | Mean number kept | Mean gain in percentage points |
| --- | ---: | ---: | ---: | ---: |
| [East doorway](../results/room-check.json) | 37.47% | 51.80% | 3.65 | 14.32 |
| [West doorway](../results/room-west.json) | 36.03% | 50.11% | 3.52 | 14.08 |
| [No pretraining](../results/room-fresh.json) | 35.17% | 35.44% | 4.10 | 0.27 |

The contrast matters. The largest gains from changing the menu came after a goal change. When I trained on the final goal alone, the mean gain was less than one percentage point in each room. This experiment doesn’t isolate which part of the old actor caused the gap. Its values, policies and stopping rules all transfer together.

The intervals come from 5,000 paired bootstrap resamples of the four seeds within each fixed goal. They reflect training variation on these cells. They do not account for selecting the question after the earlier experiment, changing the map or trying other training budgets.

## Reproduce

I used the same [online learner](transfer.md) and all three groups used 10,000 training moves on the new goal. East and west first received 60,000 moves toward (8, 5) and (1, 5) respectively, in zero-based coordinates. There are 1,200 fits in total, with 60 million training moves. I checked the full set against a separate forward evaluator in every fit. The [records and code](../options_lab/room_check.py) include each chosen mask.

To print the first table from its saved records and regenerate the [plot](../options_lab/room_plot.py), run

```sh
python -m options_lab.room_check --read results/room-check.json
python -m options_lab.room_plot --out tmp/room-check.svg
```

To refit all three groups, run

```sh
python -m options_lab.room_check --source east --jobs 3 --out tmp/room-check.json
python -m options_lab.room_check --source west --jobs 3 --out tmp/room-west.json
python -m options_lab.room_check --source fresh --jobs 3 --out tmp/room-fresh.json
python -m options_lab.room_plot --results tmp --out tmp/refit.svg
python -m pytest -q tests/test_room_check.py
```
