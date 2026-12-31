# Which five of the eight?

A [trained actor](transfer.md) has eight skills. I can remove any combination and leave its learned tables untouched. That gives me 255 possible actors from the same run, including 56 different ways to keep five skills.

Across 100 fits, choosing five uniformly at random gave a **51.20%** chance of reaching the new goal in 100 moves. Keeping all eight gave **69.16%**. When I used the other starting areas to decide *which* five to keep, that rose to **76.24%**.

## How I chose each set

I rebuilt the 100 eight-option fits from the [goal change experiment](../results/transfer.jsonl), 10,000 moves after switching tasks. I checked each full-set score against the original before comparing smaller sets.

For each fit, I grouped the 103 possible starting squares into five areas. Each room is one area. The four doorways together form the fifth. For each area I did the following.

1. Exclude its starting squares from the selection score.
2. Compute the mean probability of reaching the goal from all the remaining starts for each eligible subset. Keep the best subset, breaking ties at twelve decimals by the lowest integer bit mask.
3. Start in the excluded area and evaluate that subset. It stays fixed for the entire trip, even if the agent leaves the area.

Every start gets equal weight in the final average. A doorway contributes as much as any other square. The five selected sets can differ within a fit.

| Skills kept | Uniform subset | Chosen elsewhere | Best on the same starts | Improved by ≥5 points | Dropped by ≥5 points |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.75% | 40.31% | 46.26% | 24 | 71 |
| 2 | 31.01% | 58.03% | 64.34% | 25 | 64 |
| 3 | 37.60% | 67.31% | 73.68% | 30 | 48 |
| 4 | 44.38% | 74.26% | 77.67% | 35 | 24 |
| 5 | 51.20% | 76.24% | 77.82% | 36 | 5 |
| 6 | 57.82% | 75.33% | 75.96% | 35 | 3 |
| 7 | 63.94% | 72.28% | 72.67% | 24 | 1 |
| 8 | 69.16% | 69.16% | 69.16% | 0 | 0 |
| Any size | 44.49% | 79.24% | 81.02% | 36 | 2 |

**Uniform** averages over all subsets of that size. In the last row every one of the 255 sets has equal probability. **Best on the same starts** picks a single set using all the answers and scores it on those same starts. That is an optimistic reference for choosing a single set. The last two columns count fits where the choice made elsewhere changed the success probability by at least five percentage points compared with all eight.

I added **Any size** after seeing the by-size results. The selection rule tries all 255 combinations and chooses both the size and the members on the other starting areas. It kept 5.32 options on average and reached the goal 79.24% of the time. The 10.08-point mean gain over the full set was uneven. In 36 fits the gain reached five points. In two fits the loss reached five points. The [first saved actor](../results/switch-8.npz) kept all eight in every area.

There’s a reason that taking an option away can help. The selector is greedy with respect to its learned option values. Those estimates can be wrong. They also aim at discounted reward during training, while I measure the probability of finishing by a deadline. Restricting the set can change which policy gets control at many states.

This is an exploratory, **model-based selection** experiment. I know the goal and transition probabilities when scoring subsets. The actor trained on the same map, including the starting squares held out here. Rollouts can pass through those squares during selection. The split checks whether a choice based on other *starts* carries over within this particular task. New layouts and new goals would need their own tests.

I then [repeated the comparison with 400 new fits and two controls](room-check.md), moving the first goal and testing all 100 interior destinations.

## Backward and forward checks

The [backward evaluator](../options_lab/subsets.py) keeps a table of success probabilities indexed by cell, running option and available set. With no moves left only the goal succeeds. At each iteration it mixes continuation and reselection at the arrival cell, then applies the sparse movement matrix. The goal stays absorbing. A final selection gives one probability for each start and menu.

The [forward evaluator](../options_lab/measure.py) starts with probability mass on the nonterminal cells and accumulates arrivals at the goal. I checked the two directions for all 15 subsets of the four-skill snapshot at three horizons, all 100 eight-skill fits at full size and all 800 single deletions. The [tests](../tests/test_subsets.py) also change scores in an excluded area to verify that they cannot affect its menu.

## Try a set

[Pick a subset of the saved actor](https://yash03x.github.io/options/#trained) and change its stopping rule. The [JavaScript evaluator](../demo/engine.js) starts with equal mass on the 103 nonterminal squares, passes that mass through the learned action probabilities and slip model, then distributes the stopping mass among the highest-valued remaining options. It respects exact ties. Once a path reaches the goal it never makes another decision. I checked all 255 subsets under each of the three rules against the Python backward recursion.

From the repository root with [the base requirements](../requirements.txt) installed, run

```sh
python -m options_lab.subsets
python -m options_lab.frozen --skills 8 --keep 0 2 6 --trace
python -m options_lab.subsets --study --jobs 3 --out tmp/subsets.json
python -m pytest -q tests/test_subsets.py
```

The [saved results](../results/subsets.json) include every mean score and all five choices at each size for all 100 fits. For a mask `m`, bit `i` says whether skill `i` is available. Its score is at `success_by_mask[m - 1]`. For example, `0b01000101` keeps skills 0, 2 and 6. Option IDs only have meaning within a fit.
