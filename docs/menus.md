# Can eight episodes tell me which skills to keep?

What if the actor has learned good skills and sometimes chooses a bad one? I tried [every nonempty subset in seven arcade games](https://yash03x.github.io/options/?game=Hero&actor=2&keep=37#games) and checked the top set on fresh episodes. All the weights stayed frozen.

**The top set beat all eight skills for 19 of 21 actors during the search. On fresh episodes, it won 9 times, lost 11 and tied once.** For 19 actors, the selected set’s score minus the full set’s score was lower on the fresh episodes.

Take [Seaquest, seed 0](https://yash03x.github.io/options/?actor=0&keep=56#games). Keeping skills 3, 4 and 5 looked like an easy win, averaging 397.50 points to the full set’s 300.00. On the next 32 episodes that same set averaged 260.00 and all eight averaged 306.88. All three Seaquest agents showed a reversal.

In [Zaxxon, seed 1](https://yash03x.github.io/options/?game=Zaxxon&actor=1&keep=34#games), skills 1 and 5 still beat the full set by 171.875 points on the fresh episodes. Skill 5 on its own did even better, scoring 206.25 against the pair’s 190.625.

## How I chose a set

I started with the [21 trained RAM agents](../assets/) from the [earlier experiment](sets.md). Each actor has its own eight skills. Even two agents trained in the same game can learn very different behaviors for skill 0.

I ran each of the 255 possible sets on the same eight starting seeds within a fit. That gave **5,355 actor and set combinations** and **42,840 search episodes**. These are the same starting seeds used to test the earlier four interventions. They now serve as search data. All 672 scores for the overlapping conditions matched the first study.

The [selection rule](../options_lab/menus.py) picks the highest mean score, breaking ties in favor of fewer skills and then a smaller bit mask. I saved all the choices before starting the next batch. Four conditions played the same **32 new episode seeds** within each fit.

| Condition | Skills available |
| --- | --- |
| All | All eight |
| Pick | The top set from the eight search episodes |
| Single | The highest-scoring singleton in the search |
| Control | One other set drawn uniformly from the alternatives of the same size as Pick. For the full set the only possible control is itself. |

The same actor picks actions, tests for stopping and explores as in the [original implementation](arcade.md). At a decision it chooses from the available skills, including on exploratory moves. For the same episode number, the game and actor start with the same random seeds across sets. Their actions can lead them to different states.

## How often did it work?

Each entry averages the three independently trained agents in one game. The last column shows **fresh** score differences for training seeds 0, 1 and 2. The other columns give points per episode. Games have different scoring systems.

| Game | Search all | Search pick | Fresh all | Fresh pick | Fresh single | Fresh control | Pick − all by fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Amidar | 45.08 | 50.50 | 39.69 | 40.61 | 42.50 | 30.81 | +0.44, +2.34, +0.00 |
| Asterix | 247.92 | 443.75 | 280.21 | 266.15 | 303.12 | 264.06 | -68.75, -14.06, +40.62 |
| Breakout | 3.00 | 3.79 | 3.23 | 3.29 | 3.29 | 1.86 | -0.38, -0.06, +0.62 |
| Hero | 1827.92 | 2334.58 | 1183.70 | 1215.89 | 806.04 | 830.21 | -6.25, +232.97, -130.16 |
| MsPacman | 508.75 | 763.33 | 553.23 | 495.52 | 441.15 | 511.15 | -122.50, +99.69, -150.31 |
| Seaquest | 290.00 | 347.50 | 310.42 | 268.33 | 296.88 | 142.08 | -46.88, -76.25, -3.12 |
| Zaxxon | 25.00 | 300.00 | 27.08 | 108.33 | 116.67 | 22.92 | +31.25, +171.88, +40.62 |

Only one actor selected all eight. Four picked a single skill. On the fresh episodes the picked set beat the chosen singleton for six actors, lost for ten and tied for five. Compared with a different set of the same size, the pick won 14 times, lost six and tied once.

The answer also depends on what you count. The pick had a higher **game mean** in four of seven games, even though it lost for 11 of 21 **individual fits**. In H.E.R.O., for example, the 232.97-point gain at seed 1 outweighed both losses. There are only three fits per game, and several margins are small.

The top set must at least tie the full menu during the search because the full menu is one of the candidates. That guarantee disappears on fresh episodes. The single-skill comparison asks whether the actor still benefits from choosing among skills. The control changes which skills the actor can choose while preserving how many it can choose. A single random draw gives a noisy comparison.

## Try one of the 21 actors

[Choose a game and training seed](https://yash03x.github.io/options/?actor=0#games). Keep any combination of skills 0 through 7. The eight paired scores show how your set and all eight skills did on the search episodes. **Top set** selects the search winner for that actor. Only the four conditions above have a fresh comparison in the saved data.

The [records](../results/menus.json) contain episode scores, the chosen masks and total interaction counts. In `scores`, row `mask - 1` corresponds to the skills whose bits are set. For example, skills 0, 2 and 5 give mask 37 and row 36. Recompute the table or look up one set using the Python standard library.

```sh
python -m options_lab.menus
python -m options_lab.menus --game Hero --seed 2 --keep 0 2 5
```

For new runs, install the arcade dependencies. The first command after installation scores the same combination as the [H.E.R.O. example](https://yash03x.github.io/options/?game=Hero&actor=2&keep=37#games). The next command checks the full set on the 32 fresh episode seeds. Using those episodes to make further choices turns them into additional search data.

```sh
python -m pip install -r requirements-arcade.txt
python -m options_lab.sets --game Hero --seed 2 --keep 0 2 5
python -m options_lab.sets --game Hero --seed 2 --fresh
python -m options_lab.arcade_sweep --games Hero --seeds 2 --jobs 2 --out tmp/hero.json
python -m options_lab.arcade_sweep --jobs 6 --out tmp/menus.json
python -m options_lab.menus tmp/menus.json
```

The [sweep](../options_lab/arcade_sweep.py) uses environment seeds 1,080,000 through 1,080,023 for the search and 1,640,000 through 1,640,095 for the fresh comparison. The agent has its own random generator with the episode seed plus 2,000,000. Seeds repeat across games. The cap is 4,500 commands per episode. If two conditions choose the same mask for a fit, I simulate it once and reuse its scores.

The sweep took 26,387,131 commands across 42,840 search episodes and 2,496 separate fresh episodes after reusing identical conditions. Every episode finished before the cap.

These comparisons describe three small networks per game under one training budget. The 255 subsets of an agent all share the same learned weights. A gain here shows that restricting this actor's choices changed its score. It does not tell us how a smaller actor trained from scratch would have performed.
