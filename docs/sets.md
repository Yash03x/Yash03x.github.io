# What if I take away the busiest option?

One of my [Seaquest agents](arcade.md) had eight learned policies. In its first eight evaluation episodes, it used option 2 for all but six steps. I wanted to know whether that particular skill was doing useful work.

## Change the actor, leave its weights alone

I saved the three trained agents per game with stopping margin 0.01. For each agent, I counted the steps assigned to each option in its earlier evaluation. I used the most frequent ID as its **main option**, breaking ties in favor of the lower ID. An option's number only has meaning within that training run.

Then I used eight **new** episodes per agent and condition. The interventions leave both the action policy and stopping rule of every remaining skill intact. They change which options can be selected, including during exploration.

| Condition | Available options |
| --- | --- |
| Full | All eight |
| Main only | Just the main option |
| Remove main | Seven options, excluding the main one |
| Control | Seven options, excluding the ID four places after the main one, modulo eight |

The control removes a different option using a fixed rule independent of scores. It need not match the main option's usage. This is a follow-up to a pattern I noticed in the earlier evaluation.

## How did the scores change?

Each score is the mean return across three fits and eight fresh episodes per fit. The scores here use different episodes and a different summary statistic from the [initial comparison](arcade.md). The first two columns describe the calibration episodes, averaged over fits. **Share** is the fraction of all steps spent on the main option. **Effective** counts how evenly time was split, via $\exp(-\sum_i p_i\log p_i)$ for option usage fractions $p_i$. Equal time on three skills gives 3. Spending the entire time on one gives 1.

| Game | Share | Effective | Full | Main only | Remove main | Control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amidar | 76.1% | 1.88 | 45.08 | 41.79 | 8.17 | 40.67 |
| Asterix | 68.1% | 2.21 | 247.92 | 295.83 | 258.33 | 256.25 |
| Breakout | 89.8% | 1.35 | 3.00 | 3.21 | 1.38 | 3.00 |
| Hero | 87.9% | 1.67 | 1827.92 | 1195.21 | 1226.67 | 1727.08 |
| MsPacman | 99.4% | 1.04 | 508.75 | 508.75 | 461.25 | 502.50 |
| Seaquest | 98.4% | 1.08 | 290.00 | 287.50 | 145.83 | 285.00 |
| Zaxxon | 73.9% | 2.02 | 25.00 | 16.67 | 8.33 | 25.00 |

Seaquest depended heavily on one option. Hero fared worse both when I removed its main option and when I kept only that one. Asterix actually scored higher when I took the busiest option away. I wouldn't rank these games by score since the point scales differ. See the [individual scores and paired changes](../results/sets.json).

There are only three fits per game. Episodes within each fit share weights. Using a smaller menu also changes which options get picked during the 5% exploratory selections. These numbers describe interventions on these particular agents, with no additional learning.

## Try your own set

I included the eight-option RAM weights from all three seeds of each game in [assets](../assets/). Each file contains numeric network parameters. Use Python 3.12 from the repository root.

```sh
python -m pip install -r requirements-arcade.txt
python -m options_lab.sets --game Seaquest
python -m options_lab.sets --game Seaquest --keep 2
python -m options_lab.sets --game Seaquest --keep 0 1 3 4 5 6 7
python -m options_lab.sets --game Hero --seed 2 --keep 0 2 5
python -m options_lab.sets --study --jobs 2 --out tmp/sets.json
```

The [restricted actor](../options_lab/sets.py) slices the option values, action distributions and stopping probabilities using the same sorted list. The local IDs in the output follow that list. This preserves a valid option ID even if exploration picks a different skill.

The last command reruns all 672 test episodes plus calibration from the supplied files. To start from scratch, fit all three seeds and save the weights first. The first eight episodes per fit select each main option. The second evaluation uses environment seeds 1,080,000–1,080,023, common across interventions and separate from the calibration seeds.

```sh
python -m options_lab.arcade --methods oc --jobs 3 --save-weights tmp/weights --out tmp/calibration.json
python -m options_lab.sets --study --jobs 2 --weights tmp/weights --out tmp/sets.json
```

## A decision can leave the same skill in control

In [the first Seaquest episode](https://yash03x.github.io/options/?actor=0&decision=7#games), the network issued 795 commands and scored 260. The selector ran seven times and chose skill 2 every time. On move 213, for instance, the actor drew 0.01854 against a stop probability of 0.02211. Skill 2 ended. It still had the highest value, so the actor started it again.

In [H.E.R.O. at decision 49](https://yash03x.github.io/options/?game=Hero&actor=2&decision=49#games), the selector explored. It picked 6 over the higher-valued 5. After two moves it came back to 5. The choice of skill 4 on move 135 happened for a different reason. At that point, 4 had the highest value.

I recorded [all 926 decisions](../results/launches.json) in the first search episode of each of the 21 actors. Inspect one with the Python standard library.

```sh
python -m options_lab.launches --game Seaquest --seed 0
python -m options_lab.launches --game Hero --seed 2
```

Each row covers one launch and all its moves. An asterisk marks a switch. **Greedy** is the highest-valued available skill. **Selector** says whether the actor used that value or drew uniformly from the set. A random draw can also pick the greedy skill. The rightmost column counts points earned during that run of the skill. The display rounds probabilities and draws to five decimal places.

To trace another set, install the arcade dependencies. Episode numbers start at 1. The first command below reruns the full H.E.R.O. example. The second changes both the starting episode and the available set. The last command regenerates all 21 traces from the saved weights.

```sh
python -m options_lab.sets --game Hero --seed 2 --trace 1
python -m options_lab.sets --game Hero --seed 2 --keep 0 2 5 --trace 3
python -m options_lab.launches --record tmp/launches.json
```

The [trace](../options_lab/arcade.py) reads the actor’s original draws. It uses no extra random numbers. I checked that tracing a later episode [leaves the evaluation unchanged](../tests/test_arcade_trace.py) and that all 21 scores [match the earlier full-set scores](../tests/test_launches.py).

[What happens if I try every subset and test the winner again?](menus.md)
