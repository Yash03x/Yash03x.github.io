# What if the critic also pays for stopping?

A H.E.R.O. agent trained with a small stopping margin ran a skill for about four moves per launch. When I also charged the critic for future decisions, that increased to **185 moves**. The median game score fell from 1,420 to 314.375. Longer commitments can be expensive in a different way.

I compared two ways to train the same eight-option architecture on the [seven RAM tasks](arcade.md). I kept the interaction budget, seed schedules and optimizers fixed. This follow-up uses [Harb et al. (2018), equations 8–9](https://cdn.aaai.org/ojs/11831/11831-13-15359-1-2-20201228.pdf#page=4).

- **Margin** adds 0.01 only to the stopping advantage. Its critic learns from signed game rewards.
- **Cost** also subtracts the expected cost of handing control back from the return used to train the critic and action policy. The raw scores during evaluation contain no penalty.

## What changed?

Each result is the median across three training seeds. Scores are means over eight episodes per seed. Length is total steps divided by launches. Switches count actual changes of option per 100 moves. The selector can choose the same option again, which counts as another launch.

| Game | Margin score | Cost score | Margin length | Cost length | Margin switches | Cost switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Asterix | 262.5 | 256.25 | 4.16 | 12.71 | 4.48 | 1.03 |
| MsPacman | 456.25 | 573.75 | 59.15 | 119.67 | 0.18 | 0.14 |
| Seaquest | 280 | 240 | 110.84 | 75.65 | 0.06 | 0.23 |
| Zaxxon | 100 | 0 | 62.70 | 416.47 | 0.65 | 0.04 |
| Amidar | 40.625 | 32.25 | 8.68 | 22.23 | 1.54 | 0.63 |
| Breakout | 3.125 | 3.875 | 41.72 | 105.47 | 0.33 | 0.10 |
| Hero | 1420 | 314.375 | 3.83 | 185.12 | 3.28 | 0.07 |

Including future costs increased median duration on six games. Scores increased on two. In 16 of 21 matched fits, duration increased. In nine of 21 the game score increased. **Breakout and Ms. Pac-Man** improved at all three seeds. **Amidar, Seaquest and H.E.R.O.** lost points at all three. The other two games were mixed. In Asterix two of three paired scores rose even though the median fell. The order of the three agents changed.

I added these 21 fits after seeing the original margin study. The two conditions use the same episode seeds, so this is a paired follow-up. Each actor trained for only 65,536 commands. A large median shift at this budget can come from a single unstable seed. Game scores have different scales.

## How is the cost applied?

For a command taken by option $o$, the [implementation](../options_lab/arcade.py) subtracts $\gamma\eta\beta_o(s')$ at the arrival state $s'$ from the signed reward. Here $\gamma=0.99$ and $\eta=0.01$. A real terminal state has no next decision. On a nonterminal rollout boundary the return therefore ends with

$$
\operatorname{sign}(r) + \gamma\left[(1-\beta_o(s'))Q(s',o) + \beta_o(s')(V(s')-\eta)\right].
$$

Inside the rollout I use the actual next sampled option and still subtract the expected immediate charge once. The terminal step drops both bootstrap and charge. A time limit preserves both using the final observation. The selector value $V$ averages over the training policy, including exploration. There is no charge for starting the episode.

Both versions use $\beta_o(s')(Q(s',o)-V(s')+\eta)$ for the stopping loss. The cost affects that loss through the learned values. The implementation detaches the target and advantages, so the critic does not send a second gradient through the stopping probability. The [gradient tests](../tests/test_arcade.py) check the cost and margin variants against hand calculations.

## Reproduce

The [margin records](../results/arcade.json) and [cost records](../results/cost.json) suffice for the comparison table. To refit the additional agents install [the arcade requirements](../requirements-arcade.txt).

```sh
python -m options_lab.arcade_summary results/arcade.json results/cost.json
python -m options_lab.arcade --methods cost --jobs 2 --out tmp/cost.json
python -m options_lab.arcade_summary results/arcade.json tmp/cost.json
```
