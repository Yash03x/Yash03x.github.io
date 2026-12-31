# Do longer options help on the original Atari tasks?

I trained neural agents in the seven [Arcade Learning Environment](https://ale.farama.org/environments/) tasks from two papers. [Bacon, Harb and Precup (2017), Figure 8](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=7) use Asterix, MsPacman, Seaquest and Zaxxon. [Harb et al. (2018), Table 1](https://cdn.aaai.org/ojs/11831/11831-13-15359-1-2-20201228.pdf#page=6) use Amidar, Asterix, Breakout and Hero.

**The eight-option agent had a higher median score than the single-policy agent on five of seven games** with a stopping margin of 0.01. Then I forced the same eight-option agent to choose again at every step. Its median score rose in five games. The comparison with one policy alone misses whether sticking with a choice helps.

This is a short RAM-based adaptation. I replaced the papers’ four-frame convolutional inputs with 128 current RAM bytes. I used synchronous on-policy updates with a fixed interaction budget. The original scores come from different training and evaluation protocols. I also ran a [separate four-frame CNN experiment](pixels.md) to check the early behavior of the policies.

## The comparison

Each game gets a fresh model for each of three seeds and three training conditions. That gives 63 fits at 65,536 agent steps each, or 4,128,768 training steps. I froze the final weights and used eight new episodes per seed. All 840 test episodes across five conditions reached game over before the cap. Each table entry is a median over three seeds. For scores I first took the mean of each seed’s eight raw episode returns.

- **Random** samples uniformly from the game’s minimal action set.
- **Flat** learns a single action policy with a value baseline. It has the same hidden layers as the other agents and fewer output parameters.
- **Eight** learns eight policies and when to stop each one. The margin is either 0 or 0.01. A positive margin discourages stopping when continuing is about as valuable as choosing again.
- **Reselect** uses the very same weights as Eight at 0.01. I forced the selector to run before every action during evaluation. The same option can win again. Both evaluations use the same seeds and random draw schedule.
- **Length** is the number of steps divided by the number of option launches across each seed’s test episodes. The initial selection and every reselection count. A long run of the same option ID can contain many launches.

| Game | Random | Flat | Eight, 0 | Eight, 0.01 | Reselect | Length, 0 | Length, 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Asterix | 268.75 | 300 | 318.75 | 262.5 | 312.5 | 4.06 | 4.16 |
| MsPacman | 255 | 693.75 | 576.25 | 456.25 | 578.75 | 60.33 | 59.15 |
| Seaquest | 85 | 230 | 230 | 280 | 285 | 62.04 | 110.84 |
| Zaxxon | 0 | 0 | 0 | 100 | 25 | 1.61 | 62.70 |
| Amidar | 2.375 | 26.75 | 33.75 | 40.625 | 41.25 | 6.12 | 8.68 |
| Breakout | 1.5 | 2.75 | 1.75 | 3.125 | 3.875 | 6.32 | 41.72 |
| Hero | 642.5 | 335.625 | 333.75 | 1420 | 1415 | 1.90 | 3.83 |

Asterix and MsPacman favored Flat over Eight at 0.01. Compared with zero margin, 0.01 increased median length on six games. Across the 21 matched game and seed pairs, length increased in 14.

**Seaquest shows why length alone is misleading.** With a margin, the median length reached 110.84 steps. Yet the busiest option accounted for a median 99.91% of steps. Forcing a new choice every step gave a median score of 285, close to 280 with learned stopping. The three seed means changed by +5, 0 and −27.5. Forcing a choice also creates more opportunities for ε exploration.

**Zaxxon shows the uncertainty.** Flat scored zero in all 24 test episodes. The eight-option agent with a margin scored in only seven of 24. Its three seed means were 562.5, 50 and 100. Forcing reselection lowered all three to 225, 0 and 25 respectively. Three fits per condition offer a small sample, and each game has its own point scale.

## How the agent learns

The [training code](../options_lab/arcade.py) scales each byte by 1/255. Two shared 128-unit ReLU layers feed linear option values, per-option softmax action distributions and sigmoid stopping probabilities. All options are available everywhere. The selector is ε-greedy over option values, with ε = 0.10 during training and 0.05 at test time. The actor samples its action in both phases.

After an action, the option that issued it checks whether to stop at the new state. Write $Q$ for its value there, $V$ for the value averaged under the selector and $\beta$ for the chance of stopping. At a rollout boundary the bootstrap is $(1-\beta)Q+\beta V$. A real terminal state contributes zero. A time limit uses the final observation before reset.

I followed the sampled trajectory through any option changes inside each 16-step rollout. I trained on the sign of the reward with discount 0.99. The action update uses the sampled return minus the current option value. The stopping loss is $\beta(Q-V+\xi)$ with the value terms held fixed. This is the immediate margin from [Bacon et al., p. 1731](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=6), corresponding to the $\tau=0$ discussion in [Harb et al., p. 3169](https://cdn.aaai.org/ojs/11831/11831-13-15359-1-2-20201228.pdf#page=5). It leaves the environment reward and the critic target unchanged. I then [added the cost to the training return](cost.md) to test what this approximation misses.

Eight synchronous streams supply 128 transitions per update. Adam uses learning rate 0.0007, entropy bonus 0.01 and gradient norm clipping at 0.5. The design adapts the 2018 advantage updates. The 2017 experiment used replay for its critic.

## Reproduce the comparison

The [episode records](../results/arcade.json) contain evaluation scores, lengths, launch and switch counts, option use and cumulative training summaries. Training points include unfinished episodes. To recompute the table using only Python, run this from the repository root.

```sh
python -m options_lab.arcade_summary
```

For fresh fits, install the optional dependencies in a Python 3.12 environment. The short run saves the learned parameters separately. The full run writes to a new file.

```sh
python -m pip install -r requirements-arcade.txt
python -m pytest -q tests/test_arcade.py tests/test_arcade_results.py
python -m options_lab.arcade --games Seaquest --methods oc --steps 1024 \
  --episodes 2 --seeds 1 --save-weights tmp/weights --out tmp/short.json
python -m options_lab.arcade --jobs 3 --out tmp/arcade.json
python -m options_lab.arcade_summary tmp/arcade.json
```

Use a multiple of 128 steps. Seeds 0, 1 and 2 initialize the networks. Each seed gets its own training streams and eight disjoint evaluation seeds, reused across methods. I reloaded all 63 trained networks and matched the original evaluation records. Retraining Asterix with margin 0.01 at seed 0 also reproduced every learned weight on this machine. Scores can vary across platforms. I also saved [all three sets of weights](../assets/) for the eight-option agent with a 0.01 margin in each game. [Choose a subset](sets.md) to test which options mattered.

I used the [official Gymnasium interface](https://ale.farama.org/getting-started/) with `ALE/<game>-v5`, default game mode and difficulty, and the minimal action set. Each command covers four emulator frames with [sticky action probability 0.25](https://ale.farama.org/env-spec/#action-repeat-stochasticity) per frame. An episode continues across lost lives. The emulator’s training limit is 108,000 frames. Evaluation ends at game over or 4,500 agent steps. For the benchmark and stochastic evaluation protocol, see [Bellemare et al. (2013)](https://ale.farama.org/citing/) and [Machado et al. (2018)](https://jair.org/index.php/jair/article/view/11182).
