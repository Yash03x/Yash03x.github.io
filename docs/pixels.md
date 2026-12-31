# Do two options learn to move in opposite directions?

In [Bacon, Harb and Precup (2017), Figure 9](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=7), the two options learned in Seaquest specialized in upward and downward commands. Does that distinction appear early? I trained from four stacked grayscale observations and measured both policies at each test move, including the one the agent passed over.

**No clear up/down split appeared at this budget.** Across all three Seaquest fits with two options, neither policy favored one vertical direction by even one percentage point on average. The busiest option accounted for a median 97.33% of moves, close to its 97.31% at initialization.

I [followed the two policies for 524,288 moves](horizon.md) in three longer runs. The options lasted much longer. I also measured how far apart their action distributions were on the same observations.

## What changed after 65,536 moves?

I trained with two and eight options in each game, using three seeds per setting. That gives **42 fits and 2,752,512 training transitions**. I scored each network at initialization and after training. I averaged eight held-out episode scores per fit, reusing the evaluation seeds and random draw schedule across checkpoints and option counts. All 672 scored episodes reached game over before the cap.

| Game | Options | Before | After | Change by seed | Steps per launch | Top option share |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Seaquest | 2 | 62.5 | 65 | +22.5, +2.5, -12.5 | 2.22 | 97.33% |
| Seaquest | 8 | 75 | 87.5 | +32.5, +12.5, +17.5 | 2.23 | 95.96% |
| Asterix | 2 | 243.75 | 325 | +18.75, +75, +106.25 | 2.27 | 97.72% |
| Asterix | 8 | 250 | 268.75 | -18.75, +68.75, -18.75 | 2.24 | 96.20% |
| MsPacman | 2 | 202.5 | 251.25 | +42.5, +48.75, +23.75 | 4.15 | 98.74% |
| MsPacman | 8 | 238.75 | 275 | +35, +1.25, +313.75 | 3.90 | 98.10% |
| Zaxxon | 2 | 25 | 25 | +0, +0, +0 | 2.17 | 97.02% |
| Zaxxon | 8 | 25 | 25 | -75, +0, +0 | 2.10 | 68.11% |
| Amidar | 2 | 0.125 | 0.375 | +0, +0.375, +0 | 2.21 | 97.33% |
| Amidar | 8 | 0.5 | 0.5 | +0.125, +0, +0 | 2.17 | 95.87% |
| Breakout | 2 | 1.625 | 1.125 | +0, -0.5, -0.5 | 2.28 | 97.38% |
| Breakout | 8 | 0.875 | 1 | +0.375, -0.125, +0 | 2.20 | 95.48% |
| Hero | 2 | 753.75 | 768.75 | +126.875, -308.125, +162.5 | 2.19 | 67.79% |
| Hero | 8 | 743.75 | 1096.875 | -278.125, +231.25, +641.25 | 2.44 | 96.18% |

**Before** and **After** are medians of the three fit scores. **Change by seed** subtracts each initial score from its matching final score in seed order 0, 1, 2. The last two columns give the median across final fits. A launch includes the first choice and every reselection, even if the same option wins again. Top option share is the fraction of moves made by the busiest option.

I started with Seaquest and Asterix. The ranking reversed between these games. Eight options finished ahead by 15, 22.5 and 25 points in Seaquest. Two finished ahead by 25, 18.75 and 118.75 points in Asterix. Three paired seeds per game leave considerable uncertainty about either advantage.

I then kept the settings fixed for five more games from the [two papers](arcade.md). Across all seven, the final median favored eight options in four games and two options in two games. Zaxxon tied. Some scores barely moved from initialization. In Breakout both final medians were below 1.2 points. For H.E.R.O. the eight-option agent lost 278 points on average at seed 0 and gained 641 at seed 2. I would treat this as a study of early behavior.

## What would each option do?

At each test move I asked both Seaquest policies for their action probabilities. For each option I subtracted the probability of a downward command from that of an upward command, including diagonals and combinations with fire. I averaged over all visited states in that evaluation. Positive numbers favor up. The units are **percentage points**. The last two columns show how many commands each option actually issued after training, with up and down counts in parentheses.

| Seed | Before 0 | Before 1 | After 0 | After 1 | Commands 0 (up/down) | Commands 1 (up/down) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | +0.84 | -0.02 | +0.79 | +0.05 | 4361 (1486/1433) | 123 (45/39) |
| 1 | +0.49 | -0.22 | +0.52 | -0.65 | 107 (40/35) | 3905 (1301/1291) |
| 2 | +0.53 | +0.62 | +0.04 | +0.70 | 3525 (1157/1204) | 64 (21/29) |

Consider seed 2. Option 1 issued **29 down commands and 21 up** in 64 turns. That gives a 12.5-point tilt toward down in the sampled commands. Yet on the common set of observations its probabilities favored **up by 0.70 points**. Sampling variation and the states where the selector used that option can both affect the counts.

Within a checkpoint, both options saw exactly the same states for this calculation. The agent can visit different states after learning. Option IDs are local to a fit. The [records](../results/pixels.json) also contain counts for all 18 commands by active option.

The selector alone can concentrate usage. At each launch with $K$ available options, the test selector picks a unique highest-value option with probability $0.95+0.05/K$. That is 97.5% with two options and about 95.6% with eight. Shares of moves also depend on how long each launch lasts.

## How the network learns

The [implementation](../options_lab/pixels.py) follows the shared encoder in [Figure 6](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=5). Four 84 × 84 images feed three convolutions with 32, 64 and 64 filters. Kernel widths are 8, 4 and 3 with strides 4, 2 and 1. A 512-unit dense layer feeds separate heads for option values, softmax action distributions and sigmoid stopping probabilities. All hidden layers use ReLU. The selector explores uniformly with probability 0.10 during training and 0.05 during testing. It chooses a maximum-value option otherwise. Each selected option samples its command in both phases.

For the option $o$ that acted, write $q=Q(s',o)$, $v=\max_j Q(s',j)$ and $b=\beta_o(s')$ at the next observation. A one-step estimate of the return is

$$
y=\operatorname{sign}(r)+0.99\left[(1-b)q+bv\right].
$$

A game over sets the future term to zero. A time limit retains the bootstrap at the final observation. A reset starts a new option and contributes no transition.

- **Online actor.** Each of 32 streams supplies one fresh transition per step unless resetting. The action loss is $-(y-Q(s,o))\log\pi_o(a\mid s)-0.01H(\pi_o)$, using live values and an entropy bonus. At nonterminal arrivals the stopping loss is $b(q-v+0.01)$. A near tie therefore favors continuing. The actor treats its advantage estimates as constants.
- **Replay critic.** Each update also samples 32 transitions uniformly with replacement from the latest 16,384, starting with the first batch. The critic minimizes half the squared error between $Q(s,o)$ and $y$. A frozen copy supplies both values and stopping probabilities in this target. It refreshes every 128 optimizer updates. Replay trains the value head and shared encoder. The action and stopping heads learn only from the online loss.

The [paper](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=6) describes the baseline, replay critic and online actor. My budget, vector batching, target refresh schedule and optimizer details are experimental choices. RMSprop minimizes the combined loss at learning rate 0.00025, decay 0.95, epsilon 0.01 and gradient norm limit 10. The short run cannot settle the paper’s long-run performance claims.

The [Arcade Learning Environment](https://ale.farama.org/) vector interface handles grayscale conversion, max pooling, resizing and stacking. Each command covers up to four emulator frames with sticky action probability 0.25. Each game starts with up to 30 no-op frames. The full 18-command set is available in all seven games. Losing a life does not end the episode. The configured emulator limit is 108,000 frames. Tests stop at game over or 4,500 commands and use raw scores. The [RAM study](arcade.md) also changes the action set, optimizer and return estimator, so a score difference cannot isolate the effect of the input.

## Reproduce the numbers

From the repository root, rebuild the tables from numerical records using standard Python.

```sh
python -m options_lab.pixels_report
```

For fresh fits, use Python 3.12 and the optional ALE environment. The first 12 fits took about 13 minutes and the other 30 about 31 minutes, including evaluations, on an Apple M4 Max with PyTorch MPS. A fresh fit of the two-option Seaquest model at seed 0 matched the full training and evaluation record on this machine. Numerical results may vary with hardware and backend.

```sh
python -m pip install -r requirements-arcade.txt
python -m pytest -q tests/test_pixels.py tests/test_pixels_results.py
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m options_lab.pixels --games Seaquest Asterix MsPacman Zaxxon Amidar Breakout Hero --options 2 8 \
    --seeds 3 --steps 65536 --episodes 8 --device mps --out tmp/pixels.json
python -m options_lab.pixels_report tmp/pixels.json
```

A quick CPU check uses a smaller budget.

```sh
python -m options_lab.pixels --games Seaquest --options 2 --seeds 1 \
  --steps 256 --episodes 2 --device cpu --out tmp/pixels-short.json
```

The replay buffer stores five overlapping frames per transition in memory, about 551 MiB when full. The last vector batch can include extra slots, which the learner discards. Training points include unfinished episodes. The program writes only settings and numerical measurements.
