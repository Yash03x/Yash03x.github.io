# Does more training separate the two Seaquest policies?

In [Figure 9 of the Option-Critic paper](https://cdn.aaai.org/ojs/10916/10916-13-14444-1-2-20201228.pdf#page=7), two options specialize in upward and downward commands. At [65,536 moves](pixels.md) I saw little directional separation. I kept the same architecture and optimizer, used eight times the training budget and compared what both policies wanted to do on the same observations.

**The agents learned to stay with one skill much longer. I didn’t find a clear up/down split.** From initialization to the last checkpoint, the median number of moves per launch rose from 1.97 to 53.55. Median score went from 78.75 to 113.75. It peaked earlier at 146.25, so the last checkpoint gave a poor picture of the whole run.

![Three training runs with each checkpoint scored on 16 episodes. After training, the options last longer and use different action distributions. Scores vary across checkpoints.](horizon.svg)

## How I checked

I trained three two-option agents for 524,288 moves each. I tested at initialization and eight points during each run. At every checkpoint I used 16 evaluation seeds per agent held apart from the seven-game comparison. I reused those seeds at each checkpoint so the comparisons start under the same conditions. This gives 432 scored episodes and 48 distinct evaluation seeds, with three independently trained networks.

In each visited state I asked **both** options for their distributions over all 18 actions. I compared the distributions before sampling an action. A preference for up includes commands such as up-left and up with fire. For each option I calculated $b=P(\text{up})-P(\text{down})$.

- **Busiest share** is the fraction of moves assigned to the more frequently used option. **Steps per launch** includes reselection of the same option as another launch.
- **Action TV** is mean total variation distance, $\frac{1}{2}\sum_a|\pi_0(a)-\pi_1(a)|$. Identical policies give zero. Policies with disjoint support give one.
- **Vertical gap** is the average of $|b_0-b_1|$ over the same observations. An option can change which direction it prefers from one state to the next. Taking the absolute value first avoids cancellation. The largest possible gap is 200 percentage points.
- **Opposite** counts the share of observations where one option favors up by at least ten percentage points and the other favors down by at least ten. I chose that diagnostic threshold for this follow-up. The paper does not define it.

| Training moves | Score | Busiest share | Steps per launch | Action TV | Vertical gap | Opposite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 78.75 | 97.66% | 1.97 | 1.23% | 0.72% | 0.00% |
| 65,544–65,560 | 85 | 97.87% | 2.17 | 1.31% | 0.74% | 0.00% |
| 131,086–131,103 | 83.75 | 98.47% | 3.16 | 2.32% | 1.58% | 0.00% |
| 196,610–196,628 | 67.5 | 93.63% | 3.96 | 5.90% | 2.36% | 0.00% |
| 262,166–262,174 | 122.5 | 98.20% | 27.78 | 7.55% | 1.87% | 0.00% |
| 327,685–327,700 | 91.25 | 98.65% | 62.91 | 9.37% | 0.61% | 0.00% |
| 393,221–393,236 | 146.25 | 96.69% | 36.79 | 6.38% | 2.74% | 0.00% |
| 458,752–458,765 | 103.75 | 95.85% | 26.66 | 7.17% | 2.45% | 0.00% |
| 524,288 | 113.75 | 99.21% | 53.55 | 7.04% | 4.41% | 0.00% |

Every entry is a median of the three seed measurements. The agent trains on parallel streams, so an intermediate batch can finish up to 31 moves after a checkpoint. The last batch is masked at exactly 524,288. The scores use the unmodified game rewards. All 432 episodes ended before the 4,500-command cap.

## At the last checkpoint

| Seed | Score | Busiest share | Moves per launch | Action TV | Bias 0 | Bias 1 | Opposite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 107.5 | 97.26% | 37.92 | 8.34% | -0.06% | -4.47% | 0.000% |
| 1 | 123.75 | 99.79% | 77.32 | 7.04% | -0.51% | -8.66% | 0.000% |
| 2 | 113.75 | 99.21% | 53.55 | 5.74% | -4.03% | -8.41% | 0.000% |

Both options favored downward commands on average in all three final fits. Across **244,228 observations** from the 27 checkpoints, **zero** met the opposite-direction criterion. Smaller differences were quite common. Median action TV grew from 1.23% at initialization to 7.04% at the last checkpoint.

Why ask both policies about the same states? At the last checkpoint, the less active option controlled only **245 of 8,948** moves for seed 0, **20 of 9,742** for seed 1 and **73 of 9,210** for seed 2. The commands those policies actually issued are a thin sample from potentially different situations.

Figure 9 describes an example *sequence* that goes up under one option and down under another. My criterion asks whether the two policies strongly disagree on the same observation. An agent could exhibit the first pattern without satisfying the second.

Different checkpoints can take different routes. Strong agreement on these visits leaves open what the policies would do in states the actor rarely reaches. The experiment varies the training duration in my [pixel implementation](pixels.md). Other differences from the original paper remain.

## Run it

Recreate the table and the [training curves](../options_lab/horizon_plot.py) from the [numerical records](../results/horizon.json) with only the Python standard library.

```sh
python -m options_lab.horizon_report
python -m options_lab.horizon_plot --out tmp/curves.svg
```

The [runner](../options_lab/horizon.py) uses the same encoder, replay objective, action sampling, entropy coefficient, margin and sticky actions as the seven-game comparison. Evaluation has its own environment and random generator. A [test](../tests/test_horizon.py) compares the complete parameter tensors after a short CPU fit with and without checkpoint evaluations. The [record checks](../tests/test_horizon_results.py) cover the held-out seeds, action counts, checkpoint order, metric bounds and table.

```sh
python -m pip install -r requirements-arcade.txt
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m options_lab.horizon --device mps --steps 524288 --seeds 3 \
    --episodes 16 --out tmp/horizon.json
python -m options_lab.horizon_report tmp/horizon.json
```

I used PyTorch MPS for training. For a short CPU check, use `python -m options_lab.horizon --device cpu --steps 256 --seeds 1 --episodes 2 --out tmp/check.json`. Backend and hardware can change the sampled trajectories.
