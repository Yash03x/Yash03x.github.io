# What happens if doorway skills switch off near the goal?

In the [initial two-goal experiment](../results/learning.json), the hybrid menu (Both) reached a hallway quickly and struggled to find the far corner. A primitive step is always available in that menu. With equal initial values, however, picking uniformly from six choices starts a doorway skill one time in three. Each such trip can carry the actor away from an unexplored corner for many physical moves.

I wondered whether keeping the skills for the trip across the map and switching them off near the goal would help. I designed this follow-up after seeing the first run.

- Keep primitive steps everywhere. Permit the two local doorway skills except in the goal's room and the two doorway cells touching it. If the target is itself a doorway, leave the original hybrid menu unchanged. The gate only changes where skills can start. The usual stopping rules still apply.
- Test all 25 interior cells of the lower right room. Use 32 fresh paired seeds (1000–1031), a fixed start in the upper left, 20,000 physical transitions, a one-third slip probability, ε = 0.1, α = 0.125 and γ = 0.99. Keep the choice rule, reward, reset, and time accounting fixed. Compare primitive steps, both kinds of action, and the gated hybrid.
- Count goal arrivals including exploration. Report per-target medians and the paired difference in hits between gated and unrestricted menus. Keep failures in the denominator. Check the first 1,000 transitions as well as the full budget. This measures learning and exploration together.
- Give the gate the destination room. The ungated learners have no such feature. This extra information is part of the comparison.

[Options of Interest](https://arxiv.org/abs/2001.00271) motivates studying where a skill may start. I used a hand-written binary rule and kept it fixed throughout training.

## Arrivals during training

For each cell and menu, I took the median arrival count across 32 seeds. The three menu columns show the median of those 25 cell medians. The next two columns count cells where Gated had a strictly higher median. There were no ties. For the final column, I subtracted Both from Gated within each seed, took the median of those differences for each cell, then took the median across cells.

| Moves | Steps | Both | Gated | Higher than Steps | Higher than Both | Paired change vs Both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1 | 4 | 9 | 25/25 | 18/25 | +4.5 |
| 5,000 | 8 | 42 | 92.5 | 25/25 | 20/25 | +56 |
| 20,000 | 229.5 | 178 | 440.5 | 25/25 | 24/25 | +287.5 |

**The exception at 20,000 moves was (7, 8)**, two cells to the right of the doorway at (5, 8). Coordinates start at (0, 0) in the upper left, with x increasing rightward and y downward. Gated recorded a median of 440.5 arrivals and Both recorded 448. Yet Gated finished ahead in 18 of 32 seed pairs, with a median paired change of +22 arrivals. The difference of two medians and the median of paired differences can have opposite signs. The [saved sweep](../results/sweep.json) includes every seed so both comparisons can be checked.

## A check on the location of the gate

Would shutting off skills in *any* room be enough? I [moved the gate](../options_lab/controls.py) to each of the other three rooms, keeping the same 25 destinations, 32 seeds and movement budgets. Each gate covers 27 cells, including the two adjoining doorways.

Each entry shows how many of the 25 targets had a higher median with the gate in the goal room, followed by the median gap in arrivals. Here I computed the gap for each cell by subtracting the control's median from the goal gate's median. There were no ties at any budget.

| Room with the control gate | 1,000 moves | 5,000 moves | 20,000 moves |
| --- | ---: | ---: | ---: |
| Upper left (start) | 25/25 (+7) | 25/25 (+70) | 25/25 (+329.5) |
| Upper right | 25/25 (+7) | 25/25 (+66.5) | 25/25 (+264) |
| Lower left | 25/25 (+7) | 24/25 (+64.5) | 24/25 (+260) |

The [lower-left control](../results/controls.json) came out ahead at (7, 8) at both later checkpoints, reaching 478.5 median arrivals at 20,000 moves.

On this maze the location of the gate appears to matter. Equal gate sizes still allow different exposure. The goal ends the episode, leaving 26 possible decision cells under the goal-room gate and 27 under each control. How often actors visit those cells also varies. These exploratory comparisons reuse one map, one start and one destination room. They leave the mechanism and generalization to other maps open.
