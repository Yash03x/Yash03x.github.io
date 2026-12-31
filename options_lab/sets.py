"""Evaluate a trained arcade agent with any nonempty subset of its skills.

Calibration counts select a frequently used option. All score comparisons use
a second set of episodes with seeds that did not enter that selection.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

from .arcade import GAMES, evaluate, load_weights, make_env
from .menus import TEST, TEST_OFFSET
from .launches import explain

ROSTER = ("full", "only_main", "without_main", "without_opposite")
EVAL_SEED_OFFSET = 10_000
EPISODES = 8


class RestrictedActor(nn.Module):
    """Re-index all three heads together before selection, including exploration."""

    def __init__(self, actor, allowed):
        super().__init__()
        ids = sorted(allowed)
        if (
            not ids
            or len(ids) != len(set(ids))
            or any(type(i) is not int or not 0 <= i < actor.options for i in ids)
        ):
            raise ValueError("choose distinct option IDs between 0 and K-1")
        self.actor = actor
        self.options = len(ids)
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long))

    def forward(self, x):
        q, pi, beta = self.actor(x)
        return (
            q.index_select(-1, self.ids),
            pi.index_select(-2, self.ids),
            beta.index_select(-1, self.ids),
        )


def exposure(episodes):
    counts = np.array([e["option_steps"] for e in episodes]).sum(0)
    if (
        (counts < 0).any()
        or counts.sum() != sum(e["steps"] for e in episodes)
        or counts.sum() == 0
    ):
        raise ValueError("inconsistent option counts")
    fractions = counts / counts.sum()
    used = fractions[fractions > 0]
    return {
        "main": int(np.argmax(counts)),
        "fraction": float(fractions.max()),
        "effective": float(np.exp(-np.sum(used * np.log(used)))),
        "usage": counts.tolist(),
    }


def compare(game, seed, weights, episodes=EPISODES, calibration=EPISODES):
    torch.set_num_threads(1)
    with make_env(game) as env:
        net = load_weights(
            weights / f"{game}-oc-{seed}.npz", int(env.action_space.n), 8
        )
        base = evaluate(env, net, seed, calibration)
    stats = exposure(base)
    i = stats["main"]
    # Keep the definition of the control independent of game returns. The
    # offset simply picks one distinct ID in a reproducible, symmetric way.
    keep = set(range(8))
    sets = {
        "full": keep,
        "only_main": {i},
        "without_main": keep - {i},
        "without_opposite": keep - {(i + 4) % 8},
    }
    scores = {}
    for label, ids in sets.items():
        view = RestrictedActor(net, ids)
        with make_env(game) as env:
            rows = evaluate(env, view, EVAL_SEED_OFFSET + seed, episodes)
        scores[label] = [r["score"] for r in rows]
    return {"game": game, "seed": seed, "calibration": stats, "scores": scores}


def summarize(runs):
    game_reports = {}
    for game in sorted({r["game"] for r in runs}):
        selected = [r for r in runs if r["game"] == game]

        def mean(seq):
            return round(float(np.mean(seq)), 6)

        a = np.array([[r["scores"][k] for k in ROSTER] for r in selected])
        gap = a - a[:, :1, :]
        game_reports[game] = {
            "main_fraction": mean([r["calibration"]["fraction"] for r in selected]),
            "effective_options": mean(
                [r["calibration"]["effective"] for r in selected]
            ),
            "mean_scores": {k: mean(a[:, j]) for j, k in enumerate(ROSTER)},
            "mean_gaps_from_full": {
                k: mean(gap[:, j]) for j, k in enumerate(ROSTER) if j
            },
            "per_seed_gaps": {
                k: np.mean(gap[:, j], 1).tolist() for j, k in enumerate(ROSTER) if j
            },
        }
    return game_reports


def save_report(runs, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    report = {
        "evaluation_seed_offset": EVAL_SEED_OFFSET,
        "episodes": EPISODES,
        "summary": summarize(runs),
        "runs": runs,
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("assets"))
    parser.add_argument("--game", choices=GAMES, default="Seaquest")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        choices=range(3),
        help="training seed and corresponding evaluation episodes",
    )
    parser.add_argument("--keep", type=int, nargs="+", default=list(range(8)))
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument(
        "--fresh",
        action="store_true",
        help="evaluate a single set on the 32 held-out episodes from the full sweep",
    )
    batch.add_argument(
        "--study", action="store_true", help="run all seven games with seeds 0,1,2"
    )
    parser.add_argument("--out", type=Path, default=Path("tmp/sets.json"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--trace",
        type=int,
        metavar="EPISODE",
        help="show each option decision in one episode, numbered from 1",
    )
    args = parser.parse_args()
    if args.trace is not None:
        if args.study or not 1 <= args.trace <= (TEST if args.fresh else EPISODES):
            parser.error("choose a valid one-based episode for one actor")
    if args.study:
        jobs = product(GAMES, range(3), [args.weights])
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(compare, *zip(*jobs)))
        save_report(rows, args.out)
        print(json.dumps(summarize(rows), indent=2))
    else:
        torch.set_num_threads(1)
        with make_env(args.game) as env:
            net = load_weights(
                args.weights / f"{args.game}-oc-{args.seed}.npz",
                int(env.action_space.n),
                8,
            )
            view = RestrictedActor(net, args.keep)
            offset, n = (
                (TEST_OFFSET, TEST) if args.fresh else (EVAL_SEED_OFFSET, EPISODES)
            )
            trials = evaluate(
                env, view, offset + args.seed, n, trace_episode=args.trace
            )
        if args.trace is not None:
            print("\n".join(explain(trials[args.trace - 1], view.ids.tolist())))
            return
        print(
            json.dumps(
                {
                    "game": args.game,
                    "seed": args.seed,
                    "option_ids": view.ids.tolist(),
                    "scores": [r["score"] for r in trials],
                    "option_steps_order": "local indices follow option_ids",
                    "episodes": trials,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
