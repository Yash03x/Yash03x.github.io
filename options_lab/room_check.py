"""Repeat subset selection with new training seeds and all 100 interior goals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from functools import partial

import numpy as np

from .frozen import OptionSet
from .rooms import CELLS, INDEX, ROOM
from .subsets import compare, success_by_start
from .transfer import SOURCE, PRETRAIN, make_actor, phase

SOURCES = {"east": SOURCE, "west": INDEX[(1, 5)], "fresh": None}
NAMES = ("Top left", "Top right", "Bottom left", "Bottom right")
SEED = 50_000
REPETITIONS = 4
AFTER = 10_000


def design():
    interior = np.flatnonzero(ROOM >= 0).tolist()
    return [
        (goal, SEED + i * REPETITIONS + j)
        for i, goal in enumerate(interior)
        for j in range(REPETITIONS)
    ]


def check(job, source="east"):
    goal, seed = job
    agent = make_actor("OC8")
    if SOURCES[source] is not None:
        phase(agent, SOURCES[source], 2 * seed, (PRETRAIN,), track=False)
    record = phase(agent, goal, 2 * seed + 1, (AFTER,))[0]
    actor = OptionSet.from_agent(agent)
    scores = success_by_start(actor, goal)
    table = compare(scores, goal, actor.size)
    fixed, full, adaptive = table[4], table[7], table[8]
    assert fixed["size"] == 5 and adaptive["size"] == "any"
    if abs(full["selected"] - record["evaluation"]["success"]) > 1e-7:
        raise ValueError("forward and backward evaluations disagree")
    return {
        "target": list(CELLS[goal]),
        "seed": seed,
        "arrivals": record["hits"],
        "full": full["selected"],
        "random_five": fixed["uniform"],
        "five": fixed["selected"],
        "adaptive": adaptive["selected"],
        "mean_size": adaptive["mean_size"],
        "adaptive_masks": adaptive["chosen_masks"],
        "five_masks": fixed["chosen_masks"],
    }


def estimate(records):
    rows = sorted(records, key=lambda r: (r["target"], r["seed"]))
    if not rows or len(rows) % REPETITIONS:
        raise ValueError("expected full blocks of replicates")
    goals = [tuple(r["target"]) for r in rows]
    expected = sorted(set(goals))
    if goals != [g for g in expected for _ in range(REPETITIONS)]:
        raise ValueError("incomplete goal coverage")
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("expected unique training seeds")
    means = {
        key: round(float(np.mean([r[key] for r in rows])), 8)
        for key in ("full", "random_five", "five", "adaptive", "mean_size")
    }
    # Each paired difference uses the same fitted actor. Resample seeds
    # independently within each fixed goal, keeping goals equally weighted.
    diff = np.array([r["adaptive"] - r["full"] for r in rows])
    idx = np.random.default_rng(2409).integers(
        0, REPETITIONS, (5000, len(expected), REPETITIONS)
    )
    idx += np.arange(len(expected))[None, :, None] * REPETITIONS
    draws = diff[idx].mean(axis=(1, 2))
    return {
        "goals": len(expected),
        "fits": len(rows),
        **means,
        "gain": round(float(diff.mean()), 8),
        "bootstrap_95": np.quantile(draws, [0.025, 0.975]).round(8).tolist(),
        "goals_with_positive_mean_gain": int(
            (diff.reshape(-1, REPETITIONS).mean(1) > 0).sum()
        ),
        "gain_at_least_5_points": int((diff >= 0.05).sum()),
        "loss_at_least_5_points": int((diff <= -0.05).sum()),
    }


def summarize(rows):
    found = sorted((INDEX[tuple(row["target"])], row["seed"]) for row in rows)
    if found != sorted(design()):
        raise ValueError("assignments disagree with design")
    zones = {
        name: estimate([r for r in rows if ROOM[INDEX[tuple(r["target"])]] == i])
        for i, name in enumerate(NAMES)
    }
    return {**zones, "All": estimate(rows)}


def table(summary):
    yield "| Target room | All eight | Random five | Chosen five | Any size | Mean size | Gain in points (95% interval) |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for name, row in summary.items():
        low, high = row["bootstrap_95"]
        yield (
            f"| {name} | {row['full']:.2%} | {row['random_five']:.2%} | {row['five']:.2%} | "
            f"{row['adaptive']:.2%} | {row['mean_size']:.2f} | {100 * row['gain']:.2f} "
            f"({100 * low:.2f} to {100 * high:.2f}) |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", choices=SOURCES, default="east")
    parser.add_argument(
        "--read", type=Path, help="summarize existing records instead of fitting"
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("tmp") / f"room-{args.source}.json"
    if args.read:
        report = json.loads(args.read.read_text())
        summary = summarize(report["runs"])
    else:
        jobs = design()
        rows = []
        with ProcessPoolExecutor(args.jobs) as pool:
            for i, row in enumerate(
                pool.map(partial(check, source=args.source), jobs), 1
            ):
                rows.append(row)
                if i % 50 == 0:
                    print(f"Checked {i}/{len(jobs)} fits", flush=True)
        summary = summarize(rows)
        report = {
            "source": args.source,
            "source_steps": PRETRAIN if args.source != "fresh" else 0,
            "new_goal_steps": AFTER,
            "horizon": 100,
            "summary": summary,
            "runs": rows,
        }
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("\n".join(table(summary)))
