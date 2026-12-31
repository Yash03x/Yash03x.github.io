"""Reconstruct the Pinball tables directly from the individual episodes."""

import argparse
import json
from pathlib import Path

import numpy as np


def means(records, key):
    return np.array([np.mean(row[key]) for row in records])


def comparisons(left, right):
    change = means(left, "return") - means(right, "return")
    return "/".join(str(mask.sum()) for mask in (change > 0, change == 0, change < 0))


def summary(data):
    budgets = data["budgets"]
    runs = {(row["count"], row["seed"]): row for row in data["runs"]}
    counts = sorted({count for count, _ in runs})
    main, probes = [], []
    for count in counts:
        rows = [runs[count, seed] for seed in data["seeds"]]
        checkpoints = [
            [row["snapshots"][i]["evaluation"] for row in rows]
            for i in range(len(budgets))
        ]
        final = checkpoints[-1]
        returns = means(final, "return")
        hits = np.array([r["hit"] for r in final])
        steps = np.array([r["steps"] for r in final])
        main.append(
            [
                count,
                *(f"{np.median(means(c, 'steps')):.1f}" for c in checkpoints),
                f"{np.median(returns):.1f}",
                f"{np.mean(returns):.1f}",
                int(np.sum(hits & (steps <= 100))),
                int(np.sum(~hits)),
            ]
        )
        if count > 1:
            first = [r["committed"] for r in rows]
            every = [r["every_step"] for r in rows]
            probes.append(
                [
                    count,
                    *(
                        f"{np.median(means(c, 'steps')):.1f}"
                        for c in (first, final, every)
                    ),
                    comparisons(final, first),
                    comparisons(final, every),
                ]
            )
    return main, probes


def stopping_counts(data, count):
    """Count decisions and paired outcomes across all episodes of a given setup."""
    rows = [r for r in data["runs"] if r["count"] == count]
    learned = [r["snapshots"][-1]["evaluation"] for r in rows]
    every = [r["every_step"] for r in rows]
    first = [r["committed"] for r in rows]
    equal = sum(
        a == b
        for left, right in zip(learned, every, strict=True)
        for a, b in zip(left["return"], right["return"], strict=True)
    )
    return [
        count,
        sum(sum(r["calls"]) for r in learned),
        sum(sum(r["calls"]) for r in every),
        sum(sum(r["switches"]) for r in learned),
        equal,
        sum(
            n <= 100 and hit
            for r in first
            for n, hit in zip(r["steps"], r["hit"], strict=True)
        ),
    ]


def print_table(header, rows):
    for row in [header, ["---:"] * len(header), *rows]:
        print("|", " | ".join(map(str, row)), "|")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", type=Path, default=Path("results/pinball.json")
    )
    data = json.loads(parser.parse_args().path.read_text())
    main, probes = summary(data)
    print_table(
        [
            "Options",
            *(f"{n:,}" for n in data["budgets"]),
            "Median return",
            "Mean return",
            "Hit by 100",
            "Timeouts",
        ],
        main,
    )
    print_table(
        ["Options", "First only", "Learned", "Every move", "vs first", "vs every move"],
        probes,
    )
    print_table(
        [
            "Options",
            "Calls",
            "Calls every move",
            "Switches",
            "Equal returns vs every move",
            "First only hits by 100",
        ],
        [stopping_counts(data, row[0]) for row in probes],
    )
