"""Read the pixel experiment without PyTorch, ALE or any saved observations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .arcade_summary import summarize


def summaries(runs):
    """Aggregate the same matched episodes before and after learning."""
    initial = [dict(game=r["game"], method=r["method"], **r["before"]) for r in runs]
    return summarize(initial), summarize(runs)


def command_counts(names, counts):
    up, down = (
        sum(n for a, n in zip(names, counts, strict=True) if direction in a)
        for direction in ("UP", "DOWN")
    )
    return f"{sum(counts)} ({up}/{down})"


def tables(runs):
    groups = defaultdict(list)
    for row in sorted(runs, key=lambda r: r["seed"]):
        groups[row["game"], row["method"]].append(row)
    before, after = summaries(runs)
    yield "| Game | Options | Before | After | Change by seed | Steps per launch | Top option share |"
    yield "| --- | ---: | ---: | ---: | --- | ---: | ---: |"
    for (game, method), rows in groups.items():
        stats = after[game][method]
        changes = [
            mean(e["score"] for e in r["evaluation"])
            - mean(e["score"] for e in r["before"]["evaluation"])
            for r in rows
        ]
        yield (
            f"| {game} | {rows[0]['options']} | {before[game][method]['median_score']:.9g} "
            f"| {stats['median_score']:.9g} | {', '.join(f'{x:+.9g}' for x in changes)} "
            f"| {stats['median_steps_per_launch']:.2f} | {stats['median_top_option_share']:.2%} |"
        )
    pairs = groups.get(("Seaquest", "oc2"))
    if pairs:
        yield ""
        yield "| Seed | Before 0 | Before 1 | After 0 | After 1 | Commands 0 (up/down) | Commands 1 (up/down) |"
        yield "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        for row in pairs:
            bias = row["before"]["vertical_bias"] + row["vertical_bias"]
            values = " | ".join(f"{100 * x:+.2f}" for x in bias)
            a, b = (
                command_counts(row["action_names"], counts)
                for counts in row["action_counts"]
            )
            yield f"| {row['seed']} | {values} | {a} | {b} |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, default=Path("results/pixels.json")
    )
    print("\n".join(tables(json.loads(parser.parse_args().file.read_text())["runs"])))
