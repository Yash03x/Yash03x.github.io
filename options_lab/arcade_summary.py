"""Recompute the ALE comparison from episode totals using only standard Python."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def summarize(runs):
    """Aggregate episodes within each seed before comparing independent fits."""
    groups = defaultdict(list)
    for row in runs:
        groups[row["game"], row["method"]].append(row["evaluation"])
        if "reselect" in row:
            groups[row["game"], "reselect"].append(row["reselect"])
    summary = {}
    for (game, method), batches in groups.items():
        scores = [mean(e["score"] for e in batch) for batch in batches]
        result = {
            "median_score": median(scores),
            "score_range": [min(scores), max(scores)],
            "truncated_episodes": sum(e["truncated"] for b in batches for e in b),
        }
        if "launches" in batches[0][0]:
            durations, switch_rates, shares = [], [], []
            for batch in batches:
                steps = sum(e["steps"] for e in batch)
                launches = sum(e["launches"] for e in batch)
                switches = sum(e["switches"] for e in batch)
                totals = [
                    sum(col)
                    for col in zip(*(e["option_steps"] for e in batch), strict=True)
                ]
                durations.append(steps / launches)
                switch_rates.append(100 * switches / steps)
                shares.append(max(totals) / steps)
            result.update(
                median_steps_per_launch=median(durations),
                median_switches_per_100_steps=median(switch_rates),
                median_top_option_share=median(shares),
            )
        summary.setdefault(game, {})[method] = result
    return summary


def table(summary):
    """The standard comparison. Leave unavailable arms blank for smaller runs."""
    yield "| Game | Random | Flat | Eight, 0 | Eight, 0.01 | Reselect | Length, 0 | Length, 0.01 |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for game, methods in summary.items():
        cells = [game]
        for name in ("random", "flat", "oc0", "oc", "reselect"):
            cells.append(
                f"{methods[name]['median_score']:.9g}" if name in methods else "—"
            )
        for name in ("oc0", "oc"):
            cells.append(
                f"{methods[name]['median_steps_per_launch']:.2f}"
                if name in methods
                else "—"
            )
        yield "| " + " | ".join(cells) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, default=Path("results/arcade.json")
    )
    args = parser.parse_args()
    print("\n".join(table(summarize(json.loads(args.file.read_text())["runs"]))))
