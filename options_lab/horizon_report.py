"""Summarize the long Seaquest runs from the included numeric records."""

import argparse
import json
from pathlib import Path
from statistics import median


def summarize(snapshot):
    records = snapshot["evaluation"]
    steps = sum(row["steps"] for row in records)
    launches = sum(row["launches"] for row in records)
    counts = [
        sum(values)
        for values in zip(*(r["option_steps"] for r in records), strict=True)
    ]
    probe = snapshot["probe"]
    if len(counts) != 2 or sum(counts) != steps or steps != probe["observations"]:
        raise ValueError("mismatched action records")
    return dict(
        score=sum(r["score"] for r in records) / len(records),
        actions_per_launch=steps / launches,
        total_variation=probe["mean_total_variation"],
        vertical_gap=probe["mean_absolute_vertical_gap"],
        opposite=probe["opposite_fraction"],
        busiest=max(counts) / steps,
    )


def table(report):
    """Medians over independent fits at the same checkpoint number."""
    paired = zip(*(row["checkpoints"] for row in report["runs"]), strict=True)
    yield "| Training moves | Score | Busiest share | Steps per launch | Action TV | Vertical gap | Opposite |"
    yield "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for checkpoints in paired:
        rows = [summarize(s) for s in checkpoints]
        low = min(s["steps"] for s in checkpoints)
        high = max(s["steps"] for s in checkpoints)
        budget = f"{low:,}" if low == high else f"{low:,}–{high:,}"
        values = {k: median(r[k] for r in rows) for k in rows[0]}
        yield (
            f"| {budget} | {values['score']:.8g} | {values['busiest']:.2%} | "
            f"{values['actions_per_launch']:.2f} | {values['total_variation']:.2%} | "
            f"{values['vertical_gap']:.2%} | {values['opposite']:.2%} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=Path, nargs="?", default=Path("results/horizon.json")
    )
    args = parser.parse_args()
    print("\n".join(table(json.loads(args.file.read_text()))))
