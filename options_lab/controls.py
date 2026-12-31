"""Move the 27-state gate to each other room without moving the goal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .learn import BUDGETS, METHODS, train
from .rooms import INDEX
from .sweep import SEEDS

ANCHORS = {"upper_left": (0, 0), "upper_right": (10, 0), "lower_left": (0, 10)}


def run_controls(cell):
    goal = cell["index"]
    row = {"index": goal, "xy": cell["xy"], "controls": {}}
    gate = np.array(cell["hits"]["Gated"])
    for label, pos in ANCHORS.items():
        counts = []
        for seed in SEEDS:
            run = train(seed, goal, METHODS.index("Gated"), gate_anchor=INDEX[pos])
            counts.append([snap["hits"] for snap in run["snapshots"]])
        diff = gate - np.array(counts)
        row["controls"][label] = {
            "hits": counts,
            "medians": np.median(counts, axis=0).tolist(),
            "paired_median_delta": np.median(diff, axis=0).tolist(),
            "goal_gate_higher": (diff > 0).sum(0).tolist(),
        }
    return row


def compare(sweep, jobs):
    assert tuple(sweep["seeds"]) == SEEDS and tuple(sweep["moves"]) == BUDGETS
    cells = sweep["cells"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        outputs = list(pool.map(run_controls, cells))
    correct = np.array([x["medians"]["Gated"] for x in cells])
    summary = {}
    for label in ANCHORS:
        other = np.array([x["controls"][label]["medians"] for x in outputs])
        delta = correct - other
        summary[label] = {
            "cells_higher_for_goal_gate": (delta > 0).sum(0).tolist(),
            "cells_equal": (delta == 0).sum(0).tolist(),
            "median_difference_across_cells": np.median(delta, axis=0).tolist(),
        }
        print(label, summary[label], flush=True)
    return {"seeds": SEEDS, "moves": BUDGETS, "summary": summary, "cells": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    source = json.loads((args.results / "sweep.json").read_text())
    data = compare(source, args.jobs)
    (args.results / "controls.json").write_text(json.dumps(data, indent=2) + "\n")
