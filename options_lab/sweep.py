"""Compare the hard gate with the original menus in all 25 destination cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .learn import BUDGETS, METHODS, train
from .rooms import CELLS, ROOM

METHOD_IDS = (0, 2, 4)
SEEDS = tuple(range(1000, 1032))


def run_target(goal):
    ys = {}
    for method in METHOD_IDS:
        runs = [train(s, goal, method) for s in SEEDS]
        ys[METHODS[method]] = [
            [snap["hits"] for snap in rec["snapshots"]] for rec in runs
        ]
    steps, both, gate = (np.array(ys[METHODS[m]]) for m in METHOD_IDS)
    diffs = gate - both
    return {
        "index": goal,
        "xy": CELLS[goal],
        "medians": {label: np.median(v, axis=0).tolist() for label, v in ys.items()},
        "paired_median_delta": np.median(diffs, axis=0).tolist(),
        "gated_beats_both": (diffs > 0).sum(0).tolist(),
        "hits": ys,
    }


def sweep(workers=3):
    goals = [int(k) for k in np.flatnonzero(ROOM == 3)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for r in pool.map(run_target, goals):
            print(r["xy"], r["medians"], flush=True)
            rows.append(r)
    mat = np.array([[r["medians"][METHODS[i]] for i in METHOD_IDS] for r in rows])
    report = {
        "goals": len(goals),
        "higher_median_than_both": (mat[:, 2] > mat[:, 1]).sum(0).tolist(),
        "higher_median_than_steps": (mat[:, 2] > mat[:, 0]).sum(0).tolist(),
        "equal_median_to_both": (mat[:, 2] == mat[:, 1]).sum(0).tolist(),
        "equal_median_to_steps": (mat[:, 2] == mat[:, 0]).sum(0).tolist(),
        "median_of_cell_medians": {
            METHODS[m]: np.median(mat[:, i], axis=0).tolist()
            for i, m in enumerate(METHOD_IDS)
        },
    }
    print(report, flush=True)
    return {"seeds": SEEDS, "moves": BUDGETS, "summary": report, "cells": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("results/sweep.json"))
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(sweep(args.jobs), indent=2) + "\n")
