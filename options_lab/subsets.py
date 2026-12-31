"""Evaluate every nonempty subset, then select on other starting locations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .frozen import OptionSet
from .interventions import recover
from .rooms import INDEX, N, ROOM, STEP, slip_probs


def masks_for(k):
    """Column m-1 represents the option IDs whose bits are set in m."""
    if not 1 <= k <= 8:
        raise ValueError("exhaustive search supports one through eight skills")
    return (np.arange(1, 1 << k)[None, :] & (1 << np.arange(k)[:, None])) != 0


def success_by_start(pool: OptionSet, goal, horizon=100, slip=1 / 3):
    """Backward recursion for every start and every menu in one sparse product.

    W[s,o,m] conditions on o already being active. V[s,m] asks the selector
    for a fresh option. Stopping is tested on arrival and the goal absorbs.
    """
    if (
        isinstance(goal, bool)
        or not isinstance(goal, (int, np.integer))
        or not 0 <= goal < N
    ):
        raise ValueError("invalid goal")
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise ValueError("invalid horizon")
    k = pool.size
    available = masks_for(k)
    q = np.where(available[None, :, :], pool.values[:, :, None], -np.inf)
    tied = q == q.max(axis=1, keepdims=True)
    selector = tied / tied.sum(axis=1, keepdims=True)
    movement = (pool.policy / pool.policy.sum(-1, keepdims=True)) @ slip_probs(slip)
    rows = np.repeat(np.arange(N * k), 4)
    cols = (STEP[:, None, :] * k + np.arange(k)[None, :, None]).ravel()
    transition = csr_matrix((movement.ravel(), (rows, cols)), shape=(N * k, N * k))
    w = np.zeros_like(selector)
    w[goal] = 1
    beta = pool.beta[:, :, None]
    for _ in range(horizon):
        v = np.einsum("som,som->sm", selector, w)
        arrival = w + beta * (v[:, None, :] - w)
        w = (transition @ arrival.reshape(N * k, -1)).reshape(w.shape)
        w[goal] = 1
    return np.clip(np.einsum("som,som->sm", selector, w), 0, 1)


def compare(matrix, goal, k):
    """Select by the other zones, weighting each nonterminal start equally."""
    sizes = masks_for(k).sum(axis=0)
    starts = np.arange(N) != goal
    if (
        goal not in range(N)
        or matrix.shape != (N, len(sizes))
        or not np.all((0 <= matrix) & (matrix <= 1))
    ):
        raise ValueError("invalid probability table")
    results = []
    for size in (*range(1, k + 1), "any"):
        columns = (
            np.arange(len(sizes)) if size == "any" else np.flatnonzero(sizes == size)
        )
        scores = matrix[:, columns]
        means = scores[starts].mean(axis=0)
        held = []
        masks = []
        for region in sorted(set(ROOM)):
            test = starts & (ROOM == region)
            train = starts & (ROOM != region)
            # Tie break by the smallest numeric mask, including round-off ties.
            chosen = int(np.argmax(scores[train].mean(0).round(12)))
            held.extend(scores[test, chosen])
            masks.append(int(columns[chosen]) + 1)
        results.append(
            {
                "size": size,
                "uniform": round(float(means.mean()), 8),
                "mean_size": round(
                    float(
                        np.average(
                            [m.bit_count() for m in masks],
                            weights=[
                                np.count_nonzero(starts & (ROOM == region))
                                for region in sorted(set(ROOM))
                            ],
                        )
                    ),
                    8,
                ),
                "selected": round(float(np.mean(held)), 8),
                "chosen_masks": masks,
                "best_in_sample": round(float(means.max()), 8),
                "best_mask": int(columns[means.argmax()]) + 1,
            }
        )
    return results


def run(record):
    pool, goal = recover(record)
    matrix = success_by_start(pool, goal)
    table = compare(matrix, goal, pool.size)
    expected = next(
        r["evaluation"]["success"] for r in record["transfer"] if r["step"] == 10_000
    )
    if not np.isclose(table[pool.size - 1]["selected"], expected, atol=1e-7, rtol=0):
        raise ValueError(f"unmatched full set for seed {record['seed']}")
    return {
        "seed": record["seed"],
        "target": record["target"],
        "table": table,
        "success_by_mask": matrix[np.arange(N) != goal].mean(0).round(8).tolist(),
    }


def summarize(rows):
    out = []
    for i in range(9):

        def scores(key):
            return np.array([r["table"][i][key] for r in rows])

        selected = scores("selected")
        full = np.array([r["table"][7]["selected"] for r in rows])
        out.append(
            {
                "size": rows[0]["table"][i]["size"],
                "mean_size": round(float(scores("mean_size").mean()), 8),
                "uniform": round(float(scores("uniform").mean()), 8),
                "selected": round(float(selected.mean()), 8),
                "best_in_sample": round(float(scores("best_in_sample").mean()), 8),
                "beats_full_by_5_points": int(np.sum(selected - full >= 0.05)),
                "trails_full_by_5_points": int(np.sum(full - selected >= 0.05)),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--study", action="store_true", help="rebuild the 100 OC8 snapshots"
    )
    parser.add_argument("--out", type=Path, default=Path("tmp/subsets.json"))
    args = parser.parse_args()
    if not args.study:
        pool = OptionSet.load(args.results / "switch-8.npz")
        goal = INDEX[(6, 6)]
        print(
            json.dumps(compare(success_by_start(pool, goal), goal, pool.size), indent=2)
        )
        return
    records = [
        json.loads(line)
        for line in (args.results / "transfer.jsonl").read_text().splitlines()
    ]
    inputs = [r for r in records if r["method"] == "OC8"]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, row in enumerate(pool.map(run, inputs), 1):
            rows.append(row)
            if i % 10 == 0:
                print(f"Verified {i}/{len(inputs)} snapshots", flush=True)
    report = {
        "horizon": 100,
        "zone_order": ["doors", "top left", "top right", "bottom left", "bottom right"],
        "summary": summarize(rows),
        "runs": rows,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
