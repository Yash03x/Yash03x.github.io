"""Intervene on the same trained policies without an additional learning step."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .frozen import OptionSet, STOPS
from .rooms import INDEX
from .transfer import SOURCE, PRETRAIN, make_actor, phase


def outcome(actor, goal):
    return {k: round(v, 8) for k, v in actor.score(goal).items()}


def recover(record):
    """Recover a matched actor before evaluating any intervention."""
    name, seed, goal = record["method"], record["seed"], INDEX[tuple(record["target"])]
    agent = make_actor(name)
    phase(agent, SOURCE, seed * 2, (PRETRAIN,), track=False)
    phase(agent, goal, seed * 2 + 1, (10_000,), track=False)
    return OptionSet.from_agent(agent), goal


def probe(record):
    full, goal = recover(record)
    name, seed = record["method"], record["seed"]
    scores = {stop: outcome(full.actor(stop=stop), goal) for stop in STOPS}
    stored = next(x["evaluation"] for x in record["transfer"] if x["step"] == 10_000)
    for key, value in stored.items():
        if not np.isclose(value, scores["learned"][key], rtol=0, atol=1e-7):
            raise ValueError(f"unmatched snapshot {name} seed {seed}: {key}")
    removed = []
    for i in range(full.size):
        ids = [j for j in range(full.size) if j != i]
        removed.append(outcome(full.actor(ids), goal)["success"])
    return {
        "seed": seed,
        "target": record["target"],
        "method": name,
        "scores": scores,
        "success_without": removed,
    }, full if seed == 10000 else None


def summarize(rows):
    def aggregate(records):
        values = np.array([[r["scores"][s]["success"] for s in STOPS] for r in records])
        calls = np.array([[r["scores"][s]["calls"] for s in STOPS] for r in records])
        masked = np.array([r["success_without"] for r in records])
        gap = values[:, 0] - values[:, 1]
        return {
            "n": len(records),
            "mean_success": dict(
                zip(STOPS, values.mean(0).round(7).tolist(), strict=True)
            ),
            "mean_calls": dict(
                zip(STOPS, calls.mean(0).round(7).tolist(), strict=True)
            ),
            "learned_minus_each": round(float(gap.mean()), 7),
            "learned_beats_each": int((gap > 0).sum()),
            "success_remove_random": round(float(masked.mean()), 7),
            "success_remove_most_harmful": round(float(masked.min(1).mean()), 7),
            "any_removal_helps_by_5_points": int(
                (masked.max(1) - values[:, 0] >= 0.05).sum()
            ),
            "any_removal_hurts_by_5_points": int(
                (values[:, 0] - masked.min(1) >= 0.05).sum()
            ),
        }

    return {
        name: aggregate([r for r in rows if r["method"] == name])
        for name in ("OC4", "OC8")
    }


def study(folder, jobs):
    records = [
        json.loads(s) for s in (folder / "transfer.jsonl").read_text().splitlines()
    ]
    inputs = [r for r in records if r["method"] in ("OC4", "OC8")]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (row, model) in enumerate(pool.map(probe, inputs), 1):
            rows.append(row)
            if model is not None:
                model.save(folder / f"switch-{model.size}.npz")
            if i % 25 == 0:
                print(f"Reproduced and checked {i}/{len(inputs)} fits", flush=True)
    report = {
        "training_after_switch": 10000,
        "horizon": 100,
        "summary": summarize(rows),
        "runs": rows,
    }
    (folder / "interventions.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    study(args.results, args.jobs)
