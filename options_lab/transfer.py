"""Do skills still help when the goal moves? An equal-transition experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from random import Random

import numpy as np

from .measure import evaluate
from .online import OptionCritic, PrimitiveQ, Rates
from .rooms import CELLS, GOALS, N, ROOM, STEP, motor

SOURCE = GOALS["Doorway"]
DESTINATIONS = tuple(int(s) for s in np.flatnonzero(ROOM == 3))
PRETRAIN = 60_000
AFTER = (0, 1_000, 5_000, 10_000, 30_000)
METHODS = ("Q", "OC1", "OC2", "OC4", "OC8", "Half4", "Step4")
SLIP = 1 / 3
RATES = Rates()
TRANSITIONS = STEP.tolist()


def make_actor(name, rates=RATES):
    if name not in METHODS:
        raise ValueError("unknown method")
    if name == "Q":
        return PrimitiveQ(N, 4, rates=rates)
    beta = {"OC1": 1.0, "Half4": 0.5, "Step4": 1.0}.get(name)
    return OptionCritic(N, 4, int(name[-1]), fixed_beta=beta, rates=rates)


def phase(agent, goal, seed, checkpoints, *, track=True):
    """Reset the environment, preserving the actor. Observations are just state IDs."""
    # The nth primitive transition has the same motor draw across treatments.
    starts, noise, skills, actions, stops = (Random(11 * seed + i) for i in range(5))

    def spawn():
        j = starts.randrange(N - 1)
        return j + int(j >= goal)

    s, option = spawn(), None
    hits, calls = 0, 0
    records = []

    def snapshot(t):
        r = {"step": t, "hits": hits, "calls": calls}
        if track:
            r["evaluation"] = {
                k: round(v, 8)
                for k, v in evaluate(*agent.frozen(), goal, slip=SLIP).items()
            }
        records.append(r)

    if 0 in checkpoints:
        snapshot(0)
    for t in range(1, checkpoints[-1] + 1):
        if option is None:
            option = agent.choose(s, skills)
            calls += 1
        command = agent.act(s, option, actions)
        nxt = TRANSITIONS[s][motor(command, noise.random(), SLIP)]
        reached = nxt == goal
        agent.update(s, option, command, float(reached), nxt, reached)
        if reached:
            hits += 1
            s, option = spawn(), None
        else:
            s = nxt
            if agent.returns_control(s, option, stops):
                option = None
        if t in checkpoints:
            snapshot(t)
    return records


def trial(job):
    name, goal, seed = job
    agent = make_actor(name)
    before = phase(agent, SOURCE, 2 * seed, (PRETRAIN,))[0]
    transfer = phase(agent, goal, 2 * seed + 1, AFTER)
    fresh = phase(make_actor(name), goal, 2 * seed + 1, AFTER)
    return {
        "seed": seed,
        "target": CELLS[goal],
        "method": name,
        "source": before,
        "transfer": transfer,
        "fresh": fresh,
    }


def pilot():
    """Choose only on the source task, using disjoint seeds and a fixed budget."""
    choices = (0.5, 2.0, 8.0, 16.0)
    hits = {}
    for rate in choices:
        hits[rate] = [
            phase(
                make_actor("OC4", Rates(policy=rate)),
                SOURCE,
                seed,
                (PRETRAIN,),
                track=False,
            )[0]["hits"]
            for seed in (410, 411)
        ]
    winner = max(choices, key=lambda r: sum(hits[r]))
    return {"source_seeds": [410, 411], "hits": hits, "selected_policy_step": winner}


def summarize(runs):
    """Pair within each task and seed. Resample replicates within each fixed goal."""
    goals = sorted({tuple(r["target"]) for r in runs})
    by_name = {
        name: sorted(
            [r for r in runs if r["method"] == name],
            key=lambda r: (r["target"], r["seed"]),
        )
        for name in METHODS
    }
    ids = [(r["target"], r["seed"]) for r in by_name["Q"]]
    if not ids or any(
        [(r["target"], r["seed"]) for r in rows] != ids for rows in by_name.values()
    ):
        raise ValueError("missing matched condition")
    cells = len(goals)
    size = len(ids) // cells
    if any(sum(goal == tuple(t) for t, _ in ids) != size for goal in goals):
        raise ValueError("unbalanced targets")

    rng = np.random.default_rng(820)
    idx = (
        rng.integers(0, size, (5000, cells, size))
        + np.arange(cells)[None, :, None] * size
    )

    def paired(a, b):
        gap = np.array(a) - np.array(b)
        lo, hi = np.percentile(gap[idx].mean((1, 2)), [2.5, 97.5])
        return {
            "mean_gap": round(float(np.mean(gap)), 6),
            "interval_95": [round(float(lo), 6), round(float(hi), 6)],
            "ahead": int((gap > 0).sum()),
            "tied": int((gap == 0).sum()),
        }

    def mean_snapshot(rows):
        ev = {
            k: round(float(np.mean([s["evaluation"][k] for s in rows])), 7)
            for k in rows[0]["evaluation"]
        }
        return {
            "step": rows[0]["step"],
            "hits": round(float(np.mean([r["hits"] for r in rows])), 4),
            "evaluation": ev,
        }

    avg = {}
    for name, records in by_name.items():
        avg[name] = {"source": mean_snapshot([r["source"] for r in records])}
        for phase_name in ("transfer", "fresh"):
            avg[name][phase_name] = [
                mean_snapshot([r[phase_name][i] for r in records])
                for i in range(len(AFTER))
            ]

    def values(method, phase_name="transfer"):
        return [row[phase_name][AFTER.index(10_000)]["hits"] for row in by_name[method]]

    contrasts = {
        name + " vs fresh": paired(values(name), values(name, "fresh"))
        for name in METHODS
    }
    for other in ("Q", "Step4", "Half4", "OC1", "OC2", "OC8"):
        contrasts["OC4 vs " + other] = paired(values("OC4"), values(other))
    return {"means": avg, "hits_at_10000": contrasts}


def study(jobs, out):
    selection = pilot()
    if selection["selected_policy_step"] != RATES.policy:
        raise RuntimeError(
            f"Source-task pilot differs from the recorded choice: {selection}"
        )
    specs = [
        (method, goal, 10_000 + repeat * len(DESTINATIONS) + j)
        for repeat in range(4)
        for j, goal in enumerate(DESTINATIONS)
        for method in METHODS
    ]
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, row in enumerate(pool.map(trial, specs), 1):
            runs.append(row)
            if i % 35 == 0:
                print(f"{i} / {len(specs)} completed", flush=True)
    # Store one JSON record per line to support analysis without a custom loader.
    with (out / "transfer.jsonl").open("w") as f:
        for r in runs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    report = {
        "source": CELLS[SOURCE],
        "source_moves": PRETRAIN,
        "checkpoints": AFTER,
        "slip": SLIP,
        "rates": asdict(RATES),
        "pilot": selection,
        "trials_per_condition": len(specs) // len(METHODS),
        "targets": len(DESTINATIONS),
        **summarize(runs),
    }
    (out / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["hits_at_10000"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    study(args.jobs, args.out)
