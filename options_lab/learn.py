"""Fixed-option learning at equal budgets measured in physical transitions."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .rooms import ACTION, CHOICES, GOALS, K, N, START, STEP, STOP, motor, near_goal

GAMMA = 0.99
ALPHA = 0.125
EPSILON = 0.10
SLIP = 1 / 3
BUDGETS = (1000, 5000, 20000)
TARGETS = (GOALS["Doorway"], GOALS["Corner"])
METHODS = ("Steps", "Doors", "Both", "Intra", "Gated")
SEEDS = 32

# Convert the fixed model tables once. The simulator only sees the current sample.
STEPS = STEP.tolist()
ACTIONS = ACTION.tolist()
TERMINATES = STOP.tolist()
MENUS = [m.tolist() for m in CHOICES]
MATCH = [
    [[o for o in option_set if ACTIONS[s][o] == a] for a in range(4)]
    for s, option_set in enumerate(MENUS[2])
]


def target(reward, duration, next_value, gamma=GAMMA):
    """Reward is already discounted within the option."""
    return reward + gamma**duration * next_value


def choose(values, allowed, rng, eps):
    if rng.random() < eps:
        return rng.choice(allowed)
    high = max(values[o] for o in allowed)
    return rng.choice([o for o in allowed if values[o] == high])


def update_intra(q, s, action, nxt, done, alpha=ALPHA):
    """Credit all skills agreeing with the command, even if the motor slipped."""
    best = max(q[nxt][o] for o in MENUS[2][nxt])
    # Derive all targets from the same pre-update table, including wall hits.
    backups = [
        (o, 1.0 if done else GAMMA * (best if TERMINATES[nxt][o] else q[nxt][o]))
        for o in MATCH[s][action]
    ]
    for o, y in backups:
        q[s][o] += alpha * (y - q[s][o])


def train(seed, goal, method, budgets=BUDGETS, *, gate_anchor=None):
    """One independent continuing stream. Reset at success without consuming a move."""
    menu = MENUS[min(method, 2)]
    if gate_anchor is not None and method != 4:
        raise ValueError("a gate anchor requires the gated method")
    if method == 4:
        gate = goal if gate_anchor is None else gate_anchor
        menu = [
            MENUS[0][s] if local else MENUS[2][s]
            for s, local in enumerate(near_goal(gate))
        ]
    rng = random.Random(101000 + seed)
    noise = random.Random(230000 + seed)
    q = [[0.0] * K for _ in range(N)]
    s, option = START, None
    hits = decisions = 0
    first = None
    results = []
    trace = []
    for t in range(1, budgets[-1] + 1):
        if option is None:
            option = choose(q[s], menu[s], rng, EPSILON)
            origin = s
            total = 0.0
            duration = 0
            decisions += 1
        action = ACTIONS[s][option]
        nxt = STEPS[s][motor(action, noise.random(), SLIP)]
        done = nxt == goal
        total += GAMMA**duration * float(done)
        duration += 1
        end = done or TERMINATES[nxt][option]
        if method == 3:
            update_intra(q, s, action, nxt, done)
        elif end:
            continuation = 0.0 if done else max(q[nxt][o] for o in menu[nxt])
            y = target(total, duration, continuation)
            q[origin][option] += ALPHA * (y - q[origin][option])
        s = nxt
        if end:
            option = None
        if done:
            hits += 1
            if first is None:
                first = t
            s = START
        if t % 250 == 0:
            trace.append(hits)
        if t in budgets:
            # Reading a snapshot must not change the training RNG. The recorded
            # greedy policy resolves ties once using a separate stream.
            tie = random.Random(510000 + seed + t)
            policy = [choose(q[i], menu[i], tie, 0.0) for i in range(N)]
            results.append(
                {"moves": t, "hits": hits, "decisions": decisions, "policy": policy}
            )
    return {"seed": seed, "first": first, "snapshots": results, "learning_curve": trace}


def summary(a):
    return [float(v) for v in np.percentile(a, [25, 50, 75])]


def study(seeds=SEEDS):
    results = {}
    policies = []
    for goal in TARGETS:
        methods = {}
        for method, label in enumerate(METHODS):
            records = [train(seed, goal, method) for seed in range(seeds)]
            for rec in records:
                for snap in rec["snapshots"]:
                    policies.extend(snap.pop("policy"))
            reach = [r["first"] for r in records if r["first"] is not None]
            stats = {
                "runs_reaching_goal": len(reach),
                "first_hit_reached_only": summary(reach) if reach else None,
                "hits_at_budget": {
                    str(b): summary([r["snapshots"][i]["hits"] for r in records])
                    for i, b in enumerate(BUDGETS)
                },
                "curve": np.percentile(
                    [r["learning_curve"] for r in records], [25, 50, 75], axis=0
                ).T.tolist(),
                "runs": [
                    {k: v for k, v in r.items() if k != "learning_curve"}
                    for r in records
                ],
            }
            methods[label] = stats
            print(
                goal,
                label,
                len(reach),
                stats["first_hit_reached_only"],
                stats["hits_at_budget"],
                flush=True,
            )
        results[str(goal)] = methods
    return {
        "seeds": seeds,
        "methods": METHODS,
        "goals": TARGETS,
        "budgets": BUDGETS,
        "slip": SLIP,
        "gamma": GAMMA,
        "alpha": ALPHA,
        "epsilon": EPSILON,
        "interval": 250,
        "results": results,
    }, bytes(policies)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data, policies = study()
    (args.out / "learning.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.out / "learned.bin").write_bytes(policies)
