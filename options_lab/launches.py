"""Inspect the first evaluation episode of each trained actor without an emulator."""

import argparse
import json
from pathlib import Path


def explain(row, ids):
    """A compact trace in the actor's original option numbers."""
    yield f"Episode seed {row['seed']} | {row['steps']} moves | {row['launches']} launches | {row['switches']} switches | {row['score']:g} points"
    yield "First  Last   Skill  Selector   Greedy    Draw < Stop prob.  Points"
    first, previous = 1, None
    for event in row["trace"]:
        last = first + event["moves"] - 1
        skill, greedy = ids[event["option"]], ids[event["greedy"]]
        method = "explore" if event["explore"] else "greedy"
        marker = "*" if previous is not None and skill != previous else " "
        stop = (
            "start"
            if previous is None
            else f"{event['stop_draw']:.5f} < {event['stop_probability']:.5f}"
        )
        yield (
            f"{first:5} {last:5}   {skill:3}{marker}   {method:7}   {greedy:4}   "
            f"{stop:>17}   {event['score']:6g}"
        )
        previous, first = skill, last + 1
    yield "* Changed option. Each row starts with a new decision."


def record(weights):
    """Repeat one full-menu episode per fit. No frames or RAM are saved."""
    import torch
    from .arcade import GAMES, evaluate, load_weights, make_env
    from .sets import EVAL_SEED_OFFSET, EPISODES

    torch.set_num_threads(1)
    runs = []
    for game in GAMES:
        for seed in range(3):
            with make_env(game) as env:
                net = load_weights(
                    weights / f"{game}-oc-{seed}.npz", int(env.action_space.n), 8
                )
                # evaluate derives initial = 1,000,000 + offset * episodes.
                offset = (EVAL_SEED_OFFSET + seed) * EPISODES
                episode = evaluate(env, net, offset, 1, trace_episode=1)[0]
            runs.append({"game": game, "seed": seed, "episode": episode})
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", default="Seaquest")
    parser.add_argument("--seed", type=int, default=0, choices=range(3))
    parser.add_argument("--file", type=Path, default=Path("results/launches.json"))
    parser.add_argument(
        "--record",
        type=Path,
        help="replay the first episode of all 21 actors and write to this file",
    )
    parser.add_argument("--weights", type=Path, default=Path("assets"))
    args = parser.parse_args()
    if args.record:
        runs = record(args.weights)
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    else:
        runs = json.loads(args.file.read_text())
    for run in runs:
        if (args.game, args.seed) == (run["game"], run["seed"]):
            print("\n".join(explain(run["episode"], range(8))))
            return
    parser.error("choose a game in " + ", ".join(sorted({r["game"] for r in runs})))


if __name__ == "__main__":
    main()
