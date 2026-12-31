"""Test every nonempty subset of eight learned options in the seven ALE games."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import batched, product
import json
from pathlib import Path

import torch

from .arcade import GAMES, TEST_CAP, evaluate, load_weights, make_env
from .menus import FULL, SEARCH, TEST, TEST_OFFSET, choose, ids, table
from .sets import EVAL_SEED_OFFSET, RestrictedActor


def evaluate_masks(weights, game, seed, masks, fresh):
    """The same environment and policy seeds are used for each mask in a fit."""
    torch.set_num_threads(1)
    with make_env(game) as env:
        net = load_weights(
            weights / f"{game}-oc-{seed}.npz", int(env.action_space.n), 8
        )
    episodes, offset = (TEST, TEST_OFFSET) if fresh else (SEARCH, EVAL_SEED_OFFSET)
    scores = {}
    cuts = steps = 0
    for mask in masks:
        view = RestrictedActor(net, ids(mask))
        with make_env(game) as env:
            rows = evaluate(env, view, offset + seed, episodes)
        scores[mask] = [r["score"] for r in rows]
        cuts += sum(r["truncated"] for r in rows)
        steps += sum(r["steps"] for r in rows)
    return scores, steps, cuts


def sweep(pool, weights, configs, fresh=False):
    """Split the 255 evaluations into small batches to balance the worker load."""
    futures = {}
    output = {}
    for key, masks in configs.items():
        output[key] = ({}, 0, 0)
        for batch in batched(sorted(set(masks)), 15):
            task = pool.submit(evaluate_masks, weights, *key, batch, fresh)
            futures[task] = key
    for i, future in enumerate(as_completed(futures), 1):
        key = futures[future]
        scores, steps, cuts = future.result()
        history, n, c = output[key]
        history.update(scores)
        output[key] = history, n + steps, c + cuts
        if i % 10 == 0 or i == len(futures):
            print("test" if fresh else "search", i, "of", len(futures), flush=True)
    return output


def pack(search, planned, test):
    report = {
        "search_seed_offset": EVAL_SEED_OFFSET,
        "test_seed_offset": TEST_OFFSET,
        "search_episodes": SEARCH,
        "test_episodes": TEST,
        "episode_cap": TEST_CAP,
        "runs": [],
    }
    for (game, seed), (scores, moves, cuts) in search.items():
        masks = planned[game, seed]
        fresh, n, c = test[game, seed]
        report["runs"].append(
            {
                "game": game,
                "seed": seed,
                "scores": [scores[m] for m in range(1, FULL + 1)],
                "masks": masks,
                "test": {key: fresh[m] for key, m in masks.items()},
                "search_steps": moves,
                "search_truncations": cuts,
                "test_steps": n,
                "test_truncations": c,
            }
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("assets"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--games", nargs="+", default=GAMES, choices=GAMES)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=range(3), choices=range(3)
    )
    parser.add_argument("--out", type=Path, default=Path("tmp/menus.json"))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    configs = dict.fromkeys(product(args.games, args.seeds), range(1, FULL + 1))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        search = sweep(pool, args.weights, configs)
        planned = {
            key: choose(*key, [scores[i] for i in range(1, FULL + 1)])
            for key, (scores, _, _) in search.items()
        }
        # Commit to all four masks per fit before running any fresh test episode.
        args.out.with_suffix(".choices.json").write_text(
            json.dumps(
                [{"game": g, "seed": s, "masks": m} for (g, s), m in planned.items()],
                indent=2,
            )
            + "\n"
        )
        tests = {key: list(masks.values()) for key, masks in planned.items()}
        test = sweep(pool, args.weights, tests, fresh=True)
    report = pack(search, planned, test)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("\n".join(table(report)))


if __name__ == "__main__":
    main()
