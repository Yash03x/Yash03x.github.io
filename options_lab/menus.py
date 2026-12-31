"""Select a skill set on one batch of episodes, then score it on fresh games."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

FULL = 255
SEARCH = 8
TEST = 32
TEST_OFFSET = 20_000


def ids(mask):
    """Bit zero is option zero. An empty menu cannot start an episode."""
    if type(mask) is not int or not 1 <= mask <= FULL:
        raise ValueError("choose a nonempty subset of the eight options")
    return [i for i in range(8) if mask & (1 << i)]


def choose(game, seed, scores):
    """Use only the search episodes. Break ties by set size and then mask."""
    if len(scores) != FULL or any(len(row) != SEARCH for row in scores):
        raise ValueError("need eight scores for each mask from 1 to 255")

    def key(mask):
        return -sum(scores[mask - 1]), mask.bit_count(), mask

    selected = min(range(1, FULL + 1), key=key)
    single = min((1 << i for i in range(8)), key=key)
    controls = [
        m
        for m in range(1, FULL + 1)
        if m.bit_count() == selected.bit_count() and m != selected
    ]
    # A uniformly sampled alternative of the same size. Only the full set
    # lacks an alternative, in which case the control must equal it.
    control = Random(f"control/{game}/{seed}").choice(controls) if controls else FULL
    return {"full": FULL, "selected": selected, "single": single, "control": control}


def summarize(rows):
    """Keep scores on their own game scales and weight each fit equally."""
    for game in sorted({r["game"] for r in rows}):
        runs = [r for r in rows if r["game"] == game]
        search, test = {}, {}
        for key in ("full", "selected", "single", "control"):
            search[key] = mean(mean(r["scores"][r["masks"][key] - 1]) for r in runs)
            test[key] = mean(mean(r["test"][key]) for r in runs)
        gaps = [mean(r["test"]["selected"]) - mean(r["test"]["full"]) for r in runs]
        yield game, search, test, gaps


def table(report):
    yield "| Game | Search all | Search pick | Fresh all | Fresh pick | Fresh single | Fresh control | Pick − all by fit |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    for game, search, test, gaps in summarize(report["runs"]):
        delta = ", ".join(f"{g:+.2f}" for g in gaps)
        yield (
            f"| {game} | {search['full']:.2f} | {search['selected']:.2f} | "
            f"{test['full']:.2f} | {test['selected']:.2f} | {test['single']:.2f} | "
            f"{test['control']:.2f} | {delta} |"
        )


def inspect(row, keep):
    """Return one saved search comparison with its separately tested conditions."""
    if (
        not keep
        or len(keep) != len(set(keep))
        or any(type(i) is not int or not 0 <= i < 8 for i in keep)
    ):
        raise ValueError("choose distinct skill IDs from 0 to 7")
    mask = sum(1 << i for i in keep)
    batch = row["scores"]
    return {
        "game": row["game"],
        "seed": row["seed"],
        "search": {
            "keep": ids(mask),
            "scores": batch[mask - 1],
            "mean": mean(batch[mask - 1]),
            "all_mean": mean(batch[-1]),
        },
        "fresh": {
            key: {"keep": ids(m), "mean": mean(row["test"][key])}
            for key, m in row["masks"].items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=Path, nargs="?", default=Path("results/menus.json")
    )
    parser.add_argument("--game", help="look up one trained actor")
    parser.add_argument("--seed", type=int, choices=range(3))
    parser.add_argument("--keep", type=int, nargs="+", help="skill IDs to keep")
    args = parser.parse_args()
    report = json.loads(args.file.read_text())
    if args.game is None:
        if args.seed is not None or args.keep is not None:
            parser.error("choose --game to inspect a particular actor")
        print("\n".join(table(report)))
    else:
        seed = args.seed or 0
        target = next(
            (r for r in report["runs"] if r["game"] == args.game and r["seed"] == seed),
            None,
        )
        if target is None:
            parser.error("unknown actor, see the table for available games")
        try:
            print(json.dumps(inspect(target, args.keep or list(range(8))), indent=2))
        except ValueError as exc:
            parser.error(str(exc))
