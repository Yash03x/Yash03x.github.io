"""Bundle policy tables and aggregate results for the dependency-free demo."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from .actors import CHARGES
from .frozen import OptionSet
from .rooms import (
    ACTION,
    CELLS,
    GATES,
    GOALS,
    INDEX,
    MENUS,
    N,
    OPTIONS,
    ROOM,
    STEP,
    STOP,
    CHOICES,
)
from .plan import GAMMA, SLIPS, COSTS, solve


def atlas():
    plans = []
    residuals = []
    for slip in SLIPS:
        for charge in COSTS:
            for m in range(len(MENUS)):
                plan = solve(m, slip, charge)
                plans.append(plan.policy.astype(np.uint8))
                residuals.append(plan.residual)
    print("Planning tables:", len(plans), "max Bellman residual:", max(residuals))
    return np.stack(plans).tobytes()


def game_records(folder):
    """Keep the incoming action choices and trajectory numerics, with no game media."""
    pinball = json.loads((folder / "pinball-replay.json").read_text())
    sets = json.loads((folder / "sets.json").read_text())
    menus = json.loads((folder / "menus.json").read_text())
    lookup = {(r["game"], r["seed"]): r for r in menus["runs"]}
    recorded = json.loads((folder / "launches.json").read_text())
    traces = {(r["game"], r["seed"]): r["episode"] for r in recorded}
    games = {}
    for row in sets["runs"]:
        game = games.setdefault(row["game"], [])
        menu = lookup.pop((row["game"], row["seed"]))
        if len(menu["scores"]) != 255 or menu["scores"][-1] != row["scores"]["full"]:
            raise ValueError("missing or mismatched arcade subset data")
        game.append(
            {
                "seed": row["seed"],
                "steps": row["calibration"]["usage"],
                "scores": row["scores"],
                "menus": [
                    [int(x) if x.is_integer() else x for x in s] for s in menu["scores"]
                ],
                "masks": menu["masks"],
                "test": menu["test"],
                "episode": traces.pop((row["game"], row["seed"])),
            }
        )
    if lookup or traces:
        raise ValueError("unknown arcade fits")
    for records in games.values():
        records.sort(key=lambda r: r["seed"])
        if [r["seed"] for r in records] != [0, 1, 2]:
            raise ValueError("the score explorer expects seeds 0 through 2")
    pool = OptionSet.load(folder / "switch-8.npz")
    frozen = {
        "goal": INDEX[(6, 6)],
        "values": pool.values.tolist(),
        "policy": pool.policy.tolist(),
        "beta": pool.beta.tolist(),
    }
    return {"pinball": pinball, "arcade": games, "frozen": frozen}


def compile_data(folder, games=Path(__file__).resolve().parents[1] / "results"):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    learn = read("learning")
    for methods in learn["results"].values():
        for m in methods.values():
            del m["runs"]
    sweep = read("sweep")
    controls = read("controls")
    for cell, control in zip(sweep["cells"], controls["cells"], strict=True):
        assert cell["xy"] == control["xy"]
        del cell["hits"]
        cell["controls"] = {
            label: data["medians"][-1] for label, data in control["controls"].items()
        }
    actors = read("actors")
    points = []
    for cost in CHARGES:
        rec = [x for x in actors["runs"] if x["charge"] == cost]
        with np.load(folder / f"actors-{cost:g}.npz") as a:
            points.append(
                {
                    "cost": cost,
                    "p": float(np.median([r["success_100"] for r in rec])),
                    "n": float(np.median([r["decisions_capped_100"] for r in rec])),
                    "beta": a["beta"].T.round(4).tolist(),
                    "directions": a["pi"].argmax(-1).T.tolist(),
                    "strength": a["pi"].max(-1).T.round(3).tolist(),
                }
            )
    learned = (folder / "learned.bin").read_bytes()
    assert len(learned) == N * len(learn["goals"]) * len(learn["methods"]) * learn[
        "seeds"
    ] * len(learn["budgets"])
    return {
        "cells": CELLS,
        "gates": GATES,
        "tasks": GOALS,
        "room": ROOM.tolist(),
        "steps": STEP.tolist(),
        "init": CHOICES[2].tolist(),
        "options": OPTIONS,
        "command": ACTION.tolist(),
        "end": STOP.astype(int).tolist(),
        "gamma": GAMMA,
        "slips": SLIPS,
        "costs": COSTS,
        "menu": MENUS,
        "planned": b64encode(atlas()).decode("ascii"),
        "learned": b64encode(learned).decode("ascii"),
        "study": learn,
        "sweep": sweep,
        "actor": points,
        **game_records(games),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--games",
        type=Path,
        default=Path("results"),
        help="folder with sets.json, menus.json, launches.json, pinball-replay.json and switch-8.npz",
    )
    parser.add_argument("--out", type=Path, default=Path("demo/data.js"))
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    data = compile_data(args.results, args.games)
    args.out.write_text(
        "// Generated by python -m options_lab.export\nconst roomsData = "
        + json.dumps(data, separators=(",", ":"))
        + ";\n"
    )
