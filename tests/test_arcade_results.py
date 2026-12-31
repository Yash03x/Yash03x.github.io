"""The checked-in episode totals and the tables are usable without ALE or torch."""

from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean

from options_lab.arcade_summary import summarize, table

ROOT = Path(__file__).resolve().parents[1]
GAMES = {
    "Asterix": 9,
    "MsPacman": 9,
    "Seaquest": 18,
    "Zaxxon": 18,
    "Amidar": 10,
    "Breakout": 4,
    "Hero": 18,
}
METHODS = ("random", "flat", "oc", "oc0")


def test_complete_matched_ale_benchmark():
    data = json.loads((ROOT / "results/arcade.json").read_text())
    runs = data["runs"]
    assert Counter((r["game"], r["method"], r["seed"]) for r in runs) == Counter(
        product(GAMES, METHODS, range(3))
    )
    assert data["environment"]["obs_type"] == "ram"
    eval_seeds = defaultdict(set)
    for r in runs:
        assert r["actions"] == GAMES[r["game"]]
        if r["method"] == "random":
            assert not r["training"]
        else:
            assert r["training"][-1]["steps"] == data["train_steps_per_fit"] == 65_536
        batch = r["evaluation"]
        assert mean(e["score"] for e in batch) == r["mean_score"]
        if r["method"] in ("oc", "oc0"):
            steps = sum(e["steps"] for e in batch)
            assert r["steps_per_launch"] == steps / sum(e["launches"] for e in batch)
            assert (
                r["switches_per_100_steps"]
                == 100 * sum(e["switches"] for e in batch) / steps
            )
        batches = [batch]
        if r["method"] == "oc":
            assert all(e["launches"] == e["steps"] for e in r["reselect"])
            batches.append(r["reselect"])
        for batch in batches:
            assert len(batch) == data["test_episodes"] == 8
            eval_seeds[r["seed"]].add(tuple(e["seed"] for e in batch))
            for e in batch:
                assert 1 <= e["steps"] <= data["test_step_cap"]
                assert e["terminal"] or e["truncated"]
                if r["method"] in ("oc", "oc0"):
                    assert len(e["option_steps"]) == 8
                    assert min(e["option_steps"]) >= 0
                    assert sum(e["option_steps"]) == e["steps"]
                    assert 0 <= e["switches"] < e["launches"] <= e["steps"]
    assert all(len(seeds) == 1 for seeds in eval_seeds.values())
    assert (
        len({s for seeds in eval_seeds.values() for group in seeds for s in group})
        == 24
    )


def test_published_numbers_are_recomputed_from_episodes():
    data = json.loads((ROOT / "results/arcade.json").read_text())
    summary = summarize(data["runs"])
    assert summary == data["summary"]
    assert "\n".join(table(summary)) in (ROOT / "docs/arcade.md").read_text()


def test_median_uses_one_mean_per_seed_and_total_steps_per_launch():
    batches = [
        [(0, 2, 1), (8, 8, 1)],
        [(1, 8, 1), (1, 8, 1)],
        [(10, 2, 1), (12, 99, 99)],
    ]
    runs = []
    for batch in batches:
        episodes = [
            dict(
                score=r,
                steps=n,
                launches=k,
                switches=0,
                option_steps=[n, 0],
                truncated=False,
            )
            for r, n, k in batch
        ]
        runs.append(dict(game="sample", method="oc", evaluation=episodes))
    r = summarize(runs)["sample"]["oc"]
    assert r["median_score"] == 4  # median of 4, 1 and 11
    assert r["median_steps_per_launch"] == 5  # median of 5, 8 and 1.01
    assert r["median_top_option_share"] == 1


def test_cost_study_matches_the_same_games_seeds_and_episodes():
    from options_lab.arcade_summary import cost_table, merge
    import pytest

    source = ROOT / "results/arcade.json"
    path = ROOT / "results/cost.json"
    raw, charged = [json.loads(f.read_text()) for f in (source, path)]
    for key in (
        "environment",
        "train_steps_per_fit",
        "test_episodes",
        "gamma",
        "streams",
        "rollout",
        "optimizer",
        "train_epsilon",
        "test_epsilon",
        "learning_rate",
        "entropy_coefficient",
    ):
        assert charged[key] == raw[key]
    assert (
        charged["methods"]["cost"]["discounted_cost"] == raw["methods"]["oc"]["margin"]
    )
    assert charged["summary"] == summarize(charged["runs"])
    rows = merge([source, path])
    expected = {(r["game"], r["seed"]): r for r in rows if r["method"] == "oc"}
    assert len(charged["runs"]) == 21
    assert {(r["game"], r["seed"]) for r in charged["runs"]} == set(expected)
    changes = []
    for row in charged["runs"]:
        pair = expected[row["game"], row["seed"]]
        assert row["method"] == "cost" and row["actions"] == pair["actions"]
        assert row["training"][-1]["steps"] == 65_536
        assert [e["seed"] for e in row["evaluation"]] == [
            e["seed"] for e in pair["evaluation"]
        ]
        assert row["mean_score"] == mean(e["score"] for e in row["evaluation"])
        for e in row["evaluation"]:
            assert e["terminal"] and not e["truncated"]
            assert (
                0
                <= e["switches"]
                < e["launches"]
                <= e["steps"]
                == sum(e["option_steps"])
            )
        changes.append(
            (
                row["mean_score"] > pair["mean_score"],
                row["steps_per_launch"] > pair["steps_per_launch"],
            )
        )
    assert tuple(map(sum, zip(*changes))) == (9, 16)
    assert "\n".join(cost_table(summarize(rows))) in (ROOT / "docs/cost.md").read_text()
    with pytest.raises(ValueError, match="repeated fit"):
        merge([path, path])
