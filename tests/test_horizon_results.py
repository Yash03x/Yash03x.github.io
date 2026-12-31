"""Independently check the long-run table and counts without torch or ALE."""

import json
from pathlib import Path

import pytest

from options_lab.horizon_plot import figure
from options_lab.horizon_report import summarize, table

ROOT = Path(__file__).resolve().parents[1]


def test_trajectory_and_fresh_seeds():
    study = json.loads((ROOT / "results/horizon.json").read_text())
    pilot = json.loads((ROOT / "results/pixels.json").read_text())
    old = {e["seed"] for row in pilot["runs"] for e in row["evaluation"]}
    assert (study["game"], study["options"]) == ("Seaquest", 2)
    assert study["environment"] == pilot["environment"]
    assert study["train_steps_per_fit"] == 8 * pilot["train_steps_per_fit"]
    assert [row["seed"] for row in study["runs"]] == [0, 1, 2]
    all_seeds = set()
    for row in study["runs"]:
        snapshots = row["checkpoints"]
        assert len(snapshots) == 9
        assert [p["steps"] for p in snapshots] == [0] + [
            p["steps"] for p in row["training"]
        ]
        assert snapshots[-1]["steps"] == 524_288
        assert len(row["training"]) == 8
        for point in row["training"]:
            actual = point["updates"] * 32 - point["skipped_resets"]
            assert 0 <= actual - point["steps"] < 32
        seeds = [e["seed"] for e in snapshots[0]["evaluation"]]
        first = study["evaluation_seed_base"] + study["test_episodes"] * row["seed"]
        assert seeds == list(range(first, first + 16))
        assert all_seeds.isdisjoint(seeds) and old.isdisjoint(seeds)
        all_seeds.update(seeds)
        for i, point in enumerate(snapshots):
            assert 0 <= point["steps"] - i * 65_536 < 32
            values = summarize(point)
            episodes = point["evaluation"]
            assert [e["seed"] for e in episodes] == seeds
            assert point["mean_score"] == values["score"]
            assert all(e["terminal"] or e["truncated"] for e in episodes)
            assert all(
                0 <= e["switches"] < e["launches"] <= e["steps"] <= 4500
                for e in episodes
            )
            assert all(sum(e["option_steps"]) == e["steps"] for e in episodes)
            for option in (0, 1):
                assert sum(point["action_counts"][option]) == sum(
                    e["option_steps"][option] for e in episodes
                )
            a, b = point["vertical_bias"]
            assert point["probe"]["vertical_bias"] == pytest.approx([a, b])
            assert 0 <= values["total_variation"] <= 1.000001
            assert 0.5 <= values["busiest"] <= 1
            # Jensen's inequality and the TV bound on bounded expectations.
            assert abs(a - b) <= values["vertical_gap"] + 1e-8
            assert values["vertical_gap"] <= 2 * values["total_variation"] + 2e-6
            assert 0 <= values["opposite"] <= 1
            assert 0.20 * values["opposite"] <= values["vertical_gap"] + 1e-8
    assert "\n".join(table(study)) in (ROOT / "docs/horizon.md").read_text()


def test_curves_match_report():
    report = json.loads((ROOT / "results/horizon.json").read_text())
    expected = (ROOT / "docs/horizon.svg").read_text()
    assert figure(report) == expected
    assert expected.count("<circle ") == 3 * 9 * 4
    report["runs"][0]["checkpoints"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        figure(report)
