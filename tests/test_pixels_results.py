"""Audit the numerical records and documented tables using standard Python."""

import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from options_lab.pixels_report import summaries, tables

ROOT = Path(__file__).resolve().parents[1]


def test_fits_are_complete_and_paired():
    data = json.loads((ROOT / "results/pixels.json").read_text())
    assert data["environment"]["stack_num"] == 4
    assert data["environment"]["grayscale"]
    assert data["replay_capacity"] == 16_384 and data["target_sync_updates"] == 128
    assert Counter(
        (r["game"], r["options"], r["seed"]) for r in data["runs"]
    ) == Counter(
        product(
            ["Seaquest", "Asterix", "MsPacman", "Zaxxon", "Amidar", "Breakout", "Hero"],
            [2, 8],
            range(3),
        )
    )
    for run in data["runs"]:
        n = run["options"]
        assert run["method"] == f"oc{n}"
        assert len(run["action_names"]) == 18
        curve = run["training"]
        assert len(curve) == 8
        assert curve[-1]["steps"] == data["train_steps_per_fit"] == 65_536
        for point in curve:
            available = point["updates"] * data["streams"] - point["skipped_resets"]
            assert 0 <= available - point["steps"] < data["streams"]
        for batch in [run["before"], run]:
            episodes = batch["evaluation"]
            assert len(episodes) == data["test_episodes"] == 8
            start = 1_000_000 + 8 * run["seed"]
            assert [e["seed"] for e in episodes] == list(range(start, start + 8))
            assert mean(e["score"] for e in episodes) == batch["mean_score"]
            for e in episodes:
                assert e["terminal"] or e["truncated"]
                assert len(e["option_steps"]) == n
                assert sum(e["option_steps"]) == e["steps"]
                assert (
                    0
                    <= e["switches"]
                    < e["launches"]
                    <= e["steps"]
                    <= data["test_step_cap"]
                )
            assert len(batch["vertical_bias"]) == len(batch["action_counts"]) == n
            assert all(-1 <= x <= 1 for x in batch["vertical_bias"])
            for option, counts in enumerate(batch["action_counts"]):
                assert len(counts) == 18 and min(counts) >= 0
                assert sum(counts) == sum(e["option_steps"][option] for e in episodes)


def test_tables_match_episodes_and_documentation():
    data = json.loads((ROOT / "results/pixels.json").read_text())
    assert summaries(data["runs"]) == (data["before"], data["summary"])
    doc = (ROOT / "docs/pixels.md").read_text()
    for table in "\n".join(tables(data["runs"])).split("\n\n"):
        assert table in doc
