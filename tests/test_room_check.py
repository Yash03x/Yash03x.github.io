import json
from pathlib import Path

import pytest

from options_lab.room_check import check, design, estimate, summarize, table
from options_lab.rooms import CELLS, INDEX, ROOM

ROOT = Path(__file__).parents[1]


def test_balanced_new_seeds_and_all_destinations():
    first = json.loads((ROOT / "results/subsets.json").read_text())
    jobs = design()
    assert len(jobs) == 400
    assert len(set(seed for goal, seed in jobs)) == 400
    assert {seed for goal, seed in jobs}.isdisjoint(r["seed"] for r in first["runs"])
    targets = [goal for goal, _ in jobs]
    for i, room in enumerate(ROOM):
        assert targets.count(i) == (0 if room < 0 else 4)


def test_explicit_pairing_and_no_difference_control():
    rows = [
        {
            "target": [0, 0],
            "seed": i,
            "full": i / 4,
            "five": 0,
            "random_five": 0,
            "adaptive": i / 4,
            "mean_size": 8,
        }
        for i in range(4)
    ]
    assert estimate(rows)["bootstrap_95"] == [0, 0]
    assert estimate(rows)["gain"] == 0
    with pytest.raises(ValueError):
        estimate(rows[:3])
    with pytest.raises(ValueError):
        estimate(rows[:3] + [rows[0]])
    with pytest.raises(ValueError):
        summarize(rows)


def test_released_trial_assignments_and_independent_runs():
    data = json.loads((ROOT / "results/room-check.json").read_text())
    rows = data["runs"]
    assert data["summary"] == summarize(rows)
    report = (ROOT / "docs/room-check.md").read_text()
    assert "\n".join(table(data["summary"])) in report
    assert data["source_steps"] == 60_000 and data["new_goal_steps"] == 10_000
    assert data["horizon"] == 100
    for row in rows:
        for key in ("full", "adaptive", "five", "random_five"):
            assert 0 <= row[key] <= 1
        assert len(row["adaptive_masks"]) == len(row["five_masks"]) == 5
        assert all(m.bit_count() == 5 for m in row["five_masks"])
        assert all(1 <= m <= 255 for m in row["adaptive_masks"])
        goal = INDEX[tuple(row["target"])]
        assert 0 <= ROOM[goal] < 4
        weights = [4] + [25 - int(ROOM[goal] == i) for i in range(4)]
        mean = (
            sum(
                n * m.bit_count()
                for n, m in zip(weights, row["adaptive_masks"], strict=True)
            )
            / 103
        )
        assert row["mean_size"] == pytest.approx(mean)
    for i in (0, -1):
        goal, seed = design()[i]
        assert rows[i]["target"] == list(CELLS[goal])
        assert check((goal, seed)) == rows[i]


def test_controls_use_matching_seeds_and_plot_reproduces_the_recorded_maps():
    from xml.etree.ElementTree import fromstring

    from options_lab.room_plot import figure

    for source, stem in (
        ("east", "room-check"),
        ("west", "room-west"),
        ("fresh", "room-fresh"),
    ):
        data = json.loads((ROOT / "results" / f"{stem}.json").read_text())
        assert data["source"] == source
        assert data["source_steps"] == (0 if source == "fresh" else 60000)
        assert data["summary"] == summarize(data["runs"])
        assert data["runs"][0] == check(design()[0], source)
    svg = figure(ROOT / "results")
    assert svg == (ROOT / "docs/room-check.svg").read_text()
    plot = fromstring(svg)
    assert len(plot.findall(".//{*}rect/{*}title")) == 600
    assert len([p for p in plot.findall(".//{*}circle") if p.attrib["r"] == "7"]) == 4
