"""Check all saved option decisions using the Python standard library."""

from itertools import pairwise
import json
from pathlib import Path

from options_lab.launches import explain

ROOT = Path(__file__).resolve().parents[1]


def test_full_menus_and_event_log():
    data = json.loads((ROOT / "results/launches.json").read_text())
    source = json.loads((ROOT / "results/sets.json").read_text())
    expected = {(r["game"], r["seed"]): r["scores"]["full"][0] for r in source["runs"]}
    assert len(data) == len(expected) == 21
    for run in data:
        row = run["episode"]
        assert row["score"] == expected.pop((run["game"], run["seed"]))
        assert row["seed"] == 1_080_000 + 8 * run["seed"]
        assert row["terminal"] or row["truncated"]
        events = row["trace"]
        assert len(events) == row["launches"]
        assert sum(e["moves"] for e in events) == row["steps"]
        assert sum(e["score"] for e in events) == row["score"]
        assert (
            sum(a["option"] != b["option"] for a, b in pairwise(events))
            == row["switches"]
        )
        assert [
            sum(e["moves"] for e in events if e["option"] == i) for i in range(8)
        ] == row["option_steps"]
        for j, event in enumerate(events):
            assert 0 <= event["greedy"] < 8 and 0 <= event["option"] < 8
            assert 1 <= event["moves"] <= row["steps"]
            assert event["explore"] or event["option"] == event["greedy"]
            if j:
                assert 0 <= event["stop_draw"] < event["stop_probability"] <= 1
            else:
                assert event["stop_draw"] is event["stop_probability"] is None
        text = list(explain(row, range(8)))
        assert len(text) == len(events) + 3
        assert sum("*" in line for line in text[2:-1]) == row["switches"]
    assert not expected
