"""Check the selection rule and every reported score using only saved episodes."""

from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

import pytest

from options_lab.menus import (
    FULL,
    SEARCH,
    TEST,
    TEST_OFFSET,
    choose,
    ids,
    inspect,
    table,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bad", [0, -1, 256, True, 1.5])
def test_empty_or_invalid_set(bad):
    with pytest.raises(ValueError):
        ids(bad)


def test_menu_ties_and_control_size():
    assert ids(69) == [0, 2, 6]
    assert ids(255) == list(range(8))
    rows = [[0.0] * SEARCH for _ in range(FULL)]
    with pytest.raises(ValueError):
        choose("Hero", 2, rows[1:])
    rows[2] = rows[8] = rows[16] = [1.0] * SEARCH
    pair = choose("Hero", 2, rows)
    assert pair["selected"] == 3 and pair["single"] == 1
    assert pair["control"] != 3 and len(ids(pair["control"])) == 2
    assert pair == choose("Hero", 2, rows)
    rows[7] = [1.0] * SEARCH
    assert choose("Hero", 2, rows)["selected"] == 8
    rows[-1] = [2.0] * SEARCH
    assert choose("Hero", 2, rows)["control"] == FULL


def test_all_episode_sets_match_the_earlier_interventions():
    data = json.loads((ROOT / "results/menus.json").read_text())
    pilot = json.loads((ROOT / "results/sets.json").read_text())
    old = {(r["game"], r["seed"]): r for r in pilot["runs"]}
    assert len(old) == 21
    assert Counter((r["game"], r["seed"]) for r in data["runs"]) == Counter(
        product(pilot["summary"], range(3))
    )
    assert data["search_seed_offset"] == pilot["evaluation_seed_offset"] == 10_000
    assert data["search_episodes"] == pilot["episodes"] == SEARCH == 8
    assert data["test_episodes"] == TEST == 32
    assert data["test_seed_offset"] == TEST_OFFSET == 20_000
    assert (data["search_seed_offset"] + 3) * SEARCH <= TEST_OFFSET * TEST
    assert data["episode_cap"] == 4500
    for r in data["runs"]:
        game, seed = r["game"], r["seed"]
        source = old[game, seed]
        scores, masks, test = r["scores"], r["masks"], r["test"]
        i = source["calibration"]["main"]
        for key, mask in {
            "full": 255,
            "only_main": 1 << i,
            "without_main": 255 ^ (1 << i),
            "without_opposite": 255 ^ (1 << ((i + 4) % 8)),
        }.items():
            assert scores[mask - 1] == source["scores"][key]
        assert masks == choose(game, seed, scores)
        preview = inspect(r, [5, 0, 2])
        assert preview["search"]["keep"] == [0, 2, 5]
        assert preview["search"]["scores"] == scores[36]
        assert preview["search"]["all_mean"] == sum(scores[254]) / 8
        assert preview["fresh"]["selected"]["mean"] == sum(test["selected"]) / 32
        assert set(test) == set(masks) == {"full", "selected", "single", "control"}
        assert len(ids(masks["control"])) == len(ids(masks["selected"]))
        totals = list(map(sum, scores))
        assert max(totals) == totals[masks["selected"] - 1]
        assert (
            max(totals[(1 << j) - 1] for j in range(8)) == totals[masks["single"] - 1]
        )
        assert all(math.isfinite(x) for row in scores for x in row)
        for key, row in test.items():
            assert len(row) == TEST and all(map(math.isfinite, row))
            for other in test:
                if masks[key] == masks[other]:
                    assert row == test[other]
        for prefix, count in [
            ("search", FULL * SEARCH),
            ("test", len(set(masks.values())) * TEST),
        ]:
            assert 0 <= r[prefix + "_truncations"] <= count
            assert count <= r[prefix + "_steps"] <= count * data["episode_cap"]
    assert "\n".join(table(data)) in (ROOT / "docs/menus.md").read_text()


@pytest.mark.parametrize("bad", [[], [-1], [8], [0, 0], [False]])
def test_lookup_rejects_invalid_ids(bad):
    with pytest.raises(ValueError, match="skill IDs"):
        inspect({}, bad)


def test_fresh_results_are_counted_per_fit():
    runs = json.loads((ROOT / "results/menus.json").read_text())["runs"]
    differences = []
    for run in runs:
        fresh = run["test"]
        search = run["scores"]
        picked = run["masks"]["selected"]
        delta = sum(search[picked - 1]) - sum(search[254])
        gap = sum(fresh["selected"]) - sum(fresh["full"])
        differences.append((delta / 8, gap / 32))
    assert sum(d > 0 for d, _ in differences) == 19
    assert sum(g < d for d, g in differences) == 19
    assert Counter((g > 0) - (g < 0) for _, g in differences) == {1: 9, 0: 1, -1: 11}
    assert sum(32 * len(set(r["masks"].values())) for r in runs) == 2496
    assert sum(r["search_steps"] + r["test_steps"] for r in runs) == 26_387_131
    assert not sum(r["search_truncations"] + r["test_truncations"] for r in runs)
