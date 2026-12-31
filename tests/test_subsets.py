"""Verify the backward experiment against the independent forward evaluator."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from options_lab.frozen import OptionSet
from options_lab.rooms import INDEX, N, ROOM, STEP
from options_lab.subsets import compare, masks_for, success_by_start, summarize

RESULTS = Path(__file__).parents[1] / "results"
GOAL = INDEX[(6, 6)]


def test_bit_order_and_union():
    m = masks_for(8)
    assert m.shape == (8, 255)
    assert np.flatnonzero(m[:, 4]).tolist() == [0, 2]
    for k in range(1, 9):
        assert (m.sum(0) == k).sum() == math.comb(8, k)
    for bad in (0, 9):
        with pytest.raises(ValueError):
            masks_for(bad)


@pytest.mark.parametrize("horizon,slip", [(1, 0), (11, 0.75), (100, 1 / 3)])
def test_exact_recurrences_match_for_every_four_skill_subset(horizon, slip):
    pool = OptionSet.load(RESULTS / "switch-4.npz")
    table = success_by_start(pool, GOAL, horizon=horizon, slip=slip)
    assert np.all(table[GOAL] == 1)
    for i, keep in enumerate(masks_for(4).T):
        actor = pool.actor(np.flatnonzero(keep))
        forward = actor.score(GOAL, horizon=horizon, slip=slip)
        assert table[np.arange(N) != GOAL, i].mean() == pytest.approx(
            forward["success"], abs=2e-12
        )
        if horizon == 1:
            pi = np.einsum("so,soa->sa", actor.selector, actor.policy)
            one = (pi * (STEP == GOAL)).sum(1)
            one[GOAL] = 1.0
            np.testing.assert_allclose(one, table[:, i], atol=1e-15)


def test_choice_is_blind_to_scores_in_excluded_room():
    matrix = np.zeros((N, 3))
    matrix[:, 0] = 0.2
    matrix[:, 1] = 0.1
    matrix[:, 2] = 0.15
    matrix[ROOM == 0, 0] = 0
    matrix[ROOM == 0, 1] = 1
    results = compare(matrix, GOAL, 2)
    # Favor skill 1 on its home turf. Elsewhere skill 0 always does better.
    # When the top left is held out, skill 0 must still be selected.
    assert results[-1]["chosen_masks"] == [2, 1, 2, 2, 2]
    assert results[-1]["selected"] == pytest.approx(0.1 * (N - 26) / (N - 1))
    assert results[-1]["mean_size"] == 1
    assert results[1]["selected"] == pytest.approx(0.15)
    assert compare(np.zeros_like(matrix), GOAL, 2)[-1]["chosen_masks"] == [1] * 5


def test_all_255_masks_round_trip_from_saved_actor():
    raw = json.loads((RESULTS / "subsets.json").read_text())
    pool = OptionSet.load(RESULTS / "switch-8.npz")
    matrix = success_by_start(pool, GOAL)
    run = next(row for row in raw["runs"] if row["seed"] == 10000)
    assert run["table"] == compare(matrix, GOAL, 8)
    np.testing.assert_allclose(
        matrix[np.arange(N) != GOAL].mean(0),
        run["success_by_mask"],
        atol=5.1e-9,
        rtol=0,
    )


def test_all_100_fits_match_prior_experiment():
    raw = json.loads((RESULTS / "subsets.json").read_text())
    previous = json.loads((RESULTS / "interventions.json").read_text())
    baseline = {row["seed"]: row for row in previous["runs"] if row["method"] == "OC8"}
    assert len(raw["runs"]) == len(baseline) == 100
    assert raw["summary"] == summarize(raw["runs"])
    assert set(baseline) == {r["seed"] for r in raw["runs"]}
    for row in raw["runs"]:
        b = baseline[row["seed"]]
        assert b["target"] == row["target"]
        p = row["success_by_mask"]
        assert len(p) == 255 and min(p) >= 0 and max(p) <= 1
        assert p[-1] == pytest.approx(b["scores"]["learned"]["success"], abs=1e-7)
        for i, without in enumerate(b["success_without"]):
            assert p[254 - (1 << i)] == pytest.approx(without, abs=1e-7)
        for item in row["table"]:
            masks = item["chosen_masks"]
            assert len(masks) == 5
            assert all(1 <= x <= 255 for x in masks)
            if item["size"] != "any":
                assert all(x.bit_count() == item["size"] for x in masks)
            assert p[item["best_mask"] - 1] == pytest.approx(
                item["best_in_sample"], abs=1e-7
            )


def test_browser_matches_backwards_for_all_masks_and_stopping_rules():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("JavaScript comparison requires Node 18+")
    if (
        int(
            subprocess.check_output([node, "--version"], text=True)
            .lstrip("v")
            .split(".")[0]
        )
        < 18
    ):
        pytest.skip("JavaScript comparison requires Node 18+")
    helper = Path(__file__).with_name("frozen-actors.cjs")
    js = json.loads(subprocess.check_output([node, str(helper)], text=True, timeout=90))
    pool = OptionSet.load(RESULTS / "switch-8.npz")
    for mode in ("learned", "each", "never"):
        stops = pool.actor(stop=mode).beta
        matrix = success_by_start(OptionSet(pool.values, pool.policy, stops), GOAL)
        actual = [row["success"] for row in js[mode]]
        expected = matrix[np.arange(N) != GOAL].mean(0)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
        for mask in (1, 3, 11, 32, 69, 108, 254, 255):
            actor = pool.actor(np.flatnonzero(masks_for(8)[:, mask - 1]), stop=mode)
            reference = actor.score(GOAL)
            for metric in ("success", "moves", "calls"):
                assert js[mode][mask - 1][metric] == pytest.approx(
                    reference[metric], abs=2e-9
                )
