"""Check dynamics and independent consequences, not just expected experiment scores."""

import json
from pathlib import Path

import numpy as np
import pytest

from options_lab.actors import check_gradient, initial, objective, TARGETS
from options_lab.learn import MENUS, train, target, update_intra
from options_lab.plan import GAMMA, solve
from options_lab.rooms import (
    ACTION,
    GATES,
    GOALS,
    INDEX,
    INIT,
    K,
    N,
    OPTIONS,
    ROOM,
    STEP,
    STOP,
    motor,
    move,
    near_goal,
    slip_probs,
)

ROOT = Path(__file__).resolve().parents[1]


def test_world():
    assert N == 104 and K == 12
    assert np.all(INIT.sum(1) == 6)
    assert np.all(STOP[:, :4])
    assert STEP[0, 0] == STEP[0, 3] == 0
    assert [motor(1, r, 1 / 3) for r in (0.01, 0.14, 0.26, 0.6)] == [2, 3, 0, 1]
    assert np.allclose(slip_probs(1 / 3).sum(1), 1)


def test_gate_policies_finish_without_noise():
    for o, (room, gate) in enumerate(OPTIONS, 4):
        destination = INDEX[GATES[gate]]
        assert not INIT[destination, o]
        for start in np.flatnonzero(INIT[:, o]):
            s = start
            for _ in range(12):
                s = STEP[s, ACTION[s, o]]
                if STOP[s, o]:
                    break
            assert s == destination


def test_hall_start_executes_before_beta_and_goal_stops_mid_skill():
    hall = INDEX[GATES[1]]
    assert INIT[hall, 4] and STOP[hall, 4]
    first = move(hall, 4, GOALS["Corner"], 0.9, 0.0)
    assert ROOM[first.state] == 0 and not first.ended
    reached = move(hall, 4, first.state, 0.9, 0.0)
    assert reached.goal and reached.ended
    with pytest.raises(ValueError):
        move(hall, 5, GOALS["Corner"], 0.9, 0.0)


def test_gated_preserves_all_four_steps():
    cut = near_goal(GOALS["Corner"])
    assert cut.sum() == 27
    assert not near_goal(GOALS["Doorway"]).any()
    assert set(np.flatnonzero(cut & (ROOM < 0))) == {INDEX[GATES[2]], INDEX[GATES[3]]}
    for s in np.flatnonzero(cut):
        assert set(MENUS[0][s]) == {0, 1, 2, 3}


def test_intra_assignment_matches_intended_action():
    s = 0
    intended = ACTION[s, 4]
    # A slip can hit the wall. Credit still follows the command, not the result.
    q = [[0.0] * K for _ in range(N)]
    q[s][intended] = 0.5
    q[s][4] = 0.2
    update_intra(q, s, intended, s, False, alpha=1)
    assert q[s][intended] == pytest.approx(0.99 * 0.5)
    assert q[s][4] == pytest.approx(0.99 * 0.2)
    assert q[s][0] == 0.0
    update_intra(q, s, intended, 1, True, alpha=1)
    assert q[s][4] == 1.0 and q[s][intended] == 1.0
    assert target(2.0, 3, 8.0, 0.5) == 3.0


def test_planning_matches_shortest_paths_and_fewer_choices():
    g = GOALS["Doorway"]
    primitive = solve(0, 0, 0, [g])
    express = solve(1, 0, 2, [g])
    path = sum(GAMMA**k for k in range(13))
    assert primitive.value[0, 0] == pytest.approx(path)
    # Charge for the first choice at move 0 and the second at move 6.
    assert express.value[0, 0] == pytest.approx(path + 2 + 2 * GAMMA**6)
    assert solve(1, 0, 0, [GOALS["Corner"]]).value[0, 0] == pytest.approx(
        1 / (1 - GAMMA)
    )


def test_no_charge_hybrid_cannot_beat_an_optimal_primitive_policy():
    goals = list(GOALS.values())
    for slip in [0.0, 1 / 3]:
        baseline = solve(0, slip, 0, goals)
        for menu in [2, 3]:
            p = solve(menu, slip, 0, goals)
            np.testing.assert_allclose(p.value, baseline.value, atol=1e-7)
            for g, row in zip(goals, p.policy):
                if menu == 3:
                    assert np.all(row[near_goal(g)] < 4)


def test_selection_and_termination_gradient_and_return():
    errors = check_gradient()
    assert max(errors) < 1e-6
    params = initial(seed=42)
    score, grads, results = objective(params, 0.1, True)
    assert len(results) == len(TARGETS)
    assert np.isfinite(score)
    for moves, choices, prob, finite_moves, finite_choices in results:
        assert 0 <= prob <= 1 and 1 <= finite_choices <= finite_moves <= 100
        assert moves >= finite_moves and choices >= finite_choices
    assert np.allclose(grads[0].sum(-1), 0)
    assert np.allclose(grads[1].sum(-1), 0)


def test_snapshot_uses_its_own_random_stream():
    a = train(1, GOALS["Corner"], 4, budgets=(100, 500, 1000))
    b = train(1, GOALS["Corner"], 4, budgets=(1000,))
    assert a["snapshots"][-1] == b["snapshots"][-1]


def test_recompute_saved_policy_snapshots_and_sweep_statistics():
    data = json.loads((ROOT / "results/learning.json").read_text())
    shape = [
        len(data["goals"]),
        len(data["methods"]),
        data["seeds"],
        len(data["budgets"]),
        N,
    ]
    policies = np.fromfile(ROOT / "results/learned.bin", dtype=np.uint8).reshape(shape)
    for j, g in enumerate(data["goals"]):
        for m, name in enumerate(data["methods"]):
            seed = 2 * j + m
            run = train(seed, g, m)
            record = data["results"][str(g)][name]["runs"][seed]
            for i, snap in enumerate(run["snapshots"]):
                np.testing.assert_equal(policies[j, m, seed, i], snap.pop("policy"))
            assert record["snapshots"] == run["snapshots"]
            assert record["first"] == run["first"]
    sweep = json.loads((ROOT / "results/sweep.json").read_text())
    wins = 0
    for row in sweep["cells"]:
        for name, scores in row["hits"].items():
            assert np.median(scores, 0).tolist() == row["medians"][name]
        wins += row["medians"]["Gated"][-1] > row["medians"]["Both"][-1]
    assert wins == sweep["summary"]["higher_median_than_both"][-1] == 24


def test_custom_menu_extremes_and_mask():
    goals = [GOALS["Doorway"], GOALS["Corner"]]
    for mask, menu in [(0, 0), (255, 2)]:
        custom = solve(2, 1 / 3, 2, goals, mask=mask)
        preset = solve(menu, 1 / 3, 2, goals)
        np.testing.assert_allclose(custom.value, preset.value, atol=1e-8)
        np.testing.assert_array_equal(custom.policy, preset.policy)
    partial = solve(2, 0, 2, goals, mask=9)
    assert set(np.unique(partial.policy)) <= set(range(4)) | {4, 7}
    with pytest.raises(ValueError):
        solve(1, 0, 2, goals, mask=1)


def test_control_summaries_from_seed_pairs():
    sweep = json.loads((ROOT / "results/sweep.json").read_text())
    report = json.loads((ROOT / "results/controls.json").read_text())
    assert report["seeds"] == sweep["seeds"] and report["moves"] == sweep["moves"]
    for room, summary in report["summary"].items():
        gaps = []
        for cell, r in zip(sweep["cells"], report["cells"], strict=True):
            assert cell["xy"] == r["xy"]
            target = np.array(cell["hits"]["Gated"])
            comparison = r["controls"][room]
            other = np.array(comparison["hits"])
            assert (
                np.median(target - other, 0).tolist()
                == comparison["paired_median_delta"]
            )
            assert (target > other).sum(0).tolist() == comparison["goal_gate_higher"]
            gaps.append(np.median(target, 0) - np.median(other, 0))
        assert (np.array(gaps) > 0).sum(0).tolist() == summary[
            "cells_higher_for_goal_gate"
        ]
        assert np.median(gaps, 0).tolist() == summary["median_difference_across_cells"]


def test_wrong_room_slip_ends_hallway_skill():
    # At the west door, try to enter the top-left room. A 180-degree
    # slip crosses into the bottom-left room and triggers termination.
    t = move(INDEX[(1, 5)], 4, GOALS["Corner"], 0.15, 1 / 3)
    assert t.state == INDEX[(1, 6)] and t.ended and not t.goal
