import json
from pathlib import Path

import numpy as np
import pytest

from options_lab.frozen import OptionSet
from options_lab.interventions import summarize
from options_lab.rooms import INDEX, N
from options_lab.transfer import make_actor

RESULTS = Path(__file__).parents[1] / "results"


def test_snapshot_does_not_change_during_further_training(tmp_path):
    a = make_actor("OC4")
    frozen = OptionSet.from_agent(a)
    a.update(0, 2, 1, 1.0, 1, True)
    assert a.q[0][2] > 0 and not frozen.values.any()
    np.testing.assert_equal(frozen.policy, np.full((N, 4, 4), 0.25))
    np.testing.assert_allclose(frozen.actor([1, 3]).selector[0], [0, 0.5, 0, 0.5])
    frozen.save(tmp_path / "model.npz")
    again = OptionSet.load(tmp_path / "model.npz")
    for field in ("values", "policy", "beta"):
        np.testing.assert_equal(getattr(again, field), getattr(frozen, field))
    with pytest.raises(ValueError):
        frozen.values[0, 0] = 1


def test_invalid_option_sets_and_stops():
    pool = OptionSet.from_agent(make_actor("OC4"))
    for keep in ([], [0, 0], [0, 9], [2, -1], [1.0], [True]):
        with pytest.raises(ValueError):
            pool.actor(keep)
    with pytest.raises(ValueError):
        pool.actor(stop="bad")


@pytest.mark.parametrize("size", [4, 8])
def test_individual_skill_deletions_and_control_calls(size):
    model = OptionSet.load(RESULTS / f"switch-{size}.npz")
    rows = json.loads((RESULTS / "interventions.json").read_text())["runs"]
    run = next(r for r in rows if r["method"] == f"OC{size}" and r["seed"] == 10000)
    goal = INDEX[tuple(run["target"])]
    for stop, metrics in run["scores"].items():
        a = model.actor(stop=stop)
        result = a.score(goal)
        assert result == pytest.approx(metrics, abs=1e-7)
        if stop == "each":
            assert result["moves"] == pytest.approx(result["calls"])
        if stop == "never":
            assert result["calls"] == pytest.approx(1)
    for i, p in enumerate(run["success_without"]):
        a = model.actor(set(range(size)) - {i})
        assert np.all(a.selector[:, i] == 0)
        assert a.score(goal)["success"] == pytest.approx(p, abs=1e-7)
        route = list(a.rollout(goal, start=0))
        assert all(step["skill"] != i for step in route)
        for prev, step in zip(route, route[1:]):
            assert prev["arrival"] == step["cell"]
            assert prev["ended"] == step["decision"]
            if not step["decision"]:
                assert step["skill"] == prev["skill"]


def test_intervention_summary_includes_all_fits():
    data = json.loads((RESULTS / "interventions.json").read_text())
    assert len(data["runs"]) == 200
    assert summarize(data["runs"]) == data["summary"]
    assert len({(r["method"], r["seed"]) for r in data["runs"]}) == 200
    assert all(len(r["success_without"]) == int(r["method"][-1]) for r in data["runs"])
