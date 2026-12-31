"""A decision trace must preserve the exact actions and returns of evaluation."""

from pathlib import Path

import pytest

pytest.importorskip("ale_py")
pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from options_lab import arcade as ale  # noqa: E402
from options_lab.sets import RestrictedActor, explain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("ids", [[5], [2, 5, 7], list(range(8))])
def test_tracing_a_later_episode_does_not_perturb_actions(ids):
    with ale.make_env("Breakout") as env:
        agent = ale.load_weights(
            ROOT / "assets/Breakout-oc-0.npz", int(env.action_space.n), 8
        )
        view = RestrictedActor(agent, ids)
        plain = ale.evaluate(env, view, 10_000, 3, cap=64)
        observed = ale.evaluate(env, view, 10_000, 3, cap=64, trace_episode=2)
        for invalid in [0, 4, True, 1.5]:
            with pytest.raises(ValueError, match="episode"):
                ale.evaluate(env, view, 10_000, 3, trace_episode=invalid)
    assert observed[0] == plain[0] and observed[2] == plain[2]
    sample = observed[1]
    events = sample["trace"]
    assert events[0]["stop_probability"] is events[0]["stop_draw"] is None
    for e in events[1:]:
        assert 0 <= e["stop_draw"] < e["stop_probability"] <= 1
    for event in events:
        assert event["moves"] >= 1
        assert ids[event["option"]] in ids
        assert event["explore"] or event["option"] == event["greedy"]
    assert len(events) == sample["launches"]
    assert sum(e["moves"] for e in events) == sample["steps"]
    assert sum(e["score"] for e in events) == sample["score"]
    assert (
        sum(a["option"] != b["option"] for a, b in zip(events, events[1:]))
        == sample["switches"]
    )
    assert [
        sum(e["moves"] for e in events if e["option"] == i) for i in range(len(ids))
    ] == sample["option_steps"]
    text = list(explain(sample, ids))
    assert len(text) == 3 + len(events)
    assert int(text[2].split()[2]) == ids[events[0]["option"]]
    assert {k: sample[k] for k in plain[1]} == plain[1]


def test_reselection_and_exploration_are_separate():
    # Force termination every move and have exploration select even the greedy ID.
    q = torch.zeros((1, 3))
    beta = torch.ones_like(q)
    rng = torch.Generator().manual_seed(47)
    previous = torch.tensor([-1])
    rows = []
    for _ in range(40):
        previous, launch = ale.select(q, beta, previous, 1, rng, trace=rows)
        assert launch.item()
    assert len(rows) == 40
    assert all(e["explore"] and e["greedy"] == 0 for e in rows)
    assert {e["option"] for e in rows} == {0, 1, 2}
    assert any(a["option"] == b["option"] for a, b in zip(rows, rows[1:]))
