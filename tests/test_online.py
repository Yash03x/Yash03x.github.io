"""Step-level invariants for model-free option learning."""

from pathlib import Path
import json
from math import exp
from random import Random

import numpy as np
import pytest

from options_lab.online import OptionCritic, PrimitiveQ, Rates, greedy, softmax
from options_lab.transfer import METHODS, SOURCE, make_actor, phase, summarize

ROOT = Path(__file__).parents[1]


def test_terminal_stops_credit_and_improves_issued_command():
    actor = OptionCritic(3, 4, 2, rates=Rates(critic=1, policy=2))
    actor.q[1] = [10, 20]
    actor.update(0, 0, 3, 1.0, 1, True)
    # No continuation or termination update at terminal. Starting pi was uniform.
    assert actor.qu[0] == [0, 0, 0, 1]
    np.testing.assert_allclose(actor.logits[0], [-0.375, -0.375, -0.375, 1.125])
    assert actor.q[0][0] == pytest.approx(actor.pi[0][3])
    assert actor.q[0][1] == 0
    assert actor.beta == [0.5] * 6


def test_nonterminal_uses_pre_update_critic_and_arrival_for_beta():
    rates = Rates(critic=1, policy=0, termination=2, gamma=0.9)
    a = OptionCritic(2, 2, 2, rates=rates)
    a.q[1] = [0.2, 0.8]
    a.update(0, 0, 1, 0, 1, False)
    assert a.qu[0][1] == pytest.approx(0.9 * (0.5 * 0.2 + 0.5 * 0.8))
    assert a.beta[2] == pytest.approx(1 / (1 + exp(-0.3)))
    assert [a.beta[i] for i in [0, 1, 3]] == [0.5] * 3
    # A wall collision leaves the state unchanged. The advantage is still
    # calculated from the policy that chose the action, before any writes.
    a = OptionCritic(1, 2, 2, rates=rates)
    a.q[0] = [0.2, 0.8]
    a.update(0, 0, 0, 0, 0, False)
    assert a.beta[0] == pytest.approx(1 / (1 + exp(-0.3)))


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_fixed_termination_control(beta):
    agent = OptionCritic(2, 2, 2, rates=Rates(gamma=0.5, critic=1), fixed_beta=beta)
    agent.q[1] = [0.0, 4.0]
    agent.update(0, 0, 0, 1, 1, False)
    assert agent.qu[0][0] == 1 + 2 * beta
    assert agent.beta == [beta] * 4
    if beta in (0, 1):
        assert agent.returns_control(1, 0, Random(1)) == bool(beta)


def test_one_step_q_and_numeric_stability():
    agent = PrimitiveQ(2, 2, rates=Rates(gamma=0.5, critic=1))
    agent.q[1] = [1.0, 2.0]
    agent.update(0, 0, 1, 1, 1, False)
    assert agent.q[0][1] == 2.0
    agent.update(0, 0, 1, 0, 1, True)
    assert agent.q[0][1] == 0.0
    np.testing.assert_allclose(greedy([[1.0, 1.0, 0.1]]), [[0.5, 0.5, 0.0]])
    np.testing.assert_allclose(softmax([1000, 1000, -1000]), [0.5, 0.5, 0])
    with pytest.raises(ValueError):
        OptionCritic(2, 4, 0)
    with pytest.raises(ValueError):
        Rates(epsilon=1.01)


@pytest.mark.parametrize("name", METHODS)
def test_no_peeking_at_frozen_evaluation(name):
    a, b = make_actor(name), make_actor(name)
    snapshots = phase(a, SOURCE, 70, (0, 300, 1000))
    counts = phase(b, SOURCE, 70, (1000,), track=False)
    final = snapshots[-1]
    assert {k: v for k, v in final.items() if k != "evaluation"} == counts[-1]
    for actual, expected in zip(a.frozen(), b.frozen(), strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert 0 <= final["evaluation"]["success"] <= 1
    assert 0 < final["calls"] <= 1000
    if isinstance(a, OptionCritic):
        _, pi, beta = a.frozen()
        qu = np.array(a.qu).reshape(pi.shape)
        np.testing.assert_allclose(np.sum(pi * qu, -1), a.q, atol=1e-13)
        assert np.all((beta >= 0) & (beta <= 1))


def test_reproduce_entire_transfer_summary():
    report = json.loads((ROOT / "results/transfer.json").read_text())
    records = [
        json.loads(line)
        for line in (ROOT / "results/transfer.jsonl").read_text().splitlines()
    ]
    assert len(records) == report["trials_per_condition"] * len(METHODS)
    assert len({(r["seed"], r["method"]) for r in records}) == len(records)
    recomputed = summarize(records)
    for key in ("means", "hits_at_10000"):
        assert recomputed[key] == report[key]
    with pytest.raises(ValueError, match="matched"):
        summarize(records[1:])
