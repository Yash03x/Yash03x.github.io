"""Check frozen policies against simple paths and a dense reference chain."""

import numpy as np
import pytest

from options_lab.measure import evaluate
from options_lab.rooms import INDEX, N, STEP


@pytest.mark.parametrize("horizon", [1, 3, 4, 100])
@pytest.mark.parametrize("stop", [0.0, 0.25, 1.0])
def test_left_until_a_wall_or_the_goal(horizon, stop):
    # Only the four cells immediately to the right can reach the corner.
    # Each hit removes exactly the remaining moves from the budget.
    mu = np.ones((N, 1))
    pi = np.zeros((N, 1, 4))
    pi[:, :, 3] = 1
    beta = np.full_like(mu, stop)
    result = evaluate(mu, pi, beta, INDEX[0, 0], slip=0, horizon=horizon)
    hits = min(4, horizon)
    moves = horizon - sum(horizon - d for d in range(1, hits + 1)) / (N - 1)
    assert result == pytest.approx(
        {
            "success": hits / (N - 1),
            "moves": moves,
            "calls": 1 + stop * (moves - 1),
            "effective_options": 1,
            "action_divergence": 0,
        }
    )


def test_slips_can_hit_the_goal_on_the_only_move():
    mu = np.ones((N, 1))
    pi = np.zeros((N, 1, 4))
    pi[:, :, 1] = 1
    # Command right. The two neighboring starts can slip left or up.
    result = evaluate(mu, pi, mu, INDEX[0, 0], horizon=1)
    assert result["success"] == pytest.approx(2 / (9 * (N - 1)))
    assert result["moves"] == pytest.approx(1)
    assert result["calls"] == 1


def test_distinct_commands_even_when_the_motor_ignores_them():
    # With slip 3/4, each direction has probability 1/4 under either option.
    # The option mix stays constant in every occupied cell throughout the run.
    mu = np.tile([0.25, 0.75], (N, 1))
    pi = np.tile(np.eye(4)[:2], (N, 1, 1))
    result = evaluate(mu, pi, np.zeros_like(mu), 0, slip=0.75)
    entropy = -0.25 * np.log(0.25) - 0.75 * np.log(0.75)
    assert result["effective_options"] == pytest.approx(np.exp(entropy))
    assert result["action_divergence"] == pytest.approx(entropy)
    assert result["calls"] == 1


def test_different_options_in_different_cells_convey_no_extra_information():
    mu = np.eye(2)[np.arange(N) % 2]
    pi = np.tile(np.eye(4)[:2], (N, 1, 1))
    result = evaluate(mu, pi, np.ones_like(mu), 0)
    assert result["effective_options"] > 1
    assert result["action_divergence"] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_identical_options_can_all_be_busy_without_distinct_behavior(k):
    # Each skill moves up until it hits a wall, never reaching the lower right.
    mu = np.full((N, k), 1 / k)
    pi = np.zeros((N, k, 4))
    pi[:, :, 0] = 1
    result = evaluate(mu, pi, np.ones_like(mu), INDEX[10, 10], slip=0)
    assert result["success"] == 0
    assert 1 <= result["calls"] <= result["moves"] <= 100
    assert result["calls"] == pytest.approx(100)
    assert result["effective_options"] == pytest.approx(k)
    assert result["action_divergence"] == 0


def test_stochastic_termination_against_dense_chain():
    # Build the full transition from (cell, option) to (cell, next option).
    # Compare the entropy calculation with the conditional KL definition.
    rng = np.random.default_rng(513)
    k, goal, horizon = 3, INDEX[8, 5], 17
    mu = rng.dirichlet(np.ones(k), size=N)
    pi = rng.dirichlet(np.ones(4), size=(N, k))
    beta = rng.random((N, k))
    transition = np.zeros((N, k, N, k))
    call_probability = np.zeros((N, k))
    for s, o, direction in np.ndindex(N, k, 4):
        t = STEP[s, direction]
        if t == goal:
            continue
        p = pi[s, o, direction]
        prob = p * 2 / 3 + (1 - p) / 9
        transition[s, o, t, o] += prob * (1 - beta[t, o])
        transition[s, o, t] += prob * beta[t, o] * mu[t]
        call_probability[s, o] += prob * beta[t, o]

    active = mu / (N - 1)
    active[goal] = 0
    visits = np.zeros_like(active)
    calls = 1.0
    for i in range(horizon):
        visits += active
        if i + 1 < horizon:
            calls += (active * call_probability).sum()
        active = np.einsum("so,sotj->tj", active, transition)

    weights = visits / visits.sum()
    marginal = weights.sum(axis=0)
    divergence = 0.0
    for weight, commands in zip(weights, pi, strict=True):
        if weight.sum() > 0:
            mix = np.average(commands, weights=weight, axis=0)
            divergence += weight @ (commands * np.log(commands / mix)).sum(axis=1)
    assert evaluate(mu, pi, beta, goal, horizon=horizon) == pytest.approx(
        {
            "success": 1 - active.sum(),
            "moves": visits.sum(),
            "calls": calls,
            "effective_options": np.exp(-marginal @ np.log(marginal)),
            "action_divergence": divergence,
        },
        rel=1e-11,
        abs=1e-12,
    )


def test_malformed_probabilities_and_invalid_horizon():
    mu = np.ones((N, 1))
    pi = np.full((N, 1, 4), 0.25)
    with pytest.raises(ValueError, match="selector"):
        evaluate(mu * 2, pi, mu, 0)
    with pytest.raises(ValueError, match="policy"):
        evaluate(mu, pi * 0.5, mu, 0)
    with pytest.raises(ValueError, match="beta"):
        evaluate(mu, pi, -mu, 0)
    with pytest.raises(ValueError, match="horizon"):
        evaluate(mu, pi, mu, 0, horizon=0)
