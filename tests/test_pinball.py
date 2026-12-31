"""Physical invariants and sampled option-critic updates."""

import json
from math import hypot, sqrt
from pathlib import Path

import numpy as np
import pytest

from options_lab import pinball as env
from options_lab import pinball_study as oc


def test_thrust_coast_speed_and_drag():
    assert env.step(env.START, 4) == (env.START, -1, False)
    for action, (dx, dy) in enumerate(env.DIRECTIONS[:4]):
        state, reward, hit = env.step(env.START, action)
        assert not hit and reward == -5
        vx, vy = env.IMPULSE * dx, env.IMPULSE * dy
        expected = (
            0.10 + vx * env.DT,
            0.10 + vy * env.DT,
            vx * env.DRAG,
            vy * env.DRAG,
        )
        assert state == pytest.approx(expected)
    arrival, reward, hit = env.step((0.1, 0.1, 0.8, 0.6), 0)
    assert hypot(*arrival[2:]) == pytest.approx(env.DRAG)
    assert arrival[3] / arrival[2] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        env.step(env.START, -1)


def test_overshoot_reflects_at_wall_and_polygon():
    # Hit the top of the first polygon after .020 time, then travel another .015.
    state, _, _ = env.step((0.36, 0.05, 0, 1), 4)
    assert state == pytest.approx((0.36, 0.055, 0, -env.DRAG))
    # Hit the two arena walls simultaneously.
    state, _, _ = env.step((0.02, 0.02, -0.5, -0.5), 4)
    assert state == pytest.approx((0.0275, 0.0275, env.DRAG / 2, env.DRAG / 2))


def test_sloped_face_conserves_tangent_and_reverses_normal():
    a, b = np.array(env.OBSTACLES[0][-1]), np.array(env.OBSTACLES[0][0])
    tangent = (b - a) / np.linalg.norm(b - a)
    normal = np.array([tangent[1], -tangent[0]])
    start = (a + b) / 2 + (env.RADIUS + 0.008) * normal
    speed = -0.8 * normal + 0.3 * tangent
    state, _, _ = env.step((*start, *speed), 4)
    reflected = 0.8 * normal + 0.3 * tangent
    assert state[:2] == pytest.approx(
        start + 0.01 * speed + (env.DT - 0.01) * reflected
    )
    assert state[2:] == pytest.approx(env.DRAG * reflected)


def test_round_corner_and_goal_crossing_between_endpoints():
    # A direct hit on a vertex reverses the whole velocity.
    v = 1 / sqrt(2)
    x, y = env.OBSTACLES[0][0]
    state, _, _ = env.step((x - 0.025 * v, y - 0.025 * v, v, v), 4)
    assert state[2:] == pytest.approx((-v * env.DRAG, -v * env.DRAG))

    gx, gy = env.GOAL
    start = (gx - 0.015, gy + env.GOAL_RADIUS - 1e-5, 1, 0)
    state, reward, hit = env.step(start, 4)
    assert hit and reward == 10_000 and start[0] < state[0] < gx
    assert hypot(state[0] - gx, state[1] - gy) == pytest.approx(env.GOAL_RADIUS)
    assert env.step((gx - env.GOAL_RADIUS - 0.001, gy, 0, 0), 0)[1:] == (10_000, True)


def test_random_path_never_penetrates_solids():
    state = env.START
    for action in np.random.default_rng(81).integers(5, size=3000).tolist():
        state, _, hit = env.step(state, action)
        x, y, vx, vy = state
        assert min(x, y, 1 - x, 1 - y) >= env.RADIUS - 1e-10
        assert hypot(vx, vy) <= 1 + 1e-10
        for poly in env.OBSTACLES:
            outside = False
            for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
                dx, dy = bx - ax, by - ay
                outside |= dx * (y - ay) < dy * (x - ax)
                f = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
                t = min(1, max(0, f))
                assert hypot(x - ax - t * dx, y - ay - t * dy) >= env.RADIUS - 1e-10
            assert outside
        if hit:
            state = env.START


def test_basis_and_weighted_values():
    phi = oc.features((0.5, 0.5, 0, 0))
    assert phi.shape == (256,)
    np.testing.assert_allclose(
        phi, np.cos(oc.FREQUENCIES.sum(1) * np.pi / 2), atol=1e-13
    )
    agent = oc.Agent(2)
    agent.policy[1, 2, 0] = np.log(4)
    agent.critic[1, 2, 0] = 8
    # One action carries half the probability mass.
    np.testing.assert_allclose(agent.values(phi), [0, 4])


def test_bootstrap_policy_and_termination_at_distinct_states():
    # Choose features with unit gain. At arrival, Q = [0, 4], beta = .5.
    phi, arrival = np.eye(256)[:2]
    agent = oc.Agent(2)
    agent.critic[0, :, 0] = 2
    agent.critic[1, :, 1] = 4
    pi = np.full(5, 0.2)
    agent.update(phi, 0, 3, pi, -5, arrival)
    change = 0.01 * (-0.05 + 0.99 * 2 - 2)
    assert agent.critic[0, 3, 0] == pytest.approx(2 + change)
    assert agent.policy[0, 3, 0] == pytest.approx(0.001 * change * 0.8)
    assert agent.policy[0, 0, 0] == pytest.approx(-0.001 * change * 0.2)
    assert agent.stop[0, 1] == pytest.approx(0.001 * 0.25 * 4)
    assert agent.stop[0, 0] == oc.STOP_BIAS
    assert not agent.policy[1].any() and not agent.policy[:, :, 1:].any()
    before = agent.stop.copy()
    agent.update(phi, 1, 0, pi, 10_000, None)
    assert agent.critic[1, 0, 0] == pytest.approx(1)
    np.testing.assert_array_equal(agent.stop, before)


def test_timeout_accounting_and_evaluation_does_not_change_training(monkeypatch):
    monkeypatch.setattr(env, "TIMEOUT", 5)
    report, trace, arrays = oc.train(2, 0, (8, 17), 2)
    other, _, second = oc.train(2, 0, (17,), 3)
    assert report["training"] == other["training"]
    assert report["training"]["hits"] == [False] * 3
    assert [s["partial_steps"] for s in report["snapshots"]] == [3, 2]
    assert trace["steps"] == 5 and not trace["hit"]
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], second[key])


def test_saved_policies_replay_the_first_recorded_evaluation():
    folder = Path(__file__).resolve().parents[1] / "results"
    saved = json.loads((folder / "pinball-replay.json").read_text())
    assert [r["count"] for r in saved["runs"]] == list(oc.COUNTS)
    for record in saved["runs"]:
        agent = oc.Agent.load(folder / "pinball.npz", record["count"])
        summary, trace = oc.rollout(agent, seed=0, episode=1, record=True)
        for key in (*summary, "actions", "options", "starts"):
            assert record[key] == (summary | trace)[key]
        np.testing.assert_allclose(record["states"], trace["states"], atol=1e-9)


def test_stopping_probes_preserve_primitive_random_draws(monkeypatch):
    monkeypatch.setattr(env, "TIMEOUT", 12)
    # All three untrained options have identical policies.
    trials = [
        oc.rollout(oc.Agent(3), 1, 1, record=True, termination=mode)
        for mode in ("never", "learned", "always")
    ]
    assert trials[0][0]["calls"] == 1
    assert trials[2][0]["calls"] == 12
    for _, trace in trials[1:]:
        assert trace["actions"] == trials[0][1]["actions"]


def test_saved_budgets_and_outcomes_include_timeouts():
    from options_lab.pinball_report import summary

    folder = Path(__file__).resolve().parents[1] / "results"
    result = json.loads((folder / "pinball.json").read_text())
    assert len(result["runs"]) == len(result["seeds"]) * len(oc.COUNTS)
    main, probes = summary(result)
    assert len(main) == len(oc.COUNTS) and len(probes) == len(oc.COUNTS) - 1
    for row in result["runs"]:
        training = row["training"]
        assert (
            len(training["steps"]) == len(training["returns"]) == len(training["hits"])
        )
        for budget, saved in zip(result["budgets"], row["snapshots"], strict=True):
            used = sum(training["steps"][: saved["completed"]]) + saved["partial_steps"]
            assert budget == used == saved["moves"]
            np.testing.assert_allclose(np.sum(saved["initial_policies"], axis=1), 1)
        checks = [s["evaluation"] for s in row["snapshots"]]
        if row["count"] > 1:
            checks.extend((row["committed"], row["every_step"]))
            assert row["every_step"]["calls"] == row["every_step"]["steps"]
            assert max(row["committed"]["calls"]) == 1
        else:
            checks.append(row["untrained"])
        for sample in checks:
            steps = np.array(sample["steps"])
            hit = np.array(sample["hit"])
            assert len(steps) == result["eval_episodes"]
            assert (steps[~hit] == env.TIMEOUT).all()
            np.testing.assert_array_equal(np.sum(sample["usage"], axis=1), steps)
            moves_with_cost = steps - hit
            extra = 10_000 * hit - sample["return"] - moves_with_cost
            assert np.all(
                (extra % 4 == 0) & (extra >= 0) & (extra <= 4 * moves_with_cost)
            )


def test_actor_directions_against_central_differences():
    """Hold the critic advantages fixed while perturbing the two actor heads."""
    rng = np.random.default_rng(80)
    agent = oc.Agent(2)
    agent.policy[:] = rng.normal(0, 0.02, agent.policy.shape)
    agent.critic[:] = rng.normal(0, 0.01, agent.critic.shape)
    agent.critic[1, :, 0] += 3
    phi, arrival = oc.features(env.START), oc.features((0.2, 0.3, 0.1, -0.4))
    action, pi = agent.act(phi, 0, rng)
    theta, eta = agent.policy[0].copy(), agent.stop[0].copy()
    q, best = agent.values(arrival)
    assert best > q
    baseline = agent.values(phi)[0]
    agent.update(phi, 0, action, pi, -5, arrival)
    weight = agent.critic[0, action] @ phi - baseline

    def surrogate(t, e):
        logits = np.einsum("ai,i->a", t, phi)
        log_p = logits[action] - np.logaddexp.reduce(logits)
        return weight * log_p - (q - best) / (1 + np.exp(-(e @ arrival)))

    dtheta, deta = rng.normal(size=theta.shape), rng.normal(size=eta.shape)
    for dt, de in [(dtheta, 0), (0, deta)]:
        h = 1e-6
        high = surrogate(theta + h * dt, eta + h * de)
        low = surrogate(theta - h * dt, eta - h * de)
        change = np.sum((agent.policy[0] - theta) * dt / oc.GAIN) + np.sum(
            (agent.stop[0] - eta) * de / oc.GAIN
        )
        assert change / oc.ACTOR_RATE == pytest.approx((high - low) / (2 * h), abs=1e-8)
