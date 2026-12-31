"""Check bounded actor statistics by moving probability through the grid."""

import numpy as np

from options_lab.actors import SLIP, TARGETS, objective
from options_lab.rooms import N, STEP


def rollout_100(goal, selector, commands, stop):
    # Each of the other three commands can slip into the given direction.
    movement = (1 - SLIP) * commands + SLIP * (1 - commands) / 3
    choosing = np.full(N, 1 / (N - 1))
    choosing[goal] = 0
    active = np.zeros_like(selector)
    success = moves = decisions = 0.0
    for _ in range(100):
        # Count only decisions that precede a move inside the window.
        decisions += choosing.sum()
        active += choosing[:, None] * selector
        moves += active.sum()
        arrived = np.zeros_like(active)
        for direction in range(4):
            np.add.at(arrived, STEP[:, direction], active * movement[:, :, direction])
        success += arrived[goal].sum()
        arrived[goal] = 0
        choosing = (arrived * stop).sum(axis=1)
        active = arrived * (1 - stop)
    return success, moves, decisions


def test_actor_metrics_against_explicit_100_move_rollout():
    rng = np.random.default_rng(17)
    selectors = rng.dirichlet([1, 1], size=(len(TARGETS), N))
    commands = rng.dirichlet([1] * 4, size=(N, 2))
    stop = rng.uniform(0.01, 0.99, size=(N, 2))
    logits = [np.log(selectors), np.log(commands), np.log(stop / (1 - stop))]
    _, _, stats = objective(logits, cost=0.2, evaluate=True)
    for goal, selector, row in zip(TARGETS, selectors, stats, strict=True):
        expected = rollout_100(goal, selector, commands, stop)
        np.testing.assert_allclose(row[2:], expected, rtol=0, atol=1e-10)
