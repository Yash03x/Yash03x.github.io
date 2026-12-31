"""Exact finite-horizon evaluation of frozen call-and-return policies."""

import numpy as np
from scipy.special import entr

from .rooms import N, STEP, slip_probs


def _distribution(table, name):
    totals = table.sum(axis=-1, keepdims=True)
    if np.any(table < 0) or not np.allclose(totals, 1, rtol=1e-6):
        raise ValueError(f"{name} must contain probability distributions")
    # Keep small rounding errors in float32 inputs from compounding over time.
    return table / totals


def _diversity(weights, policy):
    """Compute exp H(O) and H(A | S) - H(A | S, O) with natural logarithms."""
    effective = np.exp(entr(weights.sum(axis=0)).sum())
    # The pooled command distribution in a cell uses the options actually
    # active there. An option can enter a cell without being selected there.
    by_cell = weights.sum(axis=1, keepdims=True)
    pooled = np.einsum("so,soa->sa", weights, policy)
    np.divide(pooled, by_cell, out=pooled, where=by_cell > 0)
    mixed = (by_cell * entr(pooled)).sum()
    within = (weights * entr(policy).sum(axis=2)).sum()
    return float(effective), max(0.0, float(mixed - within))


def evaluate(
    selector, policy, beta, goal, *, slip=1 / 3, horizon=100
) -> dict[str, float]:
    """Start uniformly outside the goal and propagate mass for at most horizon moves.

    selector[s, o] chooses an option, policy[s, o, a] issues a command and
    beta[next_s, o] ends an option after moving. Calls include the first choice
    and any reselection before another move. Diversity pools the expected
    visits to (cell, option) across all primitive moves up to absorption or cap.
    """
    mu, pi, stop = (np.asarray(x, dtype=float) for x in (selector, policy, beta))
    if mu.ndim != 2 or mu.shape[0] != N or mu.shape[1] == 0:
        raise ValueError("selector must have shape (N, K) with K positive")
    if pi.shape != (*mu.shape, 4) or stop.shape != mu.shape:
        raise ValueError("policy and beta must have shapes (N, K, 4) and (N, K)")
    if not np.all((0 <= stop) & (stop <= 1)):
        raise ValueError("beta must contain probabilities")
    if (
        isinstance(goal, bool)
        or not isinstance(goal, (int, np.integer))
        or not 0 <= goal < N
    ):
        raise ValueError("goal must be a cell index")
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise ValueError("horizon must be a positive integer")
    mu = _distribution(mu, "selector")
    pi = _distribution(pi, "policy")

    # Each (cell, option) has four possible directions. Giving all arrivals
    # at the same pair one bin also handles multiple walls at a corner.
    k = mu.shape[1]
    bins = (STEP[:, None, :] * k + np.arange(k)[None, :, None]).ravel()
    movement = pi @ slip_probs(slip)
    active = mu / (N - 1)
    active[goal] = 0
    visits = np.zeros_like(active)
    keep = 1 - stop
    calls = 1.0
    success = 0.0
    for move in range(1, horizon + 1):
        visits += active
        flow = (active[:, :, None] * movement).ravel()
        arrived = np.bincount(bins, weights=flow, minlength=N * k).reshape(N, k)
        success += arrived[goal].sum()
        if move == horizon:
            break
        arrived[goal] = 0
        choosing = np.einsum("so,so->s", arrived, stop)
        calls += choosing.sum()
        active = arrived * keep + choosing[:, None] * mu

    total = visits.sum()
    effective, divergence = _diversity(visits / total, pi)
    # Bound round-off at the endpoints, such as a walk of 100 + 1e-13 moves.
    moves = min(float(horizon), max(1.0, float(total)))
    return {
        "success": min(1.0, float(success)),
        "moves": moves,
        "calls": min(moves, float(calls)),
        "effective_options": min(float(k), max(1.0, effective)),
        "action_divergence": min(float(np.log(min(4, k))), divergence),
    }
