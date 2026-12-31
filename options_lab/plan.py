"""An exact-model planning experiment, separate from the learned agents."""

from dataclasses import dataclass

import numpy as np

from .rooms import ACTION, CHOICES, N, STEP, STOP, slip_probs, near_goal

GAMMA = 0.95
COSTS = (0.0, 2.0)
SLIPS = (0.0, 1 / 3)


@dataclass
class Plan:
    value: np.ndarray
    policy: np.ndarray
    iterations: int
    residual: float


def solve(menu, slip, cost, targets=None, discount=GAMMA, tol=1e-10, *, mask=None):
    """Minimize discounted moves plus a charge each time the selector runs.

    Rows = targets. Columns = current states. A continuation never pays a
    second selection charge. Every wall hit consumes one unit of physical time.
    """
    if not (0 <= discount < 1 and cost >= 0 and tol > 0):
        raise ValueError("invalid planning parameters")
    goals = np.arange(N) if targets is None else np.asarray(targets, dtype=int)
    terminal = goals[:, None] == np.arange(N)
    choices = CHOICES[min(menu, 2)]
    disabled = None
    if mask is not None:
        if menu != 2 or not 0 <= mask <= 255:
            raise ValueError("a custom mask requires the hybrid menu and 8 bits")
        enabled = np.array([True] * 4 + [bool(mask & (1 << i)) for i in range(8)])
        disabled = ~enabled[choices][None, :, :]
    if menu == 3:
        disabled = np.array([near_goal(g) for g in goals])[:, :, None] & (
            choices[None, :, :] >= 4
        )
    n_choices = choices.shape[1]
    # Local column indices can differ between states. Map continuations by
    # global option identity, never by the position of a button in the menu.
    states = np.arange(N)[:, None]
    intended = ACTION[states, choices]
    next_states = STEP[:, None, :]
    weights = slip_probs(slip)[intended]
    continuing = ~STOP[next_states, choices[:, :, None]]
    same = choices[next_states] == choices[:, :, None, None]
    assert np.all(same.any(-1) | ~continuing | (weights == 0))
    cont_index = (next_states * n_choices + same.argmax(-1)).reshape(-1)
    # Only gather transitions that can actually occur.
    edges = weights > 0
    destinations = np.broadcast_to(next_states, weights.shape)[edges]
    cont_index = cont_index[edges.ravel()]
    continuing = continuing[edges]
    probs = weights[edges].reshape(N, n_choices, -1)
    v = np.zeros(terminal.shape)
    q = np.zeros((*v.shape, n_choices))
    for i in range(1, 5000):
        active = q.reshape(len(goals), -1)[:, cont_index]
        next_cost = np.where(continuing, active, v[:, destinations])
        expected = (next_cost.reshape(len(goals), N, n_choices, -1) * probs).sum(-1)
        updated = np.where(terminal[:, :, None], 0.0, 1.0 + discount * expected)
        residual = float(np.max(np.abs(updated - q)))
        q = updated
        selectable = q if disabled is None else np.where(disabled, np.inf, q)
        v = np.where(terminal, 0.0, cost + selectable.min(-1))
        if residual < tol:
            break
    else:
        raise RuntimeError("Bellman iteration did not converge")
    # Keep the tie rule explicit. Rounding is only used to choose a policy.
    local = selectable.round(8).argmin(-1)
    policy = choices[np.arange(N)[None, :], local]
    return Plan(v, policy, i, residual)
