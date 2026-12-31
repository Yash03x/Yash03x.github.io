"""Four rooms. Coordinates are (column, row), starting at the top left."""

from collections import deque
from dataclasses import dataclass

import numpy as np

SIZE = 11
DELTAS = [(0, -1), (1, 0), (0, 1), (-1, 0)]
ACTIONS = ("Up", "Right", "Down", "Left")
GATES = ((5, 1), (1, 5), (8, 5), (5, 8))
CELLS = [
    (x, y)
    for y in range(SIZE)
    for x in range(SIZE)
    if (x != 5 and y != 5) or (x, y) in GATES
]
INDEX = {pos: i for i, pos in enumerate(CELLS)}
N = len(CELLS)
START = INDEX[(0, 0)]
GOALS = {"Doorway": INDEX[(8, 5)], "Corner": INDEX[(10, 10)], "Inside": INDEX[(7, 7)]}
MENUS = ("Steps", "Doors", "Both", "Gated")
# Each pair is (room of initiation, destination gate). A door can be
# approached from two rooms. That gives it two distinct policies.
ROOM_GATES = ((0, 1), (0, 2), (1, 3), (2, 3))
OPTIONS = [(room, gate) for room, gates in enumerate(ROOM_GATES) for gate in gates]
K = 4 + len(OPTIONS)


def room_of(x, y):
    return -1 if (x, y) in GATES else int(x > 5) + 2 * int(y > 5)


ROOM = np.array([room_of(*c) for c in CELLS])
STEP = np.array(
    [
        [INDEX.get((x + dx, y + dy), i) for dx, dy in DELTAS]
        for i, (x, y) in enumerate(CELLS)
    ],
    dtype=np.int32,
)


def gate_policy(room, gate):
    """Run BFS once within a room. The target is a hall, never the task goal."""
    target = INDEX[GATES[gate]]
    other_gate = next(g for g in ROOM_GATES[room] if g != gate)
    other = INDEX[GATES[other_gate]]
    allowed = ROOM == room
    allowed[other] = True
    distance = np.full(N, N + 1, dtype=int)
    distance[target] = 0
    queue = deque([target])
    while queue:
        s = queue.popleft()
        for t in STEP[s]:
            if allowed[t] and distance[t] > distance[s] + 1:
                distance[t] = distance[s] + 1
                queue.append(t)
    # Break shortest-path ties by direction, independent of the task goal.
    policy = distance[STEP].argmin(axis=1)
    assert np.all(
        distance[STEP[np.arange(N), policy]][allowed] == distance[allowed] - 1
    )
    return allowed, policy, ROOM != room


def tables():
    initiate = np.ones((N, K), dtype=bool)
    action = np.tile(np.arange(K, dtype=np.int32), (N, 1))
    stop = np.ones_like(initiate)
    for o, (room, gate) in enumerate(OPTIONS, 4):
        initiate[:, o], action[:, o], stop[:, o] = gate_policy(room, gate)
    # Even the non-target hall is a valid initiation. Beta is checked only
    # *after* a primitive move, including a wall collision in a hallway.
    assert np.all(initiate.sum(1) == 6)
    return initiate, action, stop


INIT, ACTION, STOP = tables()
ORDERS = [np.arange(4), np.arange(4, K), np.r_[4:K, 0:4]]  # prefer skills on ties
CHOICES = [np.array([order[INIT[s, order]] for s in range(N)]) for order in ORDERS]


def near_goal(target):
    """A hard initiation rule. Keep the full menu for a hallway goal."""
    room = ROOM[target]
    if room < 0:
        return np.zeros(N, dtype=bool)
    local = ROOM == room
    for gate in ROOM_GATES[room]:
        local[INDEX[GATES[gate]]] = True
    return local


def slip_probs(slip):
    if not 0 <= slip <= 1:
        raise ValueError("slip must be in [0,1]")
    probs = np.full((4, 4), slip / 3)
    np.fill_diagonal(probs, 1 - slip)
    return probs


def motor(action, u, slip):
    """A slip rotates the intended step by +1, +2 or +3 quarter-turns."""
    return action if u >= slip or not slip else (action + 1 + int(3 * u / slip)) % 4


@dataclass(frozen=True)
class Transition:
    origin: int
    option: int
    intended: int
    executed: int
    state: int
    ended: bool
    goal: bool


def move(state, option, target, u, slip):
    if state == target or not INIT[state, option]:
        raise ValueError("invalid state-option pair")
    intended = int(ACTION[state, option])
    actual = motor(intended, u, slip)
    nxt = int(STEP[state, actual])
    return Transition(
        state,
        option,
        intended,
        actual,
        nxt,
        bool(STOP[nxt, option]) or nxt == target,
        nxt == target,
    )
