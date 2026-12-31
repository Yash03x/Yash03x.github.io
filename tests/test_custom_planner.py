"""Compare the browser planner with Python and independent policy evaluation."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import eye, lil_matrix
from scipy.sparse.linalg import spsolve

from options_lab.plan import COSTS, GAMMA, SLIPS, solve
from options_lab.rooms import ACTION, GOALS, INIT, N, STEP, STOP, slip_probs


def browser_plans(cases):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Browser planner comparison requires Node.js 18+")
    version = subprocess.check_output([node, "--version"], text=True)
    if int(version.removeprefix("v").split(".")[0]) < 18:
        pytest.skip("Browser planner comparison requires Node.js 18+")
    helper = Path(__file__).with_name("custom-plans.cjs")
    output = subprocess.check_output(
        [node, str(helper)], input=json.dumps(cases), text=True, timeout=30
    )
    return json.loads(output)


def evaluate_policy(policy, goal, slip, charge):
    """Solve the chain induced by a fixed selector, with no optimization step."""
    pairs = list(zip(*np.nonzero(INIT)))
    index = {pair: i for i, pair in enumerate(pairs)}
    transition = lil_matrix((len(pairs), len(pairs)))
    cost = np.zeros(len(pairs))
    motor = slip_probs(slip)
    for i, (state, option) in enumerate(pairs):
        if state == goal:
            continue
        cost[i] = 1
        for direction, probability in enumerate(motor[ACTION[state, option]]):
            target = STEP[state, direction]
            if target == goal or not probability:
                continue
            following = option
            if STOP[target, option]:
                # Apply the charge even when reselecting the same skill.
                cost[i] += GAMMA * probability * charge
                following = policy[target]
            transition[i, index[target, following]] += probability

    system = eye(len(pairs), format="csr") - GAMMA * transition.tocsr()
    values = spsolve(system, cost)
    return [0 if s == goal else charge + values[index[s, policy[s]]] for s in range(N)]


def test_custom_plans_match_python_and_induced_chain():
    menus = [
        ("Doorway", 0),
        ("Corner", 255),
        ("Inside", 0x55),
        ("Corner", 0xAA),
        ("Doorway", 0x01),
        ("Inside", 0x86),
    ]
    cases = [
        dict(goal=GOALS[name], mask=mask, noise=noise, cost=cost)
        for name, mask in menus
        for noise in range(len(SLIPS))
        for cost in range(len(COSTS))
    ]
    for case, result in zip(cases, browser_plans(cases), strict=True):
        goal, mask = case["goal"], case["mask"]
        slip, charge = SLIPS[case["noise"]], COSTS[case["cost"]]
        python = solve(2, slip, charge, [goal], mask=mask)
        policy = result["policy"]
        np.testing.assert_array_equal(policy, python.policy[0], err_msg=str(case))
        for state, option in enumerate(policy):
            assert INIT[state, option] and (option < 4 or mask & (1 << (option - 4)))
        exact = evaluate_policy(policy, goal, slip, charge)
        for expected in (python.value[0], exact):
            np.testing.assert_allclose(
                result["value"], expected, rtol=0, atol=1e-8, err_msg=str(case)
            )
