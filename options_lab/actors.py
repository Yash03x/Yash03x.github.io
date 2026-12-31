"""Differentiate exact Markov-option values on four tasks with two shared skills.

This is a model-based tabular adaptation of the option-critic gradients.
The selector observes target and cell. The shared skills only observe the cell.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax, expit
from threadpoolctl import threadpool_limits

from .rooms import STEP, INDEX, N, slip_probs

TARGETS = [INDEX[pt] for pt in [(0, 0), (10, 0), (0, 10), (10, 10)]]
GAMMA = 0.95
SLIP = 1 / 3
CHARGES = (0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0, 2.0)


def kernel():
    # T[s,a,t] includes failed moves and wall collisions.
    return np.einsum("ad,sdt->sat", slip_probs(SLIP), np.eye(N)[STEP])


T = kernel()


def initial(seed, skills=2):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(0, 0.1, shape)
        for shape in [(len(TARGETS), N, skills), (N, skills, 4), (N, skills)]
    ]


def chain(mu, pi, beta, goal):
    k = mu.shape[1]
    # Visit the next state under the old skill, then decide whether to stop.
    arrival = np.einsum("soa,sat->sot", pi, T)
    arrival[:, :, goal] = 0.0
    change = (1 - beta[:, :, None]) * np.eye(k) + beta[:, :, None] * mu[:, None, :]
    trans = np.einsum("sot,toi->soti", arrival, change).reshape(N * k, N * k)
    start = (np.arange(N) != goal) / (N - 1)
    return start, arrival, trans


def objective(params, cost, evaluate=False):
    """Mean return and exact gradients with a charge for each selector call."""
    raw_mu, raw_pi, raw_beta = params
    selectors = softmax(raw_mu, axis=-1)
    pi = softmax(raw_pi, axis=-1)
    beta = expit(raw_beta)
    k = beta.shape[1]
    grad = [np.zeros_like(p) for p in params]
    dmu, dpi, dbeta = grad
    total = 0.0
    stats = []
    for g, (goal, mu) in enumerate(zip(TARGETS, selectors)):
        start, arrival, P = chain(mu, pi, beta, goal)
        initial_mass = (start[:, None] * mu).ravel()
        stop_chance = np.einsum("sot,to->so", arrival, beta)
        system = np.eye(P.shape[0]) - GAMMA * P
        reward = -1 - GAMMA * cost * stop_chance
        q = np.linalg.solve(system, reward.ravel()).reshape(N, k)
        visits = np.linalg.solve(system.T, initial_mass).reshape(N, k)
        avg = (mu * q).sum(axis=1)
        v = avg - cost
        total += start @ v
        # Shared skill policies and terminations average their gradients across tasks.
        arrive = GAMMA * np.einsum("so,sot->to", visits, arrival)
        starts = start + (arrive * beta).sum(1)
        dmu[g] = starts[:, None] * mu * (q - avg[:, None])
        dbeta += arrive * beta * (1 - beta) * (v[:, None] - q)
        continuation = (1 - beta) * q + beta * v[:, None]
        continuation[goal] = 0.0
        qu = -1 + GAMMA * np.einsum("sat,to->soa", T, continuation)
        dpi += visits[:, :, None] * pi * (qu - q[:, :, None])
        if evaluate:
            # Same stochastic policy, *undiscounted* counts to absorption.
            counts = np.linalg.solve((np.eye(len(P)) - P).T, initial_mass).reshape(N, k)
            mass = initial_mass
            bounded_moves = 0.0
            bounded_choices = 1.0
            for step in range(100):
                bounded_moves += mass.sum()
                if step < 99:
                    bounded_choices += mass @ stop_chance.ravel()
                mass = np.einsum("i,ij->j", mass, P)
                assert np.isfinite(mass).all() and mass.min() >= 0
                assert mass.sum() <= 1 + 1e-11
            stats.append(
                [
                    float(counts.sum()),
                    float(1 + (counts * stop_chance).sum()),
                    float(1 - mass.sum()),
                    float(bounded_moves),
                    float(bounded_choices),
                ]
            )
    return total / len(TARGETS), [p / len(TARGETS) for p in grad], stats


def fit(seed, cost, iterations=140, rate=0.085):
    params = initial(seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    curve = []
    for t in range(1, iterations + 1):
        value, grad, _ = objective(params, cost)
        if (t - 1) % 10 == 0:
            curve.append(round(float(value), 7))
        for i, delta in enumerate(grad):
            m[i] = 0.9 * m[i] + 0.1 * delta
            v[i] = 0.999 * v[i] + 0.001 * delta**2
            params[i] += (
                rate * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
            )
    value, _, stats = objective(params, cost, evaluate=True)
    curve.append(round(float(value), 7))
    moves, choices, p100, m100, d100 = np.mean(stats, axis=0)
    report = {
        "seed": seed,
        "charge": cost,
        "objective": curve,
        "moves": round(float(moves), 6),
        "decisions": round(float(choices), 6),
    }
    report.update(
        {
            "success_100": round(float(p100), 7),
            "moves_capped_100": round(float(m100), 5),
            "decisions_capped_100": round(float(d100), 5),
        }
    )
    return params, report


def check_gradient(seed=33, cost=0.7, h=1e-5):
    params = initial(seed)
    rng = np.random.default_rng(seed + 1)
    _, grad, _ = objective(params, cost)
    errors = []
    for p, g in zip(params, grad):
        direction = rng.normal(size=p.shape)
        direction /= np.linalg.norm(direction)
        original = p.copy()
        p[:] = original + h * direction
        plus = objective(params, cost)[0]
        p[:] = original - h * direction
        minus = objective(params, cost)[0]
        p[:] = original
        errors.append(float(abs((plus - minus) / (2 * h) - (g * direction).sum())))
    return errors


def study(out, seeds=8):
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    errors = check_gradient()
    assert max(errors) < 1e-6
    for cost in CHARGES:
        for seed in range(seeds):
            params, r = fit(seed, cost)
            if seed == 0:
                np.savez_compressed(
                    out / f"actors-{cost:g}.npz",
                    mu=softmax(params[0], -1),
                    pi=softmax(params[1], -1),
                    beta=expit(params[2]),
                )
            runs.append(r)
            print(cost, seed, r["moves"], r["decisions"], r["success_100"], flush=True)
    result = {
        "targets": TARGETS,
        "gamma": GAMMA,
        "slip": SLIP,
        "gradient_errors": errors,
        "seeds": seeds,
        "iterations": 140,
        "record_interval": 10,
        "runs": runs,
    }
    (out / "actors.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        study(args.out)
