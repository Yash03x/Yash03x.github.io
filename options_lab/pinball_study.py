"""Online linear option-critic in a continuous Pinball maze."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import pinball as env

DISCOUNT = 0.99
EPSILON = 0.01
CRITIC_RATE = 0.01
ACTOR_RATE = 0.001
REWARD_SCALE = 100.0
STOP_BIAS = -1.5
COUNTS = (1, 2, 3, 4)
BUDGETS = (5_000, 10_000, 25_000, 60_000)
FREQUENCIES = np.array(list(product(range(4), repeat=4)), dtype=float)
GAIN = 1 / np.maximum(1, np.linalg.norm(FREQUENCIES, axis=1))
BASIS = np.pi * FREQUENCIES


def features(state):
    x, y, vx, vy = state
    unit = np.array([x, y, (vx + 1) / 2, (vy + 1) / 2])
    return np.cos(np.einsum("ij,j->i", BASIS, unit))


def probabilities(logits):
    exps = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


class Agent:
    """Q_U, softmax policies and logistic terminations with a common fixed basis."""

    def __init__(self, count):
        self.count = count
        self.critic = np.zeros((count, len(env.ACTIONS), len(GAIN)))
        self.policy = np.zeros_like(self.critic)
        self.stop = np.zeros((count, len(GAIN)))
        self.stop[:, 0] = STOP_BIAS

    def values(self, phi):
        pi = probabilities(np.einsum("oai,i->oa", self.policy, phi))
        u = np.einsum("oai,i->oa", self.critic, phi)
        return (pi * u).sum(axis=1)

    def select(self, phi, rng, epsilon):
        if self.count == 1:
            return 0
        if rng.random() < epsilon:
            return int(rng.integers(self.count))
        values = self.values(phi)
        best = int(values.argmax())
        if (values == values[best]).sum() > 1:
            return int(rng.choice(np.flatnonzero(values == values[best])))
        return best

    def act(self, phi, option, rng):
        pi = probabilities(np.einsum("ai,i->a", self.policy[option], phi))
        # A last bin ending exactly at one avoids a roundoff-only sixth action.
        action = int(pi.cumsum()[:-1].searchsorted(rng.random(), side="right"))
        return action, pi

    def update(self, phi, option, action, pi, reward, arrival):
        """An absent arrival denotes a true terminal transition, never a timeout."""
        target = reward / REWARD_SCALE
        if arrival is not None:
            values = self.values(arrival)
            beta = expit(self.stop[option] @ arrival)
            best = values.max()
            target += DISCOUNT * ((1 - beta) * values[option] + beta * best)
            # Differentiate the option in force on arrival, before any reselection.
            delta = beta * (1 - beta) * (values[option] - best)
            self.stop[option] -= ACTOR_RATE * delta * GAIN * arrival

        weights = self.critic[option]
        q = np.einsum("ai,i->a", weights, phi)
        baseline = pi @ q
        weights[action] += CRITIC_RATE * (target - q[action]) * GAIN * phi
        advantage = weights[action] @ phi - baseline
        score = -pi
        score[action] += 1
        self.policy[option] += ACTOR_RATE * advantage * score[:, None] * (GAIN * phi)

    def terminate(self, arrival, option, rng):
        # The single-option control has no useful selection decisions.
        return self.count > 1 and rng.random() < expit(self.stop[option] @ arrival)

    def checkpoint(self):
        return {
            f"critic_{self.count}": self.critic,
            f"policy_{self.count}": self.policy,
            f"stop_{self.count}": self.stop,
        }

    @classmethod
    def load(cls, path, count):
        agent = cls(count)
        with np.load(path, allow_pickle=False) as weights:
            for name in ("critic", "policy", "stop"):
                getattr(agent, name)[:] = weights[f"{name}_{count}"]
        return agent


def streams(seed, episode):
    """Training uses episode 0 continuously. Evaluation gets fresh, paired draws."""
    return tuple(np.random.default_rng([seed, episode, i]) for i in (0, 1))


def rollout(agent, seed, episode, record=False, termination="learned"):
    """Freeze weights and disable epsilon exploration. Optionally override stopping."""
    if termination not in ("learned", "never", "always"):
        raise ValueError("Unknown termination setting")
    action_rng, option_rng = streams(seed, episode)
    state = env.START
    phi = features(state)
    option = agent.select(phi, option_rng, 0)
    trace = {"states": [state], "actions": [], "options": [], "starts": [0]}
    calls, switches, total = 1, 0, 0
    usage = [0] * agent.count
    for length in range(1, env.TIMEOUT + 1):
        action, _ = agent.act(phi, option, action_rng)
        state, reward, hit = env.step(state, action)
        total += reward
        usage[option] += 1
        if record:
            trace["states"].append(state)
            trace["actions"].append(action)
            trace["options"].append(option)
        if hit or length == env.TIMEOUT:
            break
        phi = features(state)
        if termination == "always" or (
            termination == "learned" and agent.terminate(phi, option, option_rng)
        ):
            previous = option
            option = agent.select(phi, option_rng, 0)
            switches += int(previous != option)
            calls += 1
            if record:
                trace["starts"].append(length)

    summary = {
        "steps": length,
        "return": total,
        "hit": hit,
        "calls": calls,
        "switches": switches,
        "usage": usage,
    }
    return summary, trace if record else None


def evaluate(agent, seed, episodes, record=False, termination="learned"):
    outcomes, replay = [], None
    for i in range(1, episodes + 1):
        result, trace = rollout(agent, seed, i, record and i == 1, termination)
        outcomes.append(result)
        if trace is not None:
            replay = {
                "count": agent.count,
                "seed": seed,
                "episode": i,
                **result,
                **trace,
            }
    # Store one column per metric. Column index i denotes the same evaluation draw.
    return {k: [row[k] for row in outcomes] for k in outcomes[0]}, replay


def train(count, seed, budgets, episodes):
    agent = Agent(count)
    action_rng, option_rng = streams(seed, 0)
    completed = {"steps": [], "returns": [], "hits": []}
    snapshots = []
    length, total = 0, 0
    for move in range(1, budgets[-1] + 1):
        if length == 0:
            state = env.START
            phi = features(state)
            option = agent.select(phi, option_rng, EPSILON)
            total = 0
        action, pi = agent.act(phi, option, action_rng)
        state, reward, hit = env.step(state, action)
        total += reward
        length += 1
        arrival = None if hit else features(state)
        agent.update(phi, option, action, pi, reward, arrival)
        if hit or length == env.TIMEOUT:
            completed["steps"].append(length)
            completed["returns"].append(total)
            completed["hits"].append(hit)
            length, total = 0, 0
        else:
            phi = arrival
            if agent.terminate(phi, option, option_rng):
                option = agent.select(phi, option_rng, EPSILON)
        if move in budgets:
            keep = seed == 0 and move == budgets[-1]
            frozen, replay = evaluate(agent, seed, episodes, keep)
            start = features(env.START)
            logits = np.einsum("oai,i->oa", agent.policy, start)
            snapshots.append(
                {
                    "moves": move,
                    "completed": len(completed["steps"]),
                    "partial_steps": length,
                    "partial_return": total,
                    "evaluation": frozen,
                    "initial_values": agent.values(start).tolist(),
                    "initial_policies": probabilities(logits).tolist(),
                }
            )

    report = {
        "count": count,
        "seed": seed,
        "training": completed,
        "snapshots": snapshots,
    }
    # Probe the frozen selector with termination forced off or on at every step.
    # With one option both are redundant, so report uniform actions instead.
    if count > 1:
        report["committed"], _ = evaluate(agent, seed, episodes, termination="never")
        report["every_step"], _ = evaluate(agent, seed, episodes, termination="always")
    else:
        report["untrained"], _ = evaluate(Agent(1), seed, episodes)
    return report, replay, agent.checkpoint() if seed == 0 else {}


def _worker(task):
    with threadpool_limits(1), np.errstate(over="raise", invalid="raise"):
        return train(*task)


def study(out, jobs, seeds, budgets, episodes):
    out.mkdir(parents=True, exist_ok=True)
    runs, samples, weights = [], [], {}
    tasks = [(k, s, budgets, episodes) for s in range(seeds) for k in COUNTS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for row, trace, arrays in pool.map(_worker, tasks):
            runs.append(row)
            if trace:
                samples.append(trace)
                weights.update(arrays)
            evaluation = row["snapshots"][-1]["evaluation"]
            print(row["seed"], row["count"], np.mean(evaluation["steps"]), flush=True)

    experiment = {
        "budgets": budgets,
        "seeds": list(range(seeds)),
        "eval_episodes": episodes,
        "discount": DISCOUNT,
        "epsilon": EPSILON,
        "critic_rate": CRITIC_RATE,
        "actor_rate": ACTOR_RATE,
        "reward_scale": REWARD_SCALE,
        "stop_bias": STOP_BIAS,
        "timeout": env.TIMEOUT,
        "runs": runs,
    }
    layout = {
        "initial": env.START,
        "goal": env.GOAL,
        "goal_radius": env.GOAL_RADIUS,
        "radius": env.RADIUS,
        "obstacles": env.OBSTACLES,
        "duration": env.DT,
        "impulse": env.IMPULSE,
        "drag": env.DRAG,
        "actions": env.ACTIONS,
    }
    replay = {"layout": layout, "budget": budgets[-1], "runs": samples}
    (out / "pinball.json").write_text(json.dumps(experiment, allow_nan=False) + "\n")
    (out / "pinball-replay.json").write_text(json.dumps(replay, allow_nan=False) + "\n")
    np.savez_compressed(out / "pinball.npz", **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    args = parser.parse_args()
    if min(args.jobs, args.seeds, args.episodes, *args.budgets) < 1:
        parser.error("All counts must be positive")
    if sorted(set(args.budgets)) != list(args.budgets):
        parser.error("Budgets must be strictly increasing")
    study(args.out, args.jobs, args.seeds, args.budgets, args.episodes)
