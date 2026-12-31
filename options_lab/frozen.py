"""Freeze a trained actor, then change its available skills or stopping rule."""

from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Iterable

import numpy as np

from .online import greedy
from .measure import evaluate
from .rooms import CELLS, N, STEP, motor, ACTIONS

STOPS = ("learned", "each", "never")


@dataclass(frozen=True)
class OptionSet:
    """Numeric policy snapshot. Keep global skill IDs fixed across interventions."""

    values: np.ndarray
    policy: np.ndarray
    beta: np.ndarray

    def __post_init__(self):
        if (
            self.values.ndim != 2
            or self.values.shape[0] != N
            or self.values.shape[1] < 1
        ):
            raise ValueError("expected an N-by-K array of option values")
        if (
            self.policy.shape != (*self.values.shape, 4)
            or self.beta.shape != self.values.shape
        ):
            raise ValueError("incompatible policy shapes")
        if not np.isfinite(self.values).all():
            raise ValueError("non-finite values")
        if np.any(self.policy < 0) or not np.allclose(self.policy.sum(-1), 1):
            raise ValueError("invalid action distributions")
        if not np.all((self.beta >= 0) & (self.beta <= 1)):
            raise ValueError("invalid termination probabilities")
        for name in ("values", "policy", "beta"):
            array = getattr(self, name).copy()
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @classmethod
    def from_agent(cls, agent):
        _, pi, beta = agent.frozen()
        return cls(np.asarray(agent.q), pi, beta)

    def save(self, path):
        np.savez_compressed(
            path, values=self.values, policy=self.policy, beta=self.beta
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(**dict(archive))

    @property
    def size(self):
        return self.values.shape[1]

    def actor(self, allowed: Iterable[int] | None = None, stop="learned"):
        """Keep a specified group of skills. Restrict only future selections.

        No values or policies are re-estimated. The selector breaks ties uniformly
        among surviving skills. The returned actor is ready to run or evaluate.
        """
        ids = tuple(range(self.size)) if allowed is None else tuple(allowed)
        if (
            not ids
            or len(ids) != len(set(ids))
            or any(
                isinstance(i, bool)
                or not isinstance(i, (int, np.integer))
                or not 0 <= i < self.size
                for i in ids
            )
        ):
            raise ValueError("expected a nonempty set of distinct valid option IDs")
        if stop not in STOPS:
            raise ValueError(f"unknown stopping rule {stop}")
        mask = np.zeros(self.size, dtype=bool)
        mask[list(ids)] = True
        selector = greedy(np.where(mask, self.values, -np.inf))
        if stop == "learned":
            beta = self.beta
        else:
            beta = np.full_like(self.beta, 1.0 if stop == "each" else 0.0)
        return FrozenActor(selector, self.policy, beta)


@dataclass(frozen=True)
class FrozenActor:
    selector: np.ndarray
    policy: np.ndarray
    beta: np.ndarray

    def score(self, goal, horizon=100, slip=1 / 3):
        return evaluate(
            self.selector, self.policy, self.beta, goal, slip=slip, horizon=horizon
        )

    def rollout(self, goal, seed=73, horizon=100, slip=1 / 3, start=None):
        """A sampled call-and-return trajectory with independent random streams."""
        if goal not in range(N) or horizon <= 0 or not 0 <= slip <= 1:
            raise ValueError("invalid episode")
        starts, noise, skills, actions, stops = (
            Random(seed * 11 + i) for i in range(5)
        )
        if start is None:
            j = starts.randrange(N - 1)
            start = j + int(j >= goal)
        if start not in range(N) or start == goal:
            raise ValueError("start must be a valid nonterminal cell")
        state, option = start, None
        for t in range(horizon):
            decision = option is None
            if decision:
                option = skills.choices(
                    range(self.selector.shape[1]), weights=self.selector[state]
                )[0]
            command = actions.choices(range(4), weights=self.policy[state, option])[0]
            executed = motor(command, noise.random(), slip)
            arrival = int(STEP[state, executed])
            reached = arrival == goal
            ended = reached or stops.random() < self.beta[arrival, option]
            yield {
                "move": t + 1,
                "cell": CELLS[state],
                "skill": option,
                "decision": decision,
                "command": ACTIONS[command],
                "executed": ACTIONS[executed],
                "arrival": CELLS[arrival],
                "ended": bool(ended),
                "goal": reached,
            }
            if reached:
                break
            state = arrival
            if ended:
                option = None


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", type=int, choices=(4, 8), default=4)
    parser.add_argument("--keep", nargs="+", type=int)
    parser.add_argument("--stop", choices=STOPS, default="learned")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    snapshot = OptionSet.load(args.results / f"switch-{args.skills}.npz")
    actor = snapshot.actor(args.keep, args.stop)
    from .rooms import INDEX

    # Seed 10000 was assigned the first destination, the top left of the new room.
    goal = INDEX[(6, 6)]
    if args.trace:
        for event in actor.rollout(goal, seed=args.seed):
            print(json.dumps(event))
    print(json.dumps(actor.score(goal), indent=2))


if __name__ == "__main__":
    main()
