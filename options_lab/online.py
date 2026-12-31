"""Model-free tabular option-critic and a primitive Q-learning baseline.

The actors know how many states and actions exist. They see only sampled
transitions. A caller handles the task, resets, time limits and random streams.
"""

from dataclasses import dataclass
from math import exp
from random import Random

import numpy as np


@dataclass(frozen=True)
class Rates:
    gamma: float = 0.99
    critic: float = 0.25
    policy: float = 8.0
    termination: float = 1.0
    epsilon: float = 0.1

    def __post_init__(self):
        if not 0 <= self.gamma < 1 or not 0 <= self.epsilon <= 1:
            raise ValueError("discount must be in [0,1), epsilon in [0,1]")
        if not 0 < self.critic <= 1 or min(self.policy, self.termination) < 0:
            raise ValueError("invalid step sizes")


def sample_best(values: list[float], random: Random, epsilon: float) -> int:
    """Uniform random tie breaking. A tied first visit should not favor option 0."""
    if len(values) == 1:
        return 0
    if random.random() < epsilon:
        return random.randrange(len(values))
    best = max(values)
    return random.choice([i for i, x in enumerate(values) if x == best])


def greedy(values):
    """A distribution over all maximizing choices, with exploration turned off."""
    a = np.asarray(values)
    high = a == a.max(axis=-1, keepdims=True)
    return high / high.sum(axis=-1, keepdims=True)


def expectation(p, q):
    return sum(x * y for x, y in zip(p, q, strict=True))


def softmax(logits):
    m = max(logits)
    scaled = [exp(x - m) for x in logits]
    total = sum(scaled)
    return [x / total for x in scaled]


class OptionCritic:
    """Stochastic actions within an option and a learned decision to return.

    Q_U(s, o, a) is updated directly. Q_Omega(s, o) is its expectation
    under the current intra-option policy, cached only for faster selection.
    Each option can initiate in every state.
    """

    def __init__(self, states, actions, skills, *, rates=Rates(), fixed_beta=None):
        if min(states, actions, skills) < 1:
            raise ValueError("states, actions and skills must all be positive")
        if fixed_beta is not None and not 0 <= fixed_beta <= 1:
            raise ValueError("a fixed termination probability must lie in [0,1]")
        self.skills, self.actions = skills, actions
        self.rates, self.fixed_beta = rates, fixed_beta
        self.q = [[0.0] * skills for _ in range(states)]
        self.qu = [[0.0] * actions for _ in range(states * skills)]
        self.logits = [[0.0] * actions for _ in range(states * skills)]
        self.pi = [[1 / actions] * actions for _ in range(states * skills)]
        self.stop_logits = [0.0] * (states * skills)
        self.beta = [0.5 if fixed_beta is None else fixed_beta] * (states * skills)

    def choose(self, state, random):
        return sample_best(self.q[state], random, self.rates.epsilon)

    def act(self, state, option, random):
        r = random.random()
        for a, p in enumerate(self.pi[state * self.skills + option]):
            r -= p
            if r < 0:
                return a
        return self.actions - 1

    def returns_control(self, arrival, option, random):
        return random.random() < self.beta[arrival * self.skills + option]

    def update(self, state, option, action, reward, arrival, terminal):
        """One sample backup, then the intra-option and termination updates."""
        rates = self.rates
        row = state * self.skills + option
        nxt = arrival * self.skills + option
        target = reward
        if not terminal:
            # Capture the continuation and stop values before writing Q.
            # The arrival may be the current state after a collision.
            onward = self.q[arrival][option]
            advantage_of_stopping = max(self.q[arrival]) - onward
            b = self.beta[nxt]
            target += rates.gamma * (onward + b * advantage_of_stopping)
        qu = self.qu[row]
        qu[action] += rates.critic * (target - qu[action])
        pi = self.pi[row]
        # Subtract the state-option baseline from the selected action value.
        # The gradient of log softmax is one_hot(action) minus pi.
        delta = rates.policy * (qu[action] - expectation(pi, qu))
        logits = self.logits[row]
        for a, prob in enumerate(pi):
            logits[a] += delta * ((a == action) - prob)
        updated = self.pi[row] = softmax(logits)
        self.q[state][option] = expectation(updated, qu)
        if not terminal and self.fixed_beta is None:
            self.stop_logits[nxt] += (
                rates.termination * b * (1 - b) * advantage_of_stopping
            )
            self.beta[nxt] = 1 / (1 + exp(-self.stop_logits[nxt]))

    def frozen(self):
        """Greedy selector, stochastic skill policies, stochastic terminations."""
        shape = len(self.q), self.skills
        return (
            greedy(self.q),
            np.asarray(self.pi).reshape(*shape, self.actions),
            np.asarray(self.beta).reshape(shape),
        )


class PrimitiveQ:
    """One-step tabular Q-learning. The option interface has one trivial head."""

    skills = 1

    def __init__(self, states, actions, *, rates=Rates()):
        self.q = [[0.0] * actions for _ in range(states)]
        self.rates = rates

    def choose(self, state, random):
        return 0

    def act(self, state, option, random):
        return sample_best(self.q[state], random, self.rates.epsilon)

    def returns_control(self, arrival, option, random):
        return True

    def update(self, state, option, action, reward, arrival, terminal):
        continuation = 0.0 if terminal else self.rates.gamma * max(self.q[arrival])
        row = self.q[state]
        row[action] += self.rates.critic * (reward + continuation - row[action])

    def frozen(self):
        return (
            np.ones((len(self.q), 1)),
            greedy(self.q)[:, None, :],
            np.ones((len(self.q), 1)),
        )
