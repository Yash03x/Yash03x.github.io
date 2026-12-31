"""Train a synchronous, RAM-based Option-Critic adaptation in seven ALE tasks."""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from itertools import product
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch
from torch import nn

from .arcade_summary import summarize

gym.register_envs(ale_py)

GAMES = ("Asterix", "MsPacman", "Seaquest", "Zaxxon", "Amidar", "Breakout", "Hero")
# (number of learned policies, immediate termination margin)
METHODS = {"random": (0, 0.0), "flat": (1, 0.0), "oc": (8, 0.01), "oc0": (8, 0.0)}
# Keep the initial four methods as the default comparison.
DEFAULTS = tuple(METHODS)
METHODS["cost"] = (8, 0.01)
ENV = dict(
    obs_type="ram",
    frameskip=4,
    repeat_action_probability=0.25,
    full_action_space=False,
    max_num_frames_per_episode=108_000,
)
STREAMS, ROLLOUT = 8, 16
GAMMA, RATE, ENTROPY = 0.99, 0.0007, 0.01
TRAIN_EPS, TEST_EPS = 0.10, 0.05
STEPS, EPISODES, TEST_CAP = 65_536, 8, 4500


def make_env(game):
    return gym.make(f"ALE/{game}-v5", **ENV)


class OptionCritic(nn.Module):
    def __init__(self, actions, options):
        super().__init__()
        self.options = options
        self.trunk = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU()
        )
        self.q = nn.Linear(128, options)
        self.pi = nn.Linear(128, actions * options)
        self.stop = nn.Linear(128, options) if options > 1 else None

    def forward(self, ram):
        features = self.trunk(ram.float() / 255)
        q = self.q(features)
        logits = self.pi(features).unflatten(-1, (self.options, -1))
        beta = self.stop(features).sigmoid() if self.stop else torch.zeros_like(q)
        return q, logits, beta


def select(q, beta, previous, epsilon, rng, *, trace=None):
    """Check termination on arrival under the previous option. -1 means reset."""
    rows = torch.arange(len(previous))
    draw = torch.rand(len(previous), generator=rng)
    stop = draw < beta[rows, previous]
    launch = stop | (previous == -1)
    explore = torch.rand(len(previous), generator=rng) < epsilon
    random_option = torch.randint(q.size(-1), previous.shape, generator=rng)
    greedy = q.argmax(-1)
    choice = torch.where(explore, random_option, greedy)
    if trace is not None and launch.item():
        # The episode evaluator runs one environment. Recording a launch
        # reads the original random draws without sampling any new values.
        old = previous.item()
        trace.append(
            {
                "option": choice.item(),
                "greedy": greedy.item(),
                "explore": explore.item(),
                "stop_probability": beta[0, old].item() if old >= 0 else None,
                "stop_draw": draw.item() if old >= 0 else None,
                "moves": 0,
                "score": 0,
            }
        )
    return torch.where(launch, choice, previous), launch


@torch.no_grad()
def act(net, ram, previous, epsilon, rng, *, reselect=False, trace=None):
    q, logits, beta = net(ram)
    if reselect:
        # Change only the stopping rule. Preserve the random draw schedule.
        beta = torch.ones_like(beta)
    options, launches = select(q, beta, previous, epsilon, rng, trace=trace)
    probs = logits[torch.arange(len(options)), options].softmax(-1)
    # One uniform draw per action, including on the single-policy control.
    u = torch.rand((len(options), 1), generator=rng)
    actions = (probs.cumsum(-1)[:, :-1] <= u).sum(-1)
    return options, launches, actions


@torch.no_grad()
def returns(rewards, terminal, truncated, arrival_value):
    """Follow sampled options inside a rollout. Never cross an episode reset."""
    future = arrival_value[-1]
    out = torch.empty_like(rewards)
    for i in reversed(range(len(rewards))):
        future = torch.where(truncated[i], arrival_value[i], future)
        future = rewards[i] + GAMMA * future.masked_fill(terminal[i], 0)
        out[i] = future
    return out


def loss(
    net,
    states,
    arrivals,
    options,
    actions,
    rewards,
    terminal,
    truncated,
    margin,
    *,
    cost=False,
):
    """All inputs start with (rollout time, stream). Q and beta use the old option."""
    q, logits, _ = net(states)
    q_next, _, beta = net(arrivals)
    old = options.unsqueeze(-1)
    value = q.gather(-1, old).squeeze(-1)
    stop = beta.gather(-1, old).squeeze(-1)
    # The critic supplies baselines and bootstrap values. Neither the actor nor
    # the stopping gradient should differentiate through those estimates.
    with torch.no_grad():
        keep = q_next.gather(-1, old).squeeze(-1)
        choose = (1 - TRAIN_EPS) * q_next.amax(-1) + TRAIN_EPS * q_next.mean(-1)
        arrival_value = (1 - stop) * keep + stop * choose
        if cost:
            # Harb et al. (2018), Eq. 8. A real terminal has no next
            # selection. A time truncation still has a continuation value.
            # Charge the expected termination event once per arrival, even
            # when the selector ultimately chooses the same option again.
            rewards = rewards - GAMMA * margin * stop.masked_fill(terminal, 0)
        target = returns(rewards, terminal, truncated, arrival_value)
        advantage = target - value
        stop_advantage = (keep - choose + margin).masked_fill(terminal, 0)
    logp = logits.gather(-2, old.unsqueeze(-1).expand_as(logits[..., :1, :]))
    logp = logp.squeeze(-2).log_softmax(-1)
    log_action = logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    critic = 0.5 * (target - value).square()
    actor = -log_action * advantage - ENTROPY * entropy
    return (critic + actor + stop * stop_advantage).mean()


def train(envs, net, seed, steps, margin, *, cost=False):
    """Each stream carries its current option across gradient updates."""
    if steps <= 0 or steps % (ROLLOUT * len(envs)):
        raise ValueError("steps must be a positive multiple of rollout × streams")
    optimizer = torch.optim.Adam(net.parameters(), lr=RATE)
    rng = torch.Generator().manual_seed(100_000 + seed)
    n = len(envs)
    obs = np.stack(
        [env.reset(seed=10_000 + seed * n + i)[0] for i, env in enumerate(envs)]
    )
    previous = torch.full((n,), -1)
    shape = (ROLLOUT, n)
    states = np.empty((*shape, 128), dtype=np.uint8)
    arrivals = np.empty_like(states)
    options = torch.empty(shape, dtype=torch.long)
    actions = torch.empty_like(options)
    rewards = np.empty(shape, dtype=np.float32)
    terminal = np.empty(shape, dtype=bool)
    truncated = np.empty_like(terminal)
    updates = steps // (ROLLOUT * n)
    curve = []
    points = episodes = launches = 0
    for update in range(1, updates + 1):
        for t in range(ROLLOUT):
            states[t] = obs
            options[t], start, actions[t] = act(
                net, torch.from_numpy(obs), previous, TRAIN_EPS, rng
            )
            launches += int(start.sum())
            previous = options[t].clone()
            for j, (env, action) in enumerate(zip(envs, actions[t].tolist())):
                nxt, r, end, cut, _ = env.step(action)
                arrivals[t, j] = nxt
                rewards[t, j], terminal[t, j], truncated[t, j] = r, end, cut
                if end or cut:
                    episodes += 1
                    previous[j] = -1
                    nxt = env.reset()[0]
                obs[j] = nxt

        points += int(rewards.sum())
        objective = loss(
            net,
            torch.from_numpy(states),
            torch.from_numpy(arrivals),
            options,
            actions,
            torch.from_numpy(np.sign(rewards)),
            torch.from_numpy(terminal),
            torch.from_numpy(truncated),
            margin,
            cost=cost,
        )
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        if update % max(1, updates // 8) == 0 or update == updates:
            curve.append(
                dict(
                    steps=update * n * ROLLOUT,
                    points=points,
                    completed_episodes=episodes,
                    launches=launches if net.options > 1 else None,
                )
            )
    return curve


@torch.inference_mode()
def evaluate(
    env, net, seed, episodes, cap=TEST_CAP, *, reselect=False, trace_episode=None
):
    """Fresh environment and policy streams per episode. No learning."""
    if trace_episode is not None and (
        type(trace_episode) is not int
        or not 1 <= trace_episode <= episodes
        or net is None
    ):
        raise ValueError("trace a valid one-based episode with a trained agent")
    results = []
    for i in range(episodes):
        trace = [] if trace_episode == i + 1 else None
        episode_seed = 1_000_000 + seed * episodes + i
        obs, _ = env.reset(seed=episode_seed)
        rng = torch.Generator().manual_seed(2_000_000 + episode_seed)
        previous = torch.tensor([-1])
        use = [0] * net.options if net is not None else []
        score = launches = switches = 0
        for step in range(1, cap + 1):
            if net is None:
                action = int(torch.randint(int(env.action_space.n), (), generator=rng))
            else:
                option, start, action = act(
                    net,
                    torch.from_numpy(obs[None]),
                    previous,
                    TEST_EPS,
                    rng,
                    reselect=reselect,
                    trace=trace,
                )
                launches += int(start)
                switches += int(step > 1 and previous.item() != option.item())
                use[option.item()] += 1
                previous = option
                action = action.item()
            obs, reward, end, cut, _ = env.step(action)
            score += reward
            if trace is not None:
                trace[-1]["moves"] += 1
                trace[-1]["score"] += reward
            if end or cut:
                break
        row = dict(
            seed=episode_seed,
            score=score,
            steps=step,
            terminal=bool(end),
            truncated=bool(cut or not end),
        )
        if trace is not None:
            row["trace"] = trace
        if len(use) > 1 or trace is not None:
            row.update(launches=launches, switches=switches, option_steps=use)
        results.append(row)
    return results


def load_weights(path, actions, options):
    net = OptionCritic(actions, options)
    with np.load(path, allow_pickle=False) as weights:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return net.eval()


def run(game, method, seed, steps, episodes, save_weights=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    count, margin = METHODS[method]
    curve, net = [], None
    if count:
        with ExitStack() as stack:
            envs = [stack.enter_context(make_env(game)) for _ in range(STREAMS)]
            net = OptionCritic(int(envs[0].action_space.n), count)
            curve = train(envs, net, seed, steps, margin, cost=method == "cost")
            net.eval()
        if save_weights is not None:
            save_weights.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(
                save_weights / f"{game}-{method}-{seed}.npz",
                **{k: v.numpy() for k, v in net.state_dict().items()},
            )
    with make_env(game) as env:
        test = evaluate(env, net, seed, episodes)
        actions = int(env.action_space.n)
    result = dict(
        game=game,
        method=method,
        seed=seed,
        actions=actions,
        training=curve,
        evaluation=test,
        mean_score=statistics.mean(e["score"] for e in test),
    )
    if count > 1:
        steps_test = sum(e["steps"] for e in test)
        result["steps_per_launch"] = steps_test / sum(e["launches"] for e in test)
        result["switches_per_100_steps"] = (
            100 * sum(e["switches"] for e in test) / steps_test
        )
    if method == "oc":
        with make_env(game) as env:
            result["reselect"] = evaluate(env, net, seed, episodes, reselect=True)
    print(game, method, seed, result["mean_score"], flush=True)
    return result


def report(runs, steps, episodes):
    included = {r["method"] for r in runs}
    return dict(
        packages={k: version(k) for k in ("ale-py", "gymnasium", "numpy", "torch")},
        environment=ENV,
        train_steps_per_fit=steps,
        streams=STREAMS,
        rollout=ROLLOUT,
        gamma=GAMMA,
        training_reward="sign minus gamma times margin times nonterminal beta for cost, sign otherwise"
        if "cost" in included
        else "sign",
        optimizer="Adam",
        learning_rate=RATE,
        entropy_coefficient=ENTROPY,
        train_epsilon=TRAIN_EPS,
        test_epsilon=TEST_EPS,
        test_episodes=episodes,
        test_step_cap=TEST_CAP,
        methods={
            k: dict(
                options=v[0],
                margin=v[1],
                **({"discounted_cost": v[1]} if k == "cost" else {}),
            )
            for k, v in METHODS.items()
            if k in included
        },
        summary=summarize(runs),
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", nargs="+", choices=GAMES, default=GAMES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULTS))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("tmp/arcade.json"))
    parser.add_argument("--save-weights", type=Path, metavar="DIR")
    args = parser.parse_args()
    if min(args.seeds, args.episodes, args.jobs, args.steps) <= 0:
        parser.error("counts must be positive")
    if args.steps % (STREAMS * ROLLOUT):
        parser.error(f"steps must be a multiple of {STREAMS * ROLLOUT}")
    if len(set(args.games)) != len(args.games) or len(set(args.methods)) != len(
        args.methods
    ):
        parser.error("provide each game and method only once")
    jobs = product(
        args.games,
        args.methods,
        range(args.seeds),
        [args.steps],
        [args.episodes],
        [args.save_weights],
    )
    if args.jobs == 1:
        runs = [run(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = list(pool.map(run, *zip(*jobs)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report(runs, args.steps, args.episodes), indent=2, allow_nan=False)
        + "\n"
    )
