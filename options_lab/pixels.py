"""Option-Critic from four stacked ALE observations, with a replay-trained critic."""

import argparse
import json
from contextlib import closing
from copy import deepcopy
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean

import ale_py
import numpy as np
import torch
from torch import nn

from .arcade import ENTROPY, GAMMA, GAMES, TEST_CAP, TEST_EPS, TRAIN_EPS, select
from .pixels_report import summaries

ENV = dict(
    stack_num=4,
    img_height=84,
    img_width=84,
    grayscale=True,
    maxpool=True,
    frameskip=4,
    repeat_action_probability=0.25,
    full_action_space=True,
    noop_max=30,
    use_fire_reset=False,
    reward_clipping=False,
    episodic_life=False,
    max_num_frames_per_episode=108_000,
    autoreset_mode="NextStep",
    num_threads=2,
)
STREAMS, BATCH, CAPACITY, SYNC = 32, 32, 16_384, 128
MARGIN, RATE = 0.01, 0.00025
ACTIONS = 18  # ALE's full discrete set


def make_env(game, streams):
    name = "ms_pacman" if game == "MsPacman" else game.lower()
    return ale_py.AtariVectorEnv(name, num_envs=streams, **ENV)


class PixelCritic(nn.Module):
    """A shared convolutional encoder with separate Q, policy and stopping heads."""

    def __init__(self, options):
        super().__init__()
        self.options = options
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
        )
        self.q = nn.Linear(512, options)
        self.policy = nn.Linear(512, options * ACTIONS)
        self.stop = nn.Linear(512, options)

    def forward(self, state):
        h = self.encoder(state.float() / 255)
        return (
            self.q(h),
            self.policy(h).view(-1, self.options, ACTIONS),
            self.stop(h).sigmoid(),
        )


class Replay:
    """Consecutive four-frame stacks share three frames, even on a final step."""

    def __init__(self, seed, capacity=CAPACITY):
        self.frames = np.empty((capacity, 5, 84, 84), dtype=np.uint8)
        self.options = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminal = np.empty(capacity, dtype=bool)
        self.cursor = self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, states, arrivals, options, rewards, terminal, valid):
        rows = (self.cursor + np.arange(valid.sum())) % len(self.frames)
        self.frames[rows, :4] = states[valid]
        self.frames[rows, 4] = arrivals[valid, -1]
        self.options[rows] = options[valid]
        self.rewards[rows] = rewards[valid]
        self.terminal[rows] = terminal[valid]
        self.cursor = (self.cursor + len(rows)) % len(self.frames)
        self.size = min(self.size + len(rows), len(self.frames))

    def sample(self, device, batch=BATCH):
        idx = self.rng.integers(self.size, size=batch)
        return tuple(
            torch.as_tensor(a[idx], device=device)
            for a in (self.frames, self.options, self.rewards, self.terminal)
        )


def chosen(x, options):
    return x.gather(1, options[:, None]).squeeze(1)


@torch.no_grad()
def backup(q_next, beta_next, options, rewards, terminal):
    """One-step intra-option Q-learning. A truncation still has a successor."""
    keep = chosen(q_next, options)
    stop = chosen(beta_next, options)
    arrival = (1 - stop) * keep + stop * q_next.amax(1)
    return rewards + GAMMA * arrival.masked_fill(terminal, 0)


def actor_loss(current, arrival, options, actions, rewards, terminal, valid):
    """Use the current option's action logit at departure and its stop rate at arrival."""
    q, logits, _ = current
    q_next, _, beta = arrival
    with torch.no_grad():
        advantage = backup(q_next, beta, options, rewards, terminal) - chosen(
            q, options
        )
        gap = chosen(q_next, options) - q_next.amax(1) + MARGIN
    logp = (
        logits.gather(1, options[:, None, None].expand(-1, 1, logits.size(-1)))
        .squeeze(1)
        .log_softmax(1)
    )
    entropy = -(logp.exp() * logp).sum(1)
    policy = -advantage * chosen(logp, actions) - ENTROPY * entropy
    termination = chosen(beta, options) * gap.masked_fill(terminal, 0)
    return ((policy + termination) * valid).sum() / valid.sum()


def critic_loss(net, target, sample):
    """Replay updates only the encoder and Q head. Freeze both arrival estimates."""
    frames, options, rewards, terminal = sample
    q, _, _ = net(frames[:, :-1])
    with torch.no_grad():
        q_next, _, beta_next = target(frames[:, 1:])
        y = backup(q_next, beta_next, options, rewards, terminal)
    return 0.5 * (chosen(q, options) - y).square().mean()


@torch.no_grad()
def decide(output, previous, epsilon, rng):
    q, logits, beta = output
    options, starts = select(q.cpu(), beta.cpu(), previous, epsilon, rng)
    probs = logits.cpu().softmax(-1)
    cdf = probs[torch.arange(len(options)), options].cumsum(1)
    actions = (cdf[:, :-1] <= torch.rand((len(options), 1), generator=rng)).sum(1)
    return options, starts, actions, probs


def train(env, net, seed, steps, device, *, checkpoint=None):
    """One online actor batch and one uniform critic minibatch per optimizer step."""
    replay = Replay(seed)
    target = deepcopy(net).requires_grad_(False)
    optimizer = torch.optim.RMSprop(net.parameters(), lr=RATE, alpha=0.95, eps=0.01)
    rng = torch.Generator().manual_seed(100_000 + seed)
    obs, _ = env.reset(seed=10_000 + seed * env.num_envs)
    previous = torch.full((env.num_envs,), -1)
    resetting = np.zeros(env.num_envs, dtype=bool)
    curve = []
    seen = updates = episodes = points = skipped = 0
    while seen < steps:
        valid = ~resetting
        # NEXT_STEP returns a reset observation with no transition for that slot.
        skipped += int(resetting.sum())
        # Mask surplus slots from the last batch to hit the transition budget.
        valid[np.flatnonzero(valid)[steps - seen :]] = False
        current = net(torch.as_tensor(obs, device=device))
        options, _, actions, _ = decide(current, previous, TRAIN_EPS, rng)
        nxt, score, end, cut, _ = env.step(actions.numpy())
        if valid.any():
            rewards = np.sign(score).astype(np.float32)
            replay.add(obs, nxt, options.numpy(), rewards, end, valid)
            arrival = net(torch.as_tensor(nxt, device=device))
            inputs = (options, actions, rewards, end, valid)
            loss = actor_loss(
                current, arrival, *(torch.as_tensor(x, device=device) for x in inputs)
            )
            loss = loss + critic_loss(net, target, replay.sample(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            if updates % SYNC == 0:
                target.load_state_dict(net.state_dict())
            seen += int(valid.sum())
            points += int(score[valid].sum())
            episodes += int(((end | cut) & valid).sum())
            if seen * 8 >= (len(curve) + 1) * steps or seen == steps:
                curve.append(
                    dict(
                        steps=seen,
                        updates=updates,
                        points=points,
                        completed_episodes=episodes,
                        skipped_resets=skipped,
                    )
                )
                if checkpoint is not None:
                    checkpoint(net, seen)
        obs = nxt
        previous = options
        resetting = end | cut
        # A dummy action during autoreset cannot carry an option into the new game.
        previous[resetting | ~valid] = -1
    return curve


@torch.inference_mode()
def evaluate(env, net, seed, device, cap=TEST_CAP, *, seed_base=1_000_000, probe=None):
    """Follow the first episode in every stream. Never count a reset or a second game."""
    n = env.num_envs
    initial = seed_base + n * seed
    obs, _ = env.reset(seed=initial)
    rng = torch.Generator().manual_seed(2_000_000 + initial)
    previous = torch.full((n,), -1)
    episodes = [
        dict(
            seed=initial + i,
            score=0,
            steps=0,
            launches=0,
            switches=0,
            option_steps=[0] * net.options,
            terminal=False,
            truncated=False,
        )
        for i in range(n)
    ]
    counts = np.zeros((net.options, ACTIONS), dtype=int)
    expected = np.zeros_like(counts, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    for step in range(1, cap + 1):
        output = net(torch.as_tensor(obs, device=device))
        options, starts, actions, probs = decide(output, previous, TEST_EPS, rng)
        obs, score, end, cut, _ = env.step(actions.numpy())
        # Ask every option what it would do at exactly the same visited states.
        distributions = probs.numpy()[active]
        if probe is not None:
            probe(distributions)
        expected += distributions.sum(axis=0, dtype=np.float64)
        for i in np.flatnonzero(active):
            row = episodes[i]
            option = options[i].item()
            row["score"] += int(score[i])
            row["steps"] += 1
            row["launches"] += int(starts[i])
            row["switches"] += int(step > 1 and previous[i].item() != option)
            row["option_steps"][option] += 1
            counts[option, actions[i].item()] += 1
            row["terminal"] = bool(end[i])
            row["truncated"] = bool(cut[i] or (step == cap and not end[i]))
        previous = options
        active &= ~(end | cut)
        if not active.any():
            break
    names = [a.name for a in env.ale.get_action_set()]
    vertical = np.array([int("UP" in a) - int("DOWN" in a) for a in names])
    return dict(
        evaluation=episodes,
        mean_score=mean(row["score"] for row in episodes),
        action_counts=counts.tolist(),
        vertical_bias=(expected @ vertical / counts.sum()).tolist(),
    )


def run(game, options, seed, steps, episodes, device):
    torch.manual_seed(seed)
    net = PixelCritic(options).to(device, memory_format=torch.channels_last)
    with closing(make_env(game, episodes)) as env:
        before = evaluate(env, net.eval(), seed, device)
        names = [a.name for a in env.ale.get_action_set()]
    with closing(make_env(game, STREAMS)) as env:
        curve = train(env, net.train(), seed, steps, device)
    with closing(make_env(game, episodes)) as env:
        after = evaluate(env, net.eval(), seed, device)
    print(game, options, seed, before["mean_score"], after["mean_score"], flush=True)
    return dict(
        game=game,
        method=f"oc{options}",
        options=options,
        seed=seed,
        action_names=names,
        before=before,
        training=curve,
        **after,
    )


def report(runs, steps, episodes, device):
    before, after = summaries(runs)
    return dict(
        packages={k: version(k) for k in ("ale-py", "gymnasium", "numpy", "torch")},
        device=device,
        environment=ENV,
        streams=STREAMS,
        train_steps_per_fit=steps,
        replay_capacity=CAPACITY,
        replay_batch=BATCH,
        target_sync_updates=SYNC,
        gamma=GAMMA,
        learning_rate=RATE,
        entropy_coefficient=ENTROPY,
        margin=MARGIN,
        train_epsilon=TRAIN_EPS,
        test_epsilon=TEST_EPS,
        test_episodes=episodes,
        test_step_cap=TEST_CAP,
        before=before,
        summary=after,
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--games",
        choices=GAMES,
        nargs="+",
        default=[
            "Seaquest",
            "Asterix",
            "MsPacman",
            "Zaxxon",
            "Amidar",
            "Breakout",
            "Hero",
        ],
    )
    parser.add_argument("--options", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=65_536)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=Path("tmp/pixels.json"))
    args = parser.parse_args()
    if min(*args.options, args.seeds, args.episodes, args.steps) <= 0:
        parser.error("counts must be positive")
    if len(set(args.games)) != len(args.games) or len(set(args.options)) != len(
        args.options
    ):
        parser.error("provide each game and option count only once")
    torch.set_num_threads(1)
    runs = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for game, seed, options in product(args.games, range(args.seeds), args.options):
        runs.append(run(game, options, seed, args.steps, args.episodes, args.device))
        result = report(runs, args.steps, args.episodes, args.device)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
