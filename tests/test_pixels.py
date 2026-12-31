"""Optional ALE checks, including tensor-level tests on synthetic transitions."""

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ale_py")
pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from options_lab import pixels as px  # noqa: E402


@pytest.mark.parametrize("game", ["Seaquest", "Asterix"])
def test_ale_stacks_and_encoder(game):
    with closing(px.make_env(game, 2)) as env:
        obs, _ = env.reset(seed=3)
        nxt, _, _, _, info = env.step(np.array([0, 1]))
        assert env.single_action_space.n == 18
        assert obs.shape == (2, 4, 84, 84) and obs.dtype == np.uint8
        assert info["env_id"].tolist() == [0, 1]
        assert np.array_equal(nxt[:, :3], obs[:, 1:])
    net = px.PixelCritic(8)
    state = torch.from_numpy(obs)
    assert net.encoder(state.float()).shape == (2, 512)
    conv = [layer for layer in net.encoder if isinstance(layer, torch.nn.Conv2d)]
    assert [
        (layer.out_channels, layer.kernel_size[0], layer.stride[0]) for layer in conv
    ] == [
        (32, 8, 4),
        (64, 4, 2),
        (64, 3, 1),
    ]
    q, pi, beta = net(state)
    assert q.shape == beta.shape == (2, 8)
    assert pi.shape == (2, 8, 18)
    assert torch.all((beta > 0) & (beta < 1))


def test_replay_excludes_reset_slots_and_wraps_without_splicing_streams():
    replay = px.Replay(7, capacity=3)
    frames = np.arange(30, dtype=np.uint8).reshape(6, 5, 1, 1)
    ids = np.arange(6)
    for rows in (slice(3), slice(3, 6)):
        batch = frames[rows]
        selected = ids[rows]
        replay.add(
            batch[:, :-1],
            batch[:, 1:],
            selected,
            -selected,
            selected % 2,
            selected != 4,
        )
    assert replay.size == 3 and replay.cursor == 2
    assert replay.options.tolist() == [3, 5, 2]
    stacks, options, rewards, terminal = replay.sample("cpu")
    assert (rewards == -options).all()
    assert (terminal == (options % 2 == 1)).all()
    torch.testing.assert_close(
        stacks[:, :, 0, 0], torch.from_numpy(frames[options.numpy(), :, 0, 0])
    )


def test_backup_uses_old_option_and_only_true_terminals_zero_the_bootstrap():
    q = torch.tensor([[3.0, 7.0]] * 4, requires_grad=True)
    beta = torch.tensor(
        [[0.0, 1.0], [0.25, 1.0], [1.0, 0.0], [1.0, 1.0]], requires_grad=True
    )
    target = px.backup(
        q,
        beta,
        torch.zeros(4, dtype=torch.long),
        torch.ones(4),
        torch.tensor([False, False, False, True]),
    )
    assert not target.requires_grad
    torch.testing.assert_close(
        target, 1 + px.GAMMA * torch.tensor([3.0, 4.0, 7.0, 0.0])
    )


@pytest.mark.parametrize(
    "terminal,best", [(True, False), (False, False), (False, True)]
)
def test_actor_gradient_signs_baseline_and_reset_mask(terminal, best):
    q = torch.tensor([[0.5, 1.0]] * 2, requires_grad=True)
    q_next = torch.tensor([[0.2, 0.1 if best else 0.8]] * 2, requires_grad=True)
    logits = torch.zeros(2, 2, 18, requires_grad=True)
    stops = torch.zeros(2, 2, requires_grad=True)
    actor = px.actor_loss(
        (q, logits, None),
        (q_next, None, stops.sigmoid()),
        torch.tensor([0, 0]),
        torch.tensor([1, 1]),
        torch.ones(2),
        torch.tensor([terminal, False]),
        torch.tensor([True, False]),
    )
    actor.backward()
    delta = 0.5 if terminal else 0.5 + px.GAMMA * (0.2 if best else 0.5)
    grad = torch.zeros_like(logits)
    grad[0, 0] = delta / 18
    grad[0, 0, 1] -= delta
    torch.testing.assert_close(logits.grad, grad)
    stop = 0 if terminal else (px.MARGIN + (0 if best else -0.6)) / 4
    assert stops.grad.flatten().tolist() == pytest.approx([stop, 0, 0, 0])
    assert q.grad is q_next.grad is None


def test_entropy_alone_discourages_an_action_spike():
    logits = torch.zeros(1, 2, 18)
    logits[0, 0, 0] = 2
    logits.requires_grad_()
    q = torch.zeros(1, 2)
    ids = torch.zeros(1, dtype=torch.long)
    valid = torch.ones(1, dtype=torch.bool)
    loss = px.actor_loss(
        (q, logits, None), (q, None, q), ids, ids, torch.zeros(1), valid, valid
    )
    loss.backward()
    assert logits.grad[0, 0, 0] > 0
    assert (logits.grad[0, 0, 1:] < 0).all()
    assert not logits.grad[0, 1].any()


def test_only_critic_learns_from_replay_with_lagged_successor():
    # Each synthetic frame contains one integer. Frame one starts the arrival.
    frames = torch.arange(5).view(1, 5, 1, 1)
    live = torch.tensor([[1.0, 2.0]], requires_grad=True)
    lag = torch.tensor([[3.0, 7.0]], requires_grad=True)

    def online(s):
        assert s.flatten().tolist() == [0, 1, 2, 3]
        return live, None, None

    def target(s):
        assert s.flatten().tolist() == [1, 2, 3, 4]
        return lag, None, torch.tensor([[0.25, 1.0]])

    sample = frames, torch.tensor([0]), torch.tensor([1.0]), torch.tensor([False])
    loss = px.critic_loss(online, target, sample)
    loss.backward()
    assert live.grad[0].tolist() == pytest.approx([-4 * px.GAMMA, 0])
    assert lag.grad is None


class ThreeStreams:
    """A terminal at t=1, a time limit at t=2 and a continuing stream."""

    num_envs = 3
    ale = SimpleNamespace(
        get_action_set=lambda: [
            SimpleNamespace(name=a) for a in ["UP", "DOWN"] + ["other"] * 16
        ]
    )

    def reset(self, *, seed):
        self.t = 0
        self.frames = np.zeros((3, 4, 84, 84), dtype=np.uint8)
        return self.frames, {}

    def step(self, actions):
        self.t += 1
        end = np.array([self.t == 1, False, False])
        cut = np.array([False, self.t == 2, False])
        return self.frames, np.array([1, 2, 3]), end, cut, {}


def test_eval_counts_each_first_episode_once_and_compares_options_on_same_states(
    monkeypatch,
):
    def net(s):
        q = torch.tensor([[1.0, 0.0]] * 3)
        logits = torch.zeros(3, 2, 18)
        logits[:, 0, 0] = logits[:, 1, 1] = 100
        return q, logits, torch.zeros_like(q)

    net.options = 2
    monkeypatch.setattr(px, "TEST_EPS", 0)
    result = px.evaluate(ThreeStreams(), net, 0, "cpu", cap=3)
    rows = result["evaluation"]
    assert [r["score"] for r in rows] == [1, 4, 9]
    assert [r["terminal"] for r in rows] == [True, False, False]
    assert [r["truncated"] for r in rows] == [False, True, True]
    assert result["action_counts"][0][0] == 6
    assert result["vertical_bias"] == pytest.approx([1, -1])
    assert result["mean_score"] == pytest.approx(14 / 3)


def test_training_skips_autoresets_relaunches_and_syncs_target(monkeypatch):
    net = px.PixelCritic(2)
    previous = []
    synced = []
    masks = []
    original_loss = px.actor_loss
    decide = px.decide
    load = px.PixelCritic.load_state_dict

    def record_decisions(output, old, epsilon, rng):
        previous.append(old.tolist())
        return decide(output, old, epsilon, rng)

    def record_actor(current, arrival, options, actions, rewards, terminal, valid):
        assert rewards.tolist() == [1, 1, 1]
        masks.append((terminal.tolist(), valid.tolist()))
        return original_loss(
            current, arrival, options, actions, rewards, terminal, valid
        )

    def record_sync(target, params):
        assert target is not net and all(
            not p.requires_grad for p in target.parameters()
        )
        synced.append(len(previous))
        return load(target, params)

    monkeypatch.setattr(px, "actor_loss", record_actor)
    monkeypatch.setattr(px, "SYNC", 2)
    monkeypatch.setattr(px, "decide", record_decisions)
    monkeypatch.setattr(px.PixelCritic, "load_state_dict", record_sync)
    curve = px.train(ThreeStreams(), net, 0, 6, "cpu")
    assert previous[0] == [-1] * 3
    assert previous[2][0] == -1
    assert synced == [2]
    # A time limit bootstraps, and the surplus final slot is discarded.
    assert masks == [
        ([True, False, False], [True, True, True]),
        ([False, False, False], [False, True, True]),
        ([False, False, False], [True, False, False]),
    ]
    assert curve[-1] == dict(
        steps=6, updates=3, points=12, completed_episodes=2, skipped_resets=2
    )
