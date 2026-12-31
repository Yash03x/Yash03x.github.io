"""Optional training checks. Frozen result checks need only standard Python."""

import numpy as np
import pytest

pytest.importorskip("ale_py")
pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from options_lab import arcade as ale  # noqa: E402


def test_arrival_can_continue_stop_reselect_or_reset():
    q = torch.tensor([[0.0, 1.0]] * 4)
    beta = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    previous = torch.tensor([0, 0, 1, -1])
    chosen, launched = ale.select(q, beta, previous, 0.0, torch.Generator())
    assert chosen.tolist() == [0, 1, 1, 1]
    assert launched.tolist() == [False, True, True, True]


def test_rollout_cuts_and_terminal_do_not_leak_after_reset():
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0], [9.0, 9.0]])
    end = torch.tensor([[False, False], [True, False], [False, False]])
    cut = end.flip(1)
    arrival = torch.tensor([[30.0, 30.0], [40.0, 40.0], [50.0, 50.0]])
    G = ale.returns(rewards, end, cut, arrival)
    gamma = ale.GAMMA
    assert G[2].tolist() == pytest.approx([9 + gamma * 50] * 2)
    assert G[1].tolist() == pytest.approx([2, 2 + gamma * 40])
    assert torch.allclose(G[0], 1 + gamma * G[1])


@pytest.mark.parametrize(
    "terminal, margin", [(True, 0.01), (False, 0.01), (False, 1.0)]
)
@pytest.mark.parametrize("cost", [False, True])
def test_semigradients_of_all_three_heads(terminal, margin, cost):
    # Two states, two options and two actions. Only option 0 took action 1.
    q = torch.tensor([[0.4, 0.8], [0.2, 1.0]], requires_grad=True)
    pi = torch.zeros(2, 2, 2, requires_grad=True)
    stop = torch.zeros(2, 2, requires_grad=True)

    def net(s):
        return q[s], pi[s], stop[s].sigmoid()

    now = torch.tensor([[0]])
    nxt = torch.tensor([[1]])
    objective = ale.loss(
        net,
        now,
        nxt,
        now,
        nxt,
        torch.ones(1, 1),
        torch.tensor([[terminal]]),
        torch.tensor([[False]]),
        margin,
        cost=cost,
    )
    objective.backward()
    # The selector usually picks option 1. With probability epsilon it samples
    # uniformly. The old option ends on arrival with probability 1/2.
    choose = (1 - ale.TRAIN_EPS) + ale.TRAIN_EPS * 0.6
    target = 1 if terminal else 1 + ale.GAMMA * (0.2 + choose) / 2
    if cost and not terminal:
        target -= ale.GAMMA * margin / 2
    delta = target - 0.4
    stop_grad = 0 if terminal else (0.2 - choose + margin) / 4
    assert q.grad.flatten().tolist() == pytest.approx([-delta, 0, 0, 0])
    assert pi.grad.flatten().tolist() == pytest.approx(
        [delta / 2, -delta / 2] + [0] * 6
    )
    assert stop.grad.flatten().tolist() == pytest.approx([0, 0, stop_grad, 0])


@pytest.mark.parametrize("game", ale.GAMES)
def test_ale_uses_ram_without_rendering(game):
    with ale.make_env(game) as env:
        state, _ = env.reset(seed=7)
        assert state.shape == (128,) and state.dtype == np.uint8
        assert env.render_mode is None
        assert env.step(0)[0].shape == state.shape


def test_small_fit_reloads_for_the_same_evaluation(tmp_path):
    result = ale.run("Breakout", "oc", 5, 256, 1, save_weights=tmp_path)
    assert result["training"][-1]["steps"] == 256
    net = ale.load_weights(tmp_path / "Breakout-oc-5.npz", result["actions"], 8)
    forced = result["reselect"][0]
    assert forced["launches"] == forced["steps"]
    assert forced["seed"] == result["evaluation"][0]["seed"]
    with ale.make_env("Breakout") as env:
        assert ale.evaluate(env, net.eval(), 5, 1) == result["evaluation"]
        capped = ale.evaluate(env, net, 5, 1, cap=1)[0]
        assert capped["steps"] == capped["launches"] == 1
        assert capped["truncated"] and not capped["terminal"]
