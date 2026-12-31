from contextlib import closing

import numpy as np
import pytest

pytest.importorskip("ale_py")
pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from options_lab import pixels as px  # noqa: E402
from options_lab.horizon import DirectionProbe, EVALUATION_BASE  # noqa: E402


def test_same_state_measure_catches_cancellation_and_opposite_preferences():
    probe = DirectionProbe(["UP", "DOWNFIRE", "NOOP"])
    with pytest.raises(ValueError):
        probe.summary()
    with pytest.raises(ValueError):
        probe(np.zeros((1, 1, 3)))
    states = np.array(
        [[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0]], [[0, 0, 1], [0, 0, 1]]]
    )
    probe(states[:1])
    probe(states[1:])
    stats = probe.summary()
    assert stats["observations"] == 3
    assert stats["vertical_bias"] == [0, 0]
    assert stats["mean_absolute_vertical_gap"] == pytest.approx(4 / 3)
    assert stats["opposite_fraction"] == pytest.approx(2 / 3)
    assert stats["mean_total_variation"] == pytest.approx(2 / 3)


def test_different_actions_can_have_the_same_direction():
    probe = DirectionProbe(["DOWNLEFT", "DOWN", "UPRIGHTFIRE"])
    probe(np.array([[[1, 0, 0], [0, 1, 0]]]))
    result = probe.summary()
    assert result["vertical_bias"] == [-1, -1]
    assert result["mean_absolute_vertical_gap"] == result["opposite_fraction"] == 0
    assert result["mean_total_variation"] == 1


def test_validation_streams_leave_training_unchanged(monkeypatch):
    # Exercise actual ALE transitions and a separate policy stream in the callback.
    monkeypatch.setattr(px, "STREAMS", 4)
    original = px.Replay
    monkeypatch.setattr(px, "Replay", lambda seed: original(seed, capacity=128))
    callbacks = []

    def snapshot(net, seen):
        with closing(px.make_env("Seaquest", 2)) as test:
            probe = DirectionProbe([a.name for a in test.ale.get_action_set()])
            result = px.evaluate(
                test,
                net.eval(),
                17,
                "cpu",
                cap=4,
                seed_base=EVALUATION_BASE,
                probe=probe,
            )
            assert result["evaluation"][0]["seed"] == EVALUATION_BASE + 34
            assert probe.summary()["observations"] == 8
        net.train()
        callbacks.append(seen)

    def fit(hook):
        torch.manual_seed(17)
        net = px.PixelCritic(2)
        with closing(px.make_env("Seaquest", 4)) as env:
            curve = px.train(env, net, 17, 32, "cpu", checkpoint=hook)
        return net.state_dict(), curve

    a, curve = fit(None)
    b, checked = fit(snapshot)
    assert callbacks == list(range(4, 33, 4))
    assert curve == checked
    for name, tensor in a.items():
        torch.testing.assert_close(tensor, b[name], atol=0, rtol=0)
