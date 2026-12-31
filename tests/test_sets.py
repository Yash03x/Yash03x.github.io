"""Check restricted actors without storing observations or emulator state."""

import json
from pathlib import Path

import pytest

pytest.importorskip("ale_py")
pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

arcade = pytest.importorskip("options_lab.arcade")
sets = pytest.importorskip("options_lab.sets")

ROOT = Path(__file__).resolve().parents[1]


def test_remapping_applies_to_all_heads():
    model = arcade.OptionCritic(9, 8)
    view = sets.RestrictedActor(model, [7, 1, 4])
    ram = torch.arange(128).repeat(3, 1)
    q, pi, beta = model(ram)
    v, p, b = view(ram)
    torch.testing.assert_close(v, q[:, [1, 4, 7]])
    torch.testing.assert_close(p, pi[:, [1, 4, 7]])
    torch.testing.assert_close(b, beta[:, [1, 4, 7]])
    for ids in [[], [-1], [8], [1, 1], [1.0], [True]]:
        with pytest.raises(ValueError):
            sets.RestrictedActor(model, ids)


def test_usage_handles_unused_options():
    r = sets.exposure([{"steps": 10, "option_steps": [0, 5, 5, 0]}])
    assert r["main"] == 1 and r["effective"] == pytest.approx(2)
    with pytest.raises(ValueError):
        sets.exposure([{"steps": 2, "option_steps": [0, 3, 0]}])


def test_release_weights_and_summaries():
    data = json.loads((ROOT / "results/sets.json").read_text())
    raw = json.loads((ROOT / "results/arcade.json").read_text())
    fitted = {(r["game"], r["seed"]): r for r in raw["runs"] if r["method"] == "oc"}
    assert len(data["runs"]) == len(fitted) == 21
    assert data["summary"] == sets.summarize(data["runs"])
    for r in data["runs"]:
        game, seed = r["game"], r["seed"]
        fit = fitted[(game, seed)]
        expected = sets.exposure(fit["evaluation"])
        assert r["calibration"]["usage"] == expected["usage"]
        assert r["calibration"]["effective"] == pytest.approx(expected["effective"])
        assert r["calibration"]["main"] == expected["main"]
        assert all(len(scores) == 8 for scores in r["scores"].values())
        if seed == 0:
            agent = arcade.load_weights(
                ROOT / f"assets/{game}-oc-0.npz", fit["actions"], 8
            )
            q, policy, beta = agent(torch.zeros((1, 128)))
            assert q.shape == beta.shape == (1, 8)
            assert policy.shape == (1, 8, fit["actions"])
            assert torch.isfinite(q).all()
