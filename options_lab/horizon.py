"""Follow the two Seaquest policies through eight times the initial training budget."""

import argparse
from contextlib import closing
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch

from . import pixels

EVALUATION_BASE = 1_500_000
STEPS = 524_288
EPISODES = 16


class DirectionProbe:
    """Ask both options for probabilities on the same observations.

    A positive bias favors up. A negative bias favors down. Total variation
    compares distributions over every primitive action, including fire.
    """

    def __init__(self, actions):
        self.vertical = np.array([int("UP" in a) - int("DOWN" in a) for a in actions])
        self.count = 0
        self.bias = np.zeros(2)
        self.gap = self.tv = self.opposite = 0.0

    def __call__(self, distributions):
        probs = np.asarray(distributions, dtype=np.float64)
        if probs.ndim != 3 or probs.shape[1:] != (2, len(self.vertical)):
            raise ValueError(
                "expected a batch of two policies over the full action set"
            )
        signed = probs @ self.vertical
        self.count += len(signed)
        self.bias += signed.sum(0)
        self.gap += np.abs(signed[:, 0] - signed[:, 1]).sum()
        self.tv += np.abs(probs[:, 0] - probs[:, 1]).sum() * 0.5
        self.opposite += int(((signed.min(1) <= -0.10) & (signed.max(1) >= 0.10)).sum())

    def summary(self):
        if not self.count:
            raise ValueError("no observations")
        return {
            "observations": self.count,
            "vertical_bias": (self.bias / self.count).tolist(),
            "mean_absolute_vertical_gap": float(self.gap / self.count),
            "mean_total_variation": float(self.tv / self.count),
            "opposite_fraction": self.opposite / self.count,
        }


def run(seed, device, steps=STEPS, episodes=EPISODES):
    torch.manual_seed(seed)
    agent = pixels.PixelCritic(2).to(device, memory_format=torch.channels_last)
    records = []

    def snapshot(net, seen):
        with closing(pixels.make_env("Seaquest", episodes)) as test:
            names = [a.name for a in test.ale.get_action_set()]
            probe = DirectionProbe(names)
            metrics = pixels.evaluate(
                test, net.eval(), seed, device, seed_base=EVALUATION_BASE, probe=probe
            )
        net.train()
        stats = probe.summary()
        if not np.allclose(
            stats["vertical_bias"], metrics["vertical_bias"], atol=1e-10, rtol=0
        ):
            raise ValueError("vertical counts disagree")
        row = {"steps": seen, "probe": stats, **metrics}
        records.append(row)
        print(
            f"seed {seed} at {seen} moves: score={metrics['mean_score']:.3f}, "
            f"bias={np.round(stats['vertical_bias'], 4)}, TV={stats['mean_total_variation']:.4f}",
            flush=True,
        )

    snapshot(agent, 0)
    with closing(pixels.make_env("Seaquest", pixels.STREAMS)) as env:
        curve = pixels.train(env, agent, seed, steps, device, checkpoint=snapshot)
    return {"seed": seed, "training": curve, "checkpoints": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--out", type=Path, default=Path("tmp/horizon.json"))
    args = parser.parse_args()
    if args.steps < pixels.STREAMS * 8 or args.seeds < 1 or args.episodes < 1:
        parser.error("need positive counts and at least eight full batches of training")
    torch.set_num_threads(1)
    report = {
        "environment": pixels.ENV,
        "game": "Seaquest",
        "options": 2,
        "device": args.device,
        "train_steps_per_fit": args.steps,
        "test_episodes": args.episodes,
        "evaluation_seed_base": EVALUATION_BASE,
        "packages": {k: version(k) for k in ("ale-py", "gymnasium", "torch", "numpy")},
        "runs": [],
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for seed in range(args.seeds):
        report["runs"].append(run(seed, args.device, args.steps, args.episodes))
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
