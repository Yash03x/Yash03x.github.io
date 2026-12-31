"""Export deterministic denoising trajectories from the CS726 project.

Pass the path to a local checkout of Yash03x/3d-point-cloud-diffusion. See the README for the
source revision and dependencies. This script is only needed to rebuild the data.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

POINTS = 2048
STEPS = 100
SCALE = 4096
SEED = 1618
MODELS = {"helix": "best_helix", "sine": "best_3d_sin_5_5"}
ASSETS = Path(__file__).resolve().parents[1] / "assets"


def export(project):
    sys.path.insert(0, str(project))
    from model import LitDiffusionModel

    torch.set_num_threads(2)
    for name, checkpoint in MODELS.items():
        state = torch.load(
            project / "models" / f"{checkpoint}.ckpt",
            map_location="cpu",
            weights_only=True,
        )
        model = LitDiffusionModel(**state["hyper_parameters"])
        model.load_state_dict(state["state_dict"])
        model.eval()
        # Starting both runs from the same noise makes the two views comparable.
        torch.manual_seed(SEED)
        with torch.inference_mode():
            result, intermediate = model.sample(POINTS, return_intermediate=True)
        # The model's intermediate array includes the initial noise but not the result.
        xyz = torch.cat((intermediate, result[None])).numpy()
        assert xyz.shape == (STEPS + 1, POINTS, 3)
        assert np.isfinite(xyz).all() and np.abs(xyz).max() < 7.99
        encoded = np.rint(xyz * SCALE).astype("<i2")
        assert np.max(np.abs(encoded / SCALE - xyz)) <= 0.5 / SCALE
        encoded.tofile(ASSETS / f"{name}.bin")
        encoded[-1].tofile(ASSETS / f"{name}-end.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Local 3d-point-cloud-diffusion directory")
    export(parser.parse_args().project.resolve())
