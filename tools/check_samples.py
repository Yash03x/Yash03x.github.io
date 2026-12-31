"""Check the recorded model outputs and lightweight preview frames using Python 3."""
import math
import struct
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
POINTS = 2048
STEPS = 100
SCALE = 4096
STRIDE = 3 * POINTS * 2


def load(assets, model):
    raw = (assets / f"{model}.bin").read_bytes()
    if len(raw) != STRIDE * (STEPS + 1):
        raise ValueError(f"{model} must contain 101 complete frames")
    if raw[-STRIDE:] != (assets / f"{model}-end.bin").read_bytes():
        raise ValueError(f"{model} preview does not match frame 100")
    return raw


def radius(data, step):
    frame = data[step * STRIDE:(step + 1) * STRIDE]
    return max(math.hypot(*xyz) for xyz in struct.iter_unpack("<hhh", frame)) / SCALE


def dot_gap(helix, sine, step, number):
    """Match a one-based dot number in both runs, using all three coordinates."""
    if not (0 <= step <= STEPS and 1 <= number <= POINTS):
        raise ValueError("Step or dot number out of range")
    offset = step * STRIDE + (number - 1) * 6
    a, b = (struct.unpack_from("<hhh", run, offset) for run in (helix, sine))
    return math.dist(a, b) / SCALE


def check(assets=ASSETS):
    helix, sine = (load(assets, model) for model in ("helix", "sine"))
    if helix[:STRIDE] != sine[:STRIDE]:
        raise ValueError("The two runs must start with identical points")
    if helix[-STRIDE:] == sine[-STRIDE:]:
        raise ValueError("The final frames must differ")
    print("Step   Helix radius   Sine radius")
    for step in (0, 50, STEPS):
        print(f"{step:>4}   {radius(helix, step):>12.3f}   {radius(sine, step):>11.3f}")
    # Keep the numerical examples in the note in sync with the recordings.
    for number, step, expected in ((1618, 50, "0.741"), (1618, 100, "1.214"), (101, 100, "0.074")):
        actual = f"{dot_gap(helix, sine, step, number):.3f}"
        if actual != expected:
            raise ValueError(f"Update note for dot {number} at step {step}. Expected {expected}, got {actual}")
        print(f"Dot {number:,} at step {step} is {actual} units apart across runs.")
    print("Both previews match the final steps. The starting points match exactly.")


if __name__ == "__main__":
    check()
