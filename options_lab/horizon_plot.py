"""Plot all three Seaquest trajectories as SVG with no graphics dependencies."""

import argparse
import json
from math import ceil
from pathlib import Path

from .horizon_report import summarize

COLORS = ("#c1abff", "#ffcd80", "#66dfc7")
DASHES = ("none", "9 4", "3 4")
PANELS = (
    ("score", "Mean game score", 1, 40, ""),
    ("actions_per_launch", "Moves per option launch", 1, 20, ""),
    ("total_variation", "Action distributions · total variation", 100, 4, "%"),
    ("vertical_gap", "Up vs. down · mean absolute gap", 100, 4, " pp"),
)


def figure(report):
    runs = report["runs"]
    if not 1 <= len(runs) <= len(COLORS):
        raise ValueError("need one to three fits")
    limit = report["train_steps_per_fit"]
    if type(limit) is not int or limit <= 0:
        raise ValueError("invalid horizon")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 694" width="960" height="694" font-family="system-ui, sans-serif">',
        "<title>Two Seaquest policies during training</title>",
        "<desc>Separate curves for each training seed. The first row tracks score and duration. The second compares option distributions on the same observations. The accompanying table lists checkpoint medians.</desc>",
        '<rect width="960" height="694" rx="18" fill="#0d0e16"/>',
    ]

    def label(x, y, value, size=16, fill="#bfc2d6", anchor="start", weight=500):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{fill}">{value}</text>'
        )

    label(35, 48, "Two options in Seaquest", 27, "#f5f5ff", weight=680)
    label(
        35,
        80,
        "Horizontal axis shows training moves. Each point uses the same evaluation seeds within a fit.",
        17,
    )
    records = []
    for i, run in enumerate(runs):
        seed = int(run["seed"])
        points = [(int(c["steps"]), summarize(c)) for c in run["checkpoints"]]
        if points[0][0] != 0 or points[-1][0] != limit:
            raise ValueError("incomplete trajectory")
        records.append(points)
        x = 614 + 112 * i
        lines.append(
            f'<path d="M{x} 41h21" stroke="{COLORS[i]}" stroke-dasharray="{DASHES[i]}" stroke-width="4"/>'
        )
        label(x + 29, 47, f"Seed {seed}", 17, COLORS[i], weight=600)

    for panel, (key, title, scale, quantum, unit) in enumerate(PANELS):
        x0 = 88 + 465 * (panel % 2)
        y0 = 300 + 268 * (panel // 2)
        width, height = 350, 147
        label(x0 - 53, y0 - 178, title, 20, "#f5f5ff", weight=630)
        highest = max(row[key] * scale for fit in records for _, row in fit)
        ceiling = max(1, ceil(highest / quantum)) * quantum
        for j in range(5):
            y = y0 - height * j / 4
            lines.append(
                f'<path d="M{x0} {y}h{width}" stroke="#34364c" stroke-width="1"/>'
            )
            label(x0 - 11, y + 5, f"{ceiling * j / 4:g}{unit}", anchor="end")
        for j in range(3):
            label(x0 + width * j // 2, y0 + 29, f"{limit * j // 2:,}", anchor="middle")
        for color, style, fit in zip(COLORS, DASHES, records):
            xy = [
                (x0 + width * count / limit, y0 - height * row[key] * scale / ceiling)
                for count, row in fit
            ]
            path = "M" + " L".join(f"{x:.3f} {y:.3f}" for x, y in xy)
            lines.append(
                f'<path d="{path}" stroke="{color}" stroke-dasharray="{style}" fill="none" stroke-linejoin="round" stroke-width="2.75"/>'
            )
            for x, y in xy:
                lines.append(
                    f'<circle cx="{x:.3f}" cy="{y:.3f}" r="4.25" fill="{color}" stroke="#0d0e16" stroke-width="1.4"/>'
                )
    lines.append('<path d="M35 629H925" stroke="#34364c" stroke-width="1"/>')
    label(
        35,
        666,
        "Both options saw each observation. The vertical gap compares their directional preferences in percentage points.",
        15,
    )
    return "\n".join(lines + ["</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=Path, nargs="?", default=Path("results/horizon.json")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/horizon.svg"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(figure(json.loads(args.file.read_text())))
