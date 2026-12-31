"""Render the six per-goal maps from aggregate trial records as a static SVG."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .room_check import SOURCES
from .rooms import CELLS, ROOM

COLORS = ("292540", "524582", "8169ba", "87acd4", "88ddc2", "d8f5c2")
PANELS = (
    ("west", "West doorway", "room-west"),
    ("fresh", "No pretraining", "room-fresh"),
    ("east", "East doorway", "room-check"),
)
METRICS = (("full", "All eight skills"), ("adaptive", "Selected set"))


def color(value):
    if not 0 <= value <= 1:
        raise ValueError("probability outside the color scale")
    position = value * (len(COLORS) - 1)
    index = min(int(position), len(COLORS) - 2)
    t = position - index
    a, b = [bytes.fromhex(code) for code in COLORS[index : index + 2]]
    return (
        "#" + bytes(round(x * (1 - t) + y * t) for x, y in zip(a, b, strict=True)).hex()
    )


def figure(folder):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 790" width="960" height="790" font-family="system-ui, sans-serif" fill="#f4f4ff">',
        "<title>How the old goal affects the next one</title>",
        "<desc>Each square is a destination. The two rooms next to the previous goal have higher completion rates. With no pretraining the contrast largely disappears.</desc>",
        '<rect width="960" height="790" rx="16" fill="#0d0e16"/>',
    ]

    def text(x, y, label, size=18, shade="#f4f4ff", weight=500, anchor="middle"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{shade}" font-weight="{weight}" font-size="{size}">{label}</text>'
        )

    text(
        36,
        44,
        "How often did the actor reach the new goal?",
        27,
        weight=660,
        anchor="start",
    )
    text(
        36,
        77,
        "Each square is a destination. Color gives the chance of finishing in 100 moves.",
        18,
        "#c5c6d7",
        anchor="start",
    )
    # Centers are spaced by 300. Each map contains 11 rows of pitch 20.
    for row, (metric, label) in enumerate(METRICS):
        y0 = 169 + 280 * row
        text(36, y0 - 18, label, 19, "#c5c6d7", 620, "start")
        out.append(f'<path d="M193 {y0 - 24}H922" stroke="#333548"/>')
        for col, (key, title, stem) in enumerate(PANELS):
            x0 = 70 + 300 * col
            if not row:
                text(x0 + 109, 121, title, 21, weight=630)
            entries = json.loads((folder / f"{stem}.json").read_text())
            if entries["source"] != key:
                raise ValueError("unexpected pretraining assignment")
            goals = {}
            for r in entries["runs"]:
                goals.setdefault(tuple(r["target"]), []).append(r[metric])
            for i, (x, y) in enumerate(CELLS):
                u, v = x0 + x * 20, y0 + y * 20
                if ROOM[i] < 0:
                    fill = "#ffcd78" if i == SOURCES[key] else "#454657"
                    out.append(
                        f'<circle cx="{u + 9}" cy="{v + 9}" r="{7 if i == SOURCES[key] else 3}" fill="{fill}"/>'
                    )
                else:
                    values = goals[x, y]
                    if len(values) != 4:
                        raise ValueError("expected four fits per goal")
                    p = mean(values)
                    out.append(
                        f'<rect x="{u}" y="{v}" width="18" height="18" rx="3" fill="{color(p)}"><title>({x}, {y}) · {p:.2%}</title></rect>'
                    )
    y = 724
    out.append(f'<circle cx="52" cy="{y}" r="8" fill="#ffcd78"/>')
    text(72, y + 6, "Previous goal", 18, "#e4e4ee", 500, "start")
    for i in range(101):
        out.append(
            f'<rect x="{341 + i * 5}" y="{y - 9}" width="5.2" height="18" fill="{color(i / 100)}"/>'
        )
    for i in range(5):
        text(343 + i * 125, 761, f"{i * 25}%", 16, "#c5c6d7")
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("tmp/room-check.svg"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(figure(args.results))
