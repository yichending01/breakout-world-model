"""The serve chart for the write-up in docs/, drawn as SVG from results the checks have already saved.

    python -m page.charts    # the serve test at every saved checkpoint, above the training loss

It reads the serve_test_<step>.json files that wm.checks.serve_test writes next to each checkpoint, and
the log.csv of the training runs.

Nothing is measured here. The colours are those of page.ball_by_step_chart. The chart is drawn on
white by default (--theme light): the page in docs/ is dark, and its charts sit on it as white cards
because a chart is easier to read that way. It is drawn 800 wide, the width it is shown at, so
the text is the size it says it is.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from page.ball_by_step_chart import THEMES, style

WIDTH = 800
EXTRA_RULES = """
  .chart text { font-size: 13px; } .chart .title { font-size: 17px; } .chart .panel { font-size: 14px; }
  .chart .threshold { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 6 4; }
  .chart .raw { stroke: #e0b354; } .chart .dot.raw { fill: #e0b354; }
  .chart .averaged { stroke: var(--pixel); } .chart .dot.averaged { fill: var(--pixel); }
  .chart .thin { stroke-width: 1.5; }
  .chart .halo { paint-order: stroke; stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }
"""


def head(height: int, label: str, title: str, subtitle: str, left: int, theme: str = "light") -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" class="chart" role="img" aria-label="{label}">',
            f"<style>{style(theme)}{EXTRA_RULES}</style>",
            f'<rect width="{WIDTH}" height="{height}" fill="var(--surface)"/>',
            f'<text x="{left}" y="30" class="title">{title}</text>',
            f'<text x="{left}" y="50">{subtitle}</text>']


def polyline(points) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)


# ---- serve test by checkpoint ----

def read_serve(folder: str | Path) -> list[tuple[int, float]]:
    """(update, share of trials served) for every serve_test_<step>.json in a run's folder, in order. Files for a non-default feedback are left out."""
    points = []
    for path in sorted(Path(folder).glob("serve_test_*.json")):
        if path.stem.count("_") != 2:  # serve_test_0500000_straight.json and the like
            continue
        result = json.loads(path.read_text())
        points.append((int(result["step"]), float(result["served"])))
    return sorted(points)


def read_loss(folder: str | Path, every: int = 2000) -> list[tuple[int, float]]:
    """The training loss from a run's log.csv, as the median of each stretch of `every` updates."""
    with open(Path(folder) / "log.csv", newline="") as handle:
        rows = [(int(row["step"]), float(row["loss"])) for row in csv.DictReader(handle)]
    points = []
    for first in range(rows[0][0] - rows[0][0] % every, rows[-1][0] + 1, every):
        stretch = sorted(loss for step, loss in rows if first < step <= first + every)
        if stretch:
            points.append((first + every, stretch[len(stretch) // 2]))
    return points


# (update, text anchor, dx, dy) for the checkpoints named beside their dots.
SERVE_LABELS = ((50_000, "start", 8, 4), (60_000, "start", 6, 16), (250_000, "end", -10, 4))


def serve_svg(raw: list[tuple[int, float]], averaged: list[tuple[int, float]], loss: list[tuple[int, float]], trials: int, labels=SERVE_LABELS, theme: str = "light") -> str:
    """Two panels over the same updates: the serve test at each checkpoint, and the training loss on a log scale."""
    height, left, plot_w = 520, 66, 700
    top_a, h_a, top_b, h_b = 118, 190, 360, 100
    last = max(step for step, _ in raw + averaged + loss)
    x_of = lambda step: left + step / last * plot_w
    y_a = lambda share: top_a + h_a - share * h_a
    low, high = math.floor(math.log10(min(v for _, v in loss))), math.ceil(math.log10(max(v for _, v in loss)))
    y_b = lambda value: top_b + h_b - (math.log10(value) - low) / (high - low) * h_b
    switch = (raw[-1][0] + averaged[0][0]) / 2 if averaged else None

    out = head(height, "The serve test at every saved checkpoint, above the training loss",
               "A rare action flips between checkpoints while the loss falls smoothly",
               f"Empty screen, press fire: share of {trials} trials on training clips in which a ball is served.", left, theme)
    x = left
    for key, label in (("raw", "Weights as trained"), ("averaged", "Running average of the weights")):
        out.append(f'<line x1="{x}" y1="74" x2="{x + 22}" y2="74" class="line {key}"/><text x="{x + 28}" y="78">{label}</text>')
        x += 52 + 7.4 * len(label)

    out.append(f'<text x="{left}" y="{top_a - 12}" class="panel">Fire serves a ball</text>')
    for share in (0, 0.25, 0.5, 0.75, 1):
        y = y_a(share)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" class="{"axis" if share == 0 else "grid"}"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{share * 100:.0f}%</text>')
    out.append(f'<text x="{left}" y="{top_b - 12}" class="panel">Training loss</text>')
    for power in range(low, high + 1):
        y = y_b(10.0**power)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" class="{"axis" if power == low else "grid"}"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{10.0**power:.{max(0, -power)}f}</text>')
    for step in range(0, last + 1, 100_000):
        x = x_of(step)
        out.append(f'<line x1="{x:.1f}" y1="{top_b + h_b}" x2="{x:.1f}" y2="{top_b + h_b + 4}" class="axis"/>')
        out.append(f'<text x="{x:.1f}" y="{top_b + h_b + 18}" text-anchor="middle">{step:,}</text>')
    if switch is not None:
        x = x_of(switch)
        out.append(f'<line x1="{x:.1f}" y1="{top_a - 4}" x2="{x:.1f}" y2="{top_b + h_b}" class="threshold"/>')
        out.append(f'<text x="{x + 6:.1f}" y="{top_a + h_a - 8}" class="value">averaging switched on</text>')

    for key, points in (("raw", raw), ("averaged", averaged)):
        if not points:
            continue
        out.append(f'<path d="{polyline((x_of(s), y_a(v)) for s, v in points)}" class="line thin {key}"/>')
        out += [f'<circle cx="{x_of(s):.1f}" cy="{y_a(v):.1f}" r="3.5" class="dot {key}"/>' for s, v in points]
    # Name the checkpoints the page's text quotes: the label sits beside its dot, on the side given, with a halo
    # of the card's colour so a line passing behind it does not cut through the text.
    by_step = dict(raw)
    for step, anchor, dx, dy in labels:
        if step in by_step:
            out.append(f'<text x="{x_of(step) + dx:.1f}" y="{y_a(by_step[step]) + dy:.1f}" text-anchor="{anchor}" class="value halo">{by_step[step] * 100:.0f}% at {step:,}</text>')
    out.append(f'<path d="{polyline((x_of(s), y_b(v)) for s, v in loss)}" class="line thin real"/>')
    out.append(f'<text x="{left}" y="{height - 14}">Training updates. One dot for each saved checkpoint. Loss: the median of each 2,000 updates, log scale.</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="checkpoints/pixel_v1", help="the run saved before weight averaging")
    parser.add_argument("--averaged", default="checkpoints/pixel_v2", help="its continuation, tested with the averaged weights")
    parser.add_argument("--theme", choices=[t for t in THEMES if t != "auto"], default="light", help="white or dark card; the page shows white ones")
    parser.add_argument("--out", default="docs/media/serve_by_checkpoint.svg")
    args = parser.parse_args()

    raw, averaged = read_serve(args.raw), read_serve(args.averaged)
    trials = json.loads(next(Path(args.raw).glob("serve_test_*.json")).read_text())["windows"]
    out = Path(args.out)
    out.write_text(serve_svg(raw, averaged, read_loss(args.raw) + read_loss(args.averaged), trials, theme=args.theme))
    print(f"  weights as trained: {len(raw)} checkpoints, served {min(v for _, v in raw) * 100:.1f}% to {max(v for _, v in raw) * 100:.1f}%")
    print(f"  averaged weights:   {len(averaged)} checkpoints, served {min(v for _, v in averaged) * 100:.1f}% to {max(v for _, v in averaged) * 100:.1f}%")
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
