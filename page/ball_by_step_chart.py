"""Chart of where the ball is at every step of a rollout, for the pixel model and the latent model.

    python -m wm.checks.ball_survival --checkpoint <pixel checkpoint>  --data data/breakout_heldout --every-step --out checkpoints/ball_by_step/pixel
    python -m wm.checks.ball_survival --checkpoint <latent checkpoint> --data data/breakout_heldout --every-step --out checkpoints/ball_by_step/latent
    python -m page.ball_by_step_chart --pixel checkpoints/ball_by_step/pixel/ball_survival_steps_0500000.json \
        --latent checkpoints/ball_by_step/latent/ball_survival_steps_0500000.json --out checkpoints/ball_by_step/ball_by_step.svg

Three small panels with one shared scale, one per state of wm.checks.ball_survival: the ball is on the real
ball's path, a ball is somewhere else, there is no ball. Each has a line for the pixel model and one
for the latent model; the first panel also shows what the same detector scores on the real game.
The question the chart answers is whether the two models part at once or drift apart.

Written as an SVG and as a CSV with the same numbers. By default the SVG follows the reader's light or
dark setting; --theme dark or --theme light fixes its colours (the page in docs/ is always dark).
"""

import argparse
import csv
import json
from pathlib import Path

from wm.tools.gif import FPS

PANELS = (("on_track", "On the real ball's path"), ("elsewhere", "A ball somewhere else"), ("no_ball", "No ball"))
SERIES = (("pixel", "Pixel model"), ("latent", "Latent model"))
WIDTH, HEIGHT = 800, 400  # the page's column is 808 wide, so the text is read at the size it is written
PANEL_W, PANEL_H, PANEL_GAP = 196, 240, 56
LEFT, TOP = 52, 112

LIGHT = ("--surface: #ffffff; --text: #191919; --text-2: #666666; --grid: #e8e8e8; --axis: #bdbdbd; "
         "--pixel: #257de0; --latent: #f47230; --real: #9a9a9a;")
DARK = ("--surface: #191919; --text: #efefef; --text-2: #9c9c9c; --grid: #2e2e2e; --axis: #555555; "
        "--pixel: #338ced; --latent: #e76624; --real: #777777;")
THEMES = ("auto", "light", "dark")

RULES = """
  .chart text { font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; fill: var(--text-2); font-size: 13px; }
  .chart .title { fill: var(--text); font-size: 17px; font-weight: 600; }
  .chart .panel { fill: var(--text); font-size: 14px; font-weight: 600; }
  .chart .value { fill: var(--text); font-variant-numeric: tabular-nums; }
  .chart .grid { stroke: var(--grid); stroke-width: 1; }
  .chart .axis { stroke: var(--axis); stroke-width: 1; }
  .chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .chart .pixel { stroke: var(--pixel); } .chart .latent { stroke: var(--latent); } .chart .real { stroke: var(--real); }
  .chart .dot.pixel { fill: var(--pixel); } .chart .dot.latent { fill: var(--latent); }
  .chart .dot { stroke: var(--surface); stroke-width: 2; }
"""


def style(theme: str = "auto") -> str:
    """The chart's stylesheet. "auto" follows the reader's light or dark setting; "light" and "dark" fix the
    colours, for a page that is always one of the two (an SVG shown as an image cannot see the page's colours)."""
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {THEMES}, not {theme!r}")
    if theme == "auto":
        colours = f"  .chart {{ {LIGHT} }}\n  @media (prefers-color-scheme: dark) {{\n    .chart {{ {DARK} }}\n  }}"
    else:
        colours = f"  .chart {{ {LIGHT if theme == 'light' else DARK} }}"
    return f"\n{colours}{RULES}"


def load(path: str | Path) -> dict:
    """The every-step series of one ball_survival_steps_<step>.json, with its header."""
    data = json.loads(Path(path).read_text())
    if "every_step" not in data:
        raise SystemExit(f"{path} has no every-step results: run wm.checks.ball_survival with --every-step")
    return data


def spread_labels(ys: list[float], gap: float) -> list[float]:
    """Move label positions apart so none is closer than `gap` to the next, keeping their order and staying near the lines."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = list(ys)
    for a, b in zip(order, order[1:]):
        if placed[b] - placed[a] < gap:
            middle = (placed[a] + placed[b]) / 2
            placed[a], placed[b] = middle - gap / 2, middle + gap / 2
    return placed


def svg(runs: dict[str, dict], subtitle: str, theme: str = "auto") -> str:
    """The whole chart. `runs` maps "pixel" and "latent" to what `load` returns; `theme` is one of THEMES."""
    steps = runs["pixel"]["every_step"]["step"]
    last = steps[-1]
    x_of = lambda left, step: left + (step - 1) / (last - 1) * PANEL_W
    y_of = lambda share: TOP + PANEL_H - share * PANEL_H
    path = lambda left, values: "M" + " L".join(f"{x_of(left, s):.1f},{y_of(v):.1f}" for s, v in zip(steps, values))

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" class="chart" role="img" '
           f'aria-label="Where the ball is at every step of a rollout, pixel model against latent model">',
           f"<style>{style(theme)}</style>",
           f'<rect width="{WIDTH}" height="{HEIGHT}" fill="var(--surface)"/>',
           f'<text x="{LEFT}" y="30" class="title">Where the model\'s ball is, step by step</text>',
           f'<text x="{LEFT}" y="50">{subtitle}</text>']
    # Legend: a short line for each series, and the reference.
    x = LEFT
    for key, label in SERIES + (("real", "Real game, same detector"),):
        out.append(f'<line x1="{x}" y1="74" x2="{x + 22}" y2="74" class="line {key}"/><text x="{x + 28}" y="78">{label}</text>')
        x += 46 + 7.5 * len(label)

    for index, (state, title) in enumerate(PANELS):
        left = LEFT + index * (PANEL_W + PANEL_GAP)
        out.append(f'<text x="{left}" y="{TOP - 14}" class="panel">{title}</text>')
        for share in (0, 0.25, 0.5, 0.75, 1):
            y = y_of(share)
            out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + PANEL_W}" y2="{y:.1f}" class="{"axis" if share == 0 else "grid"}"/>')
            if index == 0:
                out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{share * 100:.0f}%</text>')
        for second in range(0, last // FPS + 1):
            step = max(1, second * FPS)
            x = x_of(left, step)
            out.append(f'<line x1="{x:.1f}" y1="{TOP + PANEL_H}" x2="{x:.1f}" y2="{TOP + PANEL_H + 4}" class="axis"/>')
            out.append(f'<text x="{x:.1f}" y="{TOP + PANEL_H + 18}" text-anchor="middle">{second} s</text>')
        if state == "on_track":
            out.append(f'<path d="{path(left, runs["pixel"]["every_step"]["real_game_ball_found"])}" class="line real"/>')
        ends = [runs[key]["every_step"][state][-1] for key, _ in SERIES]
        label_ys = spread_labels([y_of(v) for v in ends], 15)
        for (key, _), value, label_y in zip(SERIES, ends, label_ys):
            out.append(f'<path d="{path(left, runs[key]["every_step"][state])}" class="line {key}"/>')
            out.append(f'<circle cx="{x_of(left, last):.1f}" cy="{y_of(value):.1f}" r="4" class="dot {key}"/>')
            out.append(f'<text x="{x_of(left, last) + 9:.1f}" y="{label_y + 4:.1f}" class="value">{value * 100:.0f}%</text>')
    out.append(f'<text x="{LEFT}" y="{HEIGHT - 14}">Seconds into the rollout ({FPS} steps a second). Share of clips where the real game has a ball at that step.</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_csv(path: Path, runs: dict[str, dict]) -> None:
    steps = runs["pixel"]["every_step"]["step"]
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "seconds", "real_game_ball_found"] + [f"{key}_{state}" for key, _ in SERIES for state, _ in PANELS] + ["on_track_gap_points"])
        for i, step in enumerate(steps):
            row = [step, round(step / FPS, 3), round(runs["pixel"]["every_step"]["real_game_ball_found"][i], 4)]
            row += [round(runs[key]["every_step"][state][i], 4) for key, _ in SERIES for state, _ in PANELS]
            gap = runs["pixel"]["every_step"]["on_track"][i] - runs["latent"]["every_step"]["on_track"][i]
            writer.writerow(row + [round(100 * gap, 1)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pixel", required=True, help="ball_survival_steps_<step>.json of the pixel model")
    parser.add_argument("--latent", required=True, help="the same file for the latent model")
    parser.add_argument("--out", default="checkpoints/ball_by_step/ball_by_step.svg")
    parser.add_argument("--theme", choices=THEMES, default="auto", help="auto follows the reader's light or dark setting; the page in docs/ shows the light one")
    args = parser.parse_args()

    runs = {"pixel": load(args.pixel), "latent": load(args.latent)}
    for key in ("clips", "seed", "data"):
        if runs["pixel"].get(key) != runs["latent"].get(key):
            raise SystemExit(f"the two runs differ in {key}: {runs['pixel'].get(key)} against {runs['latent'].get(key)}")
    where = "games neither model trained on" if "heldout" in str(runs["pixel"].get("data", "")) else str(runs["pixel"].get("data", ""))
    subtitle = f"{runs['pixel']['clips']:,} rollouts on {where}, both models at {runs['pixel']['step']:,} updates"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg(runs, subtitle, args.theme))
    write_csv(out.with_suffix(".csv"), runs)

    pixel, latent = runs["pixel"]["every_step"]["on_track"], runs["latent"]["every_step"]["on_track"]
    print(f"On the real ball's path, pixel against latent ({subtitle}):")
    for step in (1, 2, 3, 5, 8, 10, 15, 30, 45, 60, 75):
        if step <= len(pixel):
            print(f"  step {step:>2}: {pixel[step - 1] * 100:5.1f}%  {latent[step - 1] * 100:5.1f}%  gap {100 * (pixel[step - 1] - latent[step - 1]):5.1f}")
    print(f"  saved {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
