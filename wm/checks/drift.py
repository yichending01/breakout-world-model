"""The drift curve: how fast does a rollout move away from what the real game showed?

    python -m wm.checks.drift --checkpoint checkpoints/pixel_v1/latest.pt
    python -m wm.checks.drift --checkpoint checkpoints/pixel_v1/step_0050000.pt --clips 64 --steps 450

The definition:

  * A clip is a recorded stretch of play: 4 real start frames, then STEPS (1,000) more
    steps of real actions and real frames. The model is given the start frames and the
    actions and rolls out; from then on it only sees its own frames.
  * CLIPS (256) clips are drawn at random, half from skilled episodes and half from
    mixed ones, because long clips only fit in long episodes and those lean skilled.
  * The error at a step is the root-mean-squared difference (RMSE) between the
    generated frame and the real frame at that step, over the whole frame, on the
    0-255 scale. Anything that differs from the real game counts as drift, including
    a rollout that is a valid game gone another way.
  * A clip's horizon is its first step with RMSE above THRESHOLD (10): roughly five
    bricks and the paddle out of place. The reported horizon is the median over clips.

Two reference curves are drawn beside the model's: the last start frame repeated for
ever (a model that predicts no change), and a real frame from an unrelated clip.

Written next to the checkpoint: drift_<step>.csv (one row per step: RMSE median and
10th-90th percentiles, mean PSNR, mean absolute error, both groups, both references),
drift_<step>.json (the horizons) and drift_<step>.png (the chart).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from wm import world
from wm.dataset import WindowDataset, clips_at, to_uint8, valid_window_starts
from wm.tools.gif import FPS
from wm.train import CONTEXT

STEPS = 1000
CLIPS = 256
THRESHOLD = 10.0  # RMSE on the 0-255 scale
MAX_PSNR = 100.0  # identical frames have infinite PSNR; cap it so averages stay finite


# ---- choosing the clips ----


def pick_clips(dataset: WindowDataset, skilled_frames: np.ndarray, steps: int, count: int, seed: int):
    """Start frames of `count` clips, half in skilled episodes and half in mixed ones, in random order.

    Returns (starts, skilled): frame indices into the dataset, and one flag per clip.
    """
    starts = valid_window_starts(dataset.episode_ids, steps + CONTEXT)
    rng = np.random.default_rng(seed)
    half = count // 2
    chosen = []
    for want_skilled, size in ((True, half), (False, count - half)):
        pool = starts[skilled_frames[starts] == want_skilled]
        if len(pool) < size:
            kind = "skilled" if want_skilled else "mixed"
            raise ValueError(f"only {len(pool)} possible clips of {steps} steps in {kind} episodes; asked for {size}")
        chosen.append(rng.choice(pool, size=size, replace=False))
    picks = rng.permutation(np.concatenate(chosen))
    return picks, skilled_frames[picks].astype(bool)


def unrelated_partner(episodes: np.ndarray) -> np.ndarray:
    """For each clip in a batch, the index of another clip in the batch from a different episode."""
    count = len(episodes)
    partner = np.zeros(count, dtype=np.int64)
    for k in range(count):
        others = [(k + shift) % count for shift in range(1, count)]
        different = [j for j in others if episodes[j] != episodes[k]]
        if not different:
            raise ValueError("every clip in the batch is from the same episode")
        partner[k] = different[0]
    return partner


# ---- errors ----


def frame_errors(frames: torch.Tensor, real: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-frame error between two (B, T, 3, H, W) uint8 stacks. Each value is (B, T)."""
    mse, mae = [], []
    for first in range(0, frames.shape[1], 100):  # in slices of 100 steps, to keep the float copies small
        difference = frames[:, first : first + 100].float() - real[:, first : first + 100].float()
        mse.append((difference**2).mean(dim=(2, 3, 4)))
        mae.append(difference.abs().mean(dim=(2, 3, 4)))
    mse, mae = torch.cat(mse, dim=1), torch.cat(mae, dim=1)
    psnr = (10 * torch.log10(255.0**2 / mse.clamp_min(1e-12))).clamp_max(MAX_PSNR)
    return {"rmse": mse.sqrt().cpu().numpy(), "mae": mae.cpu().numpy(), "psnr": psnr.cpu().numpy()}


def first_crossings(rmse: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """For each clip's (T,) curve in an (N, T) array: the first step, counted from 1, with RMSE above the threshold.

    A clip that never crosses gets infinity.
    """
    above = rmse > threshold
    return np.where(above.any(axis=1), above.argmax(axis=1) + 1.0, np.inf)


def horizon(crossings: np.ndarray) -> dict:
    """The median crossing over clips. None means more than half the clips never crossed."""
    quartiles = [float(q) for q in np.quantile(crossings, [0.25, 0.5, 0.75], method="lower")]
    as_step = lambda value: None if math.isinf(value) else int(value)
    return {
        "clips": int(len(crossings)),
        "clips_that_crossed": int(np.isfinite(crossings).sum()),
        "horizon_steps": as_step(quartiles[1]),
        "horizon_seconds": None if math.isinf(quartiles[1]) else round(quartiles[1] / FPS, 1),
        "quarter_of_clips_by_step": as_step(quartiles[0]),
        "three_quarters_of_clips_by_step": as_step(quartiles[2]),
    }


# ---- the test ----


@torch.no_grad()
def run(unet, dataset: WindowDataset, skilled_frames: np.ndarray, steps: int, count: int, seed: int, batch_size: int, device: str):
    """Roll out `count` clips. Returns ({"model": {...}, "start_frame": {...}, "unrelated": {...}}, skilled flags).

    Each inner dict holds (count, steps) arrays under "rmse", "mae" and "psnr".
    """
    picks, skilled = pick_clips(dataset, skilled_frames, steps, count, seed)
    results: dict[str, dict[str, list]] = {name: {"rmse": [], "mae": [], "psnr": []} for name in ("model", "start_frame", "unrelated")}
    for batch_number, first in enumerate(range(0, count, batch_size)):
        batch = picks[first : first + batch_size]
        frames, actions = clips_at(dataset, batch, steps)
        start = frames[:, :CONTEXT].to(device)
        real = to_uint8(frames[:, CONTEXT:]).to(device)  # (B, steps, 3, 64, 64) uint8
        del frames
        torch.manual_seed(seed + batch_number)
        generated = to_uint8(world.rollout(unet, start, actions.to(device)))
        repeated = to_uint8(start[:, -1:]).expand_as(real)
        partner = torch.from_numpy(unrelated_partner(dataset.episode_ids[batch])).to(device)
        for name, candidate in (("model", generated), ("start_frame", repeated), ("unrelated", real[partner])):
            errors = frame_errors(candidate, real)
            for key, value in errors.items():
                results[name][key].append(value)
        print(f"  clips {first + len(batch):>4} of {count}", flush=True)
    return {name: {key: np.concatenate(value) for key, value in parts.items()} for name, parts in results.items()}, skilled


def summarize(results: dict, skilled: np.ndarray, threshold: float = THRESHOLD) -> dict:
    """The horizons, overall and per group, and where the model stops beating the repeated start frame."""
    rmse = results["model"]["rmse"]
    crossings = first_crossings(rmse, threshold)
    model_median = np.median(rmse, axis=0)
    start_median = np.median(results["start_frame"]["rmse"], axis=0)
    worse = np.nonzero(model_median >= start_median)[0]
    summary = {
        "threshold": threshold,
        "steps": int(rmse.shape[1]),
        "all": horizon(crossings),
        "skilled": horizon(crossings[skilled]),
        "mixed": horizon(crossings[~skilled]),
        "first_step_no_better_than_repeated_start_frame": int(worse[0]) + 1 if len(worse) else None,
        "start_frame_horizon_steps": horizon(first_crossings(results["start_frame"]["rmse"], threshold))["horizon_steps"],
    }
    for step in sorted({75, 450, rmse.shape[1]}):
        if step <= rmse.shape[1]:
            summary[f"at_step_{step}"] = {
                "rmse_median": round(float(model_median[step - 1]), 2),
                "psnr_mean": round(float(results["model"]["psnr"][:, step - 1].mean()), 2),
                "mae_mean": round(float(results["model"]["mae"][:, step - 1].mean()), 2),
            }
    return summary


def write_csv(path: Path, results: dict, skilled: np.ndarray) -> None:
    rmse = results["model"]["rmse"]
    columns = {
        "rmse_median": np.median(rmse, axis=0),
        "rmse_p10": np.percentile(rmse, 10, axis=0),
        "rmse_p90": np.percentile(rmse, 90, axis=0),
        "rmse_mean": rmse.mean(axis=0),
        "psnr_mean": results["model"]["psnr"].mean(axis=0),
        "mae_mean": results["model"]["mae"].mean(axis=0),
        "rmse_median_skilled": np.median(rmse[skilled], axis=0),
        "rmse_median_mixed": np.median(rmse[~skilled], axis=0),
        "start_frame_rmse_median": np.median(results["start_frame"]["rmse"], axis=0),
        "unrelated_frame_rmse_median": np.median(results["unrelated"]["rmse"], axis=0),
    }
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "seconds", *columns])
        for index in range(rmse.shape[1]):
            writer.writerow([index + 1, f"{(index + 1) / FPS:.2f}", *(f"{values[index]:.3f}" for values in columns.values())])


# ---- the chart ----

SURFACE = (252, 252, 251)
TEXT, TEXT_SECONDARY, TEXT_MUTED = (11, 11, 11), (82, 81, 78), (137, 135, 129)
GRID, AXIS = (225, 224, 217), (195, 194, 183)
MODEL, START_FRAME, UNRELATED = (42, 120, 214), (235, 104, 52), (27, 175, 122)  # blue, orange, aqua
SUPERSAMPLE = 2  # drawn at twice the size and shrunk, so lines come out smooth


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size * SUPERSAMPLE)
    except (TypeError, OSError):
        return ImageFont.load_default()


def draw_chart(path: Path, results: dict, summary: dict, title: str) -> None:
    """Median RMSE against step for the model and the two references, with the threshold and the horizon marked."""
    k = SUPERSAMPLE
    width, height = 1100 * k, 620 * k
    left, right, top, bottom = 70 * k, 250 * k, 132 * k, 60 * k
    plot_w, plot_h = width - left - right, height - top - bottom

    rmse = results["model"]["rmse"]
    steps = rmse.shape[1]
    series = [
        ("world model", MODEL, np.median(rmse, axis=0)),
        ("start frame repeated", START_FRAME, np.median(results["start_frame"]["rmse"], axis=0)),
        ("unrelated real frame", UNRELATED, np.median(results["unrelated"]["rmse"], axis=0)),
    ]
    low, high = np.percentile(rmse, 10, axis=0), np.percentile(rmse, 90, axis=0)
    y_max = 5 * math.ceil(max(high.max(), *(values.max() for _, _, values in series)) / 5)
    x_of = lambda step: left + (step - 1) / max(steps - 1, 1) * plot_w
    y_of = lambda value: top + plot_h - value / y_max * plot_h

    image = Image.new("RGB", (width, height), SURFACE)
    draw = ImageDraw.Draw(image, "RGBA")

    # Grid, axes and ticks.
    for value in range(0, y_max + 1, 5):
        y = y_of(value)
        draw.line([(left, y), (left + plot_w, y)], fill=AXIS if value == 0 else GRID, width=k)
        draw.text((left - 10 * k, y), str(value), fill=TEXT_MUTED, font=_font(13), anchor="rm")
    tick = max(50, 100 * round(steps / 500))
    for step in [1, *range(tick, steps + 1, tick)]:
        x = x_of(step)
        draw.line([(x, top + plot_h), (x, top + plot_h + 5 * k)], fill=AXIS, width=k)
        draw.text((x, top + plot_h + 10 * k), f"{step}", fill=TEXT_MUTED, font=_font(13), anchor="ma")
    draw.text((left + plot_w / 2, height - 22 * k), f"step of the rollout ({FPS} steps = 1 second)", fill=TEXT_SECONDARY, font=_font(13), anchor="mm")
    draw.text((left - 52 * k, top - 20 * k), "RMSE, 0-255 scale", fill=TEXT_MUTED, font=_font(13), anchor="lm")

    # The 10th-90th percentile band of the model, then the lines.
    band = [(x_of(s + 1), y_of(high[s])) for s in range(steps)] + [(x_of(s + 1), y_of(low[s])) for s in reversed(range(steps))]
    draw.polygon(band, fill=(*MODEL, 40))
    for _, colour, values in reversed(series):
        draw.line([(x_of(s + 1), y_of(values[s])) for s in range(steps)], fill=colour, width=2 * k, joint="curve")

    # Threshold and horizon.
    threshold = summary["threshold"]
    y = y_of(threshold)
    for x in range(int(left), int(left + plot_w), 12 * k):
        draw.line([(x, y), (min(x + 6 * k, left + plot_w), y)], fill=TEXT_MUTED, width=k)
    draw.text((left + plot_w - 6 * k, y - 4 * k), f"threshold {threshold:g}", fill=TEXT_SECONDARY, font=_font(12), anchor="rb")
    reached = summary["all"]["horizon_steps"]
    if reached is not None:
        x = x_of(reached)
        for y_dash in range(int(y), int(top + plot_h), 12 * k):
            draw.line([(x, y_dash), (x, min(y_dash + 6 * k, top + plot_h))], fill=TEXT_MUTED, width=k)
        draw.ellipse([x - 5 * k, y - 5 * k, x + 5 * k, y + 5 * k], fill=MODEL, outline=SURFACE, width=2 * k)
        draw.text((x + 10 * k, y + 14 * k), f"horizon: step {reached} ({summary['all']['horizon_seconds']} s)", fill=TEXT, font=_font(13), anchor="lm")

    # Direct labels at the right end of each line, nudged apart so they never overlap.
    ends = sorted(((y_of(values[-1]), name, colour, values[-1]) for name, colour, values in series))
    placed: list[float] = []
    for y, name, colour, value in ends:
        y = max(y, placed[-1] + 20 * k) if placed else y
        placed.append(y)
        x = left + plot_w + 12 * k
        draw.ellipse([x, y - 5 * k, x + 10 * k, y + 5 * k], fill=colour)
        draw.text((x + 16 * k, y), f"{name}  {value:.1f}", fill=TEXT, font=_font(13), anchor="lm")

    # Title, subtitle and legend.
    draw.text((left - 52 * k, 28 * k), title, fill=TEXT, font=_font(18), anchor="lm")
    clips = rmse.shape[0]
    draw.text(
        (left - 52 * k, 54 * k),
        f"Error against the real game on the same start frames and actions. Median of {clips} clips; shaded: 10th to 90th percentile.",
        fill=TEXT_SECONDARY,
        font=_font(13),
        anchor="lm",
    )
    x = left - 52 * k
    for name, colour, _ in series:
        draw.line([(x, 80 * k), (x + 22 * k, 80 * k)], fill=colour, width=3 * k)
        draw.text((x + 28 * k, 80 * k), name, fill=TEXT_SECONDARY, font=_font(13), anchor="lm")
        x += (28 + 12) * k + draw.textlength(name, font=_font(13)) + 14 * k

    path.parent.mkdir(parents=True, exist_ok=True)
    image.resize((width // k, height // k), Image.Resampling.LANCZOS).save(path)


def describe(group: dict, steps: int) -> str:
    if group["horizon_steps"] is None:
        return f"beyond {steps} steps ({group['clips_that_crossed']} of {group['clips']} clips crossed)"
    middle = f"half of clips between steps {group['quarter_of_clips_by_step']} and {group['three_quarters_of_clips_by_step'] or f'{steps}+'}"
    return f"step {group['horizon_steps']} ({group['horizon_seconds']} s); {middle}; {group['clips_that_crossed']} of {group['clips']} crossed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--steps", type=int, default=STEPS, help="length of each rollout")
    parser.add_argument("--clips", type=int, default=CLIPS, help="number of rollouts, half skilled and half mixed")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0, help="picks the clips and the static")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--feedback", choices=world.FEEDBACKS, default=None,
                        help="what happens to a generated frame before it becomes history: tidied (rounded to 8-bit; for a model of "
                             "latents, decoded, rounded and encoded again) or straight. Default: tidied for frames, straight for latents")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    unet, checkpoint = world.load_world_model(args.checkpoint, device, feedback=args.feedback)
    step = checkpoint["step"]
    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)
    skilled_frames = np.load(Path(args.data) / "skilled_episode.npy")

    print(f"Drift curve at update {step:,}: {args.clips} clips of {args.steps} steps, seed {args.seed}, feedback {unet.feedback}")
    results, skilled = run(unet, dataset, skilled_frames, args.steps, args.clips, args.seed, args.batch_size, device)
    summary = summarize(results, skilled)
    summary.update(step=step, seed=args.seed, clips=args.clips)

    folder = Path(args.checkpoint).parent
    run_name = folder.name
    name = f"drift_{step:07d}{unet.suffix}"
    summary["feedback"] = unet.feedback
    write_csv(folder / f"{name}.csv", results, skilled)
    (folder / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw_chart(folder / f"{name}.png", results, summary, f"Drift of {run_name} at update {step:,}" + (f", feedback {unet.feedback}" if unet.suffix else ""))

    print(f"  horizon (first step with RMSE above {THRESHOLD:g}, median over clips): {describe(summary['all'], args.steps)}")
    print(f"    skilled clips: {describe(summary['skilled'], args.steps)}")
    print(f"    mixed clips:   {describe(summary['mixed'], args.steps)}")
    for key in sorted({75, 450, args.steps}):
        at = summary.get(f"at_step_{key}")
        if at:
            print(f"  step {key:>5}: RMSE {at['rmse_median']:.1f}, PSNR {at['psnr_mean']:.1f} dB, absolute error {at['mae_mean']:.1f}")
    meets = summary["first_step_no_better_than_repeated_start_frame"]
    print(f"  the model stops beating the repeated start frame at step {meets}" if meets else "  the model beats the repeated start frame at every step")
    print(f"  table, horizons and chart: {folder}/{name}.csv, .json, .png")


if __name__ == "__main__":
    main()
