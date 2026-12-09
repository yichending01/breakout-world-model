"""Latent noise test: does random noise the size of the model's one-step error move the decoded ball as far as that error does?

    python -m wm.checks.latent_noise --latent checkpoints/latent_v1/latest.pt --data data/breakout_heldout

The question it answers. The one-step ball test (wm.checks.one_step_ball) found that the decoder puts the
ball about 0.01 px off when it is given the true latent of the next frame, and about 0.08 px off when it is
given the latent the diffusion model predicts. That could be for two reasons, and this test tells them apart:

  1. any small error in the latent moves the decoded ball, so the decoder is sensitive;
  2. the decoder is not sensitive, and the diffusion model's error is about the ball in particular.

The definition:

  * The windows are those of the one-step ball test, picked the same way with the same seed: 4 real
    frames, 4 actions and the real next frame, with a ball in all 5.
  * The true latent is the real next frame encoded. The predicted latent is one step of the diffusion
    model from the 4 real frames, with the same static as the one-step ball test. Their difference is
    the model's error. All of this is in the scaled units the U-Net works in.
  * The noised latent is the true latent plus random noise, drawn fresh for every number, whose root
    mean square for each window is that window's own error's (times each of --scales).
  * Each latent is decoded, and the ball detector looks at the frame:
      rebuilt     the true latent decoded
      predicted   the predicted latent decoded: the "latent" column of the one-step ball test
      noise x1    the noised latent decoded
  * For each, the distance in pixels between the detector's ball and the ball it finds in the real
    next frame, summed up as in the one-step ball test.

If "noise x1" is about as far off as "predicted", noise of that size is enough to explain the model's
ball error (reason 1). If it is about as close as "rebuilt", it is not (reason 2).

One more number, since the model's error need not be spread evenly as the noise is: the size of the
error in the 3 x 3 latent cells round the ball, and in all the other cells.

Nothing is trained and no model is changed. Written to --out (default checkpoints/latent_noise/):
latent_noise.json and latent_noise.npz (per-window positions and error sizes).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm import sampler, world
from wm.checks.ball_survival import ball_positions, recorded_centres
from wm.checks.one_step_ball import WINDOWS, as_images, eligible_starts, pick_windows, summarize
from wm.dataset import CONTEXT, WindowDataset, clips_at
from wm.env import FRAME_SIZE

NEAR = 1  # latent cells on each side of the ball's cell that count as "round the ball": 1 makes a 3 x 3 block
NOISE_SEED = 1_000_000  # added to --seed for the noise, so it does not use the numbers the sampler's static uses


def window_rms(values: torch.Tensor) -> torch.Tensor:
    """(B,) root mean square of each window's (B, C, H, W) values."""
    return values.float().pow(2).mean(dim=(1, 2, 3)).sqrt()


def noise_like(error: torch.Tensor, scale: float, generator: torch.Generator) -> torch.Tensor:
    """Random noise shaped like `error`, independent for every number, sized window by window to `scale` times that window's error."""
    noise = torch.randn(error.shape, generator=generator, device=error.device)
    return noise * (scale * window_rms(error))[:, None, None, None]


def ball_cells(centres: np.ndarray, grid: int, near: int = NEAR) -> np.ndarray:
    """(N, grid, grid) True on the latent cells within `near` of the cell holding each ball centre (N, 2), given as (row, col) in frame pixels.

    A window with no ball (nan) has no cells round it.
    """
    known = ~np.isnan(centres).any(axis=1)
    cell = np.clip(np.floor(np.nan_to_num(centres) * grid / FRAME_SIZE).astype(int), 0, grid - 1)  # (N, 2)
    along = np.arange(grid)
    rows = np.abs(along[None, :] - cell[:, :1]) <= near  # (N, grid)
    cols = np.abs(along[None, :] - cell[:, 1:]) <= near
    return rows[:, :, None] & cols[:, None, :] & known[:, None, None]


def split_squares(error: torch.Tensor, near: torch.Tensor) -> np.ndarray:
    """[sum of squares near, count near, sum of squares elsewhere, count elsewhere] for errors (B, C, H, W) and a mask (B, H, W)."""
    squares = error.float().pow(2).sum(dim=1)  # over channels: (B, H, W)
    channels = error.shape[1]
    return np.array([float(squares[near].sum()), float(near.sum()) * channels, float(squares[~near].sum()), float((~near).sum()) * channels])


def version_name(scale: float) -> str:
    return f"noise x{scale:g}"


@torch.no_grad()
def run(model, dataset: WindowDataset, picks: np.ndarray, centres: np.ndarray, scales: tuple[float, ...], seed: int, batch_size: int,
        device: str) -> tuple[dict[str, np.ndarray], dict]:
    """Decode the true, predicted and noised latent of every window and find the ball in each.

    `centres` (N, 2) is the emulator's ball in each window's next frame, used only to say which cells are round the ball.
    Returns (found, sizes): found maps "real", "rebuilt", "predicted" and each "noise x<scale>" to the detector's
    (row, col), (N, 2) with nan where it finds nothing; sizes holds each window's error size and the totals.
    """
    names = ["real", "rebuilt", "predicted"] + [version_name(scale) for scale in scales]
    found = {name: [] for name in names}
    error_rms, squares, latent_values = [], np.zeros(4), []
    generator = torch.Generator(device=device).manual_seed(seed + NOISE_SEED)
    for batch_number, first in enumerate(range(0, len(picks), batch_size)):
        frames, actions = clips_at(dataset, picks[first : first + batch_size], 1)  # (B, 5, 3, 64, 64), (B, 4)
        past, target, actions = frames[:, :CONTEXT].to(device), frames[:, CONTEXT].to(device), actions.to(device)
        true = model.to_model(target)
        torch.manual_seed(seed + batch_number)  # the static of the one-step ball test, so "predicted" is its "latent" column
        predicted = sampler.sample(model.unet, model.to_model(past), actions)
        error = predicted - true

        latents = {"rebuilt": true, "predicted": predicted}
        for scale in scales:
            latents[version_name(scale)] = true + noise_like(error, scale, generator)
        found["real"].append(ball_positions(as_images(target)[:, None])[:, 0])
        for name, latent in latents.items():
            found[name].append(ball_positions(as_images(model.to_frames(latent))[:, None])[:, 0])

        error_rms.append(window_rms(error).cpu().numpy())
        near = torch.from_numpy(ball_cells(centres[first : first + batch_size], true.shape[-1])).to(device)
        squares += split_squares(error, near)
        latent_values.append(np.array([float(true.float().sum()), float(true.float().pow(2).sum()), true.numel()]))
        if (batch_number + 1) % 20 == 0 or first + batch_size >= len(picks):
            print(f"  windows {min(first + batch_size, len(picks)):>6} of {len(picks)}", flush=True)

    error_rms = np.concatenate(error_rms)
    total, total_squares, count = np.sum(latent_values, axis=0)
    sizes = {
        "error_rms_per_window": error_rms,
        "error_rms": float(np.sqrt(np.mean(error_rms**2))),
        "error_rms_near_ball": float(np.sqrt(squares[0] / squares[1])),
        "error_rms_elsewhere": float(np.sqrt(squares[2] / squares[3])),
        "latent_spread": float(np.sqrt(total_squares / count - (total / count) ** 2)),
    }
    return {name: np.concatenate(parts) for name, parts in found.items()}, sizes


def table(title: str, summary: dict) -> str:
    rows = [("within 3 px", "within_3px", True), ("within 1 px", "within_1px", True), ("elsewhere", "elsewhere", True),
            ("nothing found", "nothing_found", True), ("median distance, px", "median_distance", False),
            ("90th percentile, px", "p90_distance", False), ("mean distance, px", "mean_distance", False)]
    lines = [title, f"  {'':<22}" + "".join(f"{name:>12}" for name in summary)]
    for label, key, percent in rows:
        cells = "".join(f"{summary[name][key] * 100:11.1f}%" if percent else f"{summary[name][key]:12.3f}" for name in summary)
        lines.append(f"  {label:<22}{cells}")
    lines.append(f"  {'windows':<22}" + "".join(f"{summary[name]['windows']:>12}" for name in summary))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--latent", required=True, help="checkpoint of the model of latents")
    parser.add_argument("--data", default="data/breakout_heldout")
    parser.add_argument("--windows", type=int, default=WINDOWS, help="number of windows, half skilled and half mixed")
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0], help="noise sizes to try, as multiples of the model's own error")
    parser.add_argument("--batch-size", type=int, default=100, help="100 keeps the static the same as the one-step ball test's")
    parser.add_argument("--seed", type=int, default=0, help="picks the windows, the static and the noise")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--out", default="checkpoints/latent_noise")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = world.load_world_model(args.latent, device)
    if not model.latent:
        raise SystemExit("--latent must be a model of latents: a model of frames has no latent to add noise to")

    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)
    ball_xy = np.load(Path(args.data) / "ball_xy.npy")
    skilled_frames = np.load(Path(args.data) / "skilled_episode.npy")
    starts = eligible_starts(dataset.episode_ids, ball_xy)
    picks = pick_windows(starts, skilled_frames, args.windows, args.seed)
    centres, _ = recorded_centres(ball_xy[picks + CONTEXT])

    print(f"Latent noise test: {len(picks):,} windows of {len(starts):,} eligible in {args.data}, seed {args.seed}")
    print(f"  latent model at update {checkpoint['step']:,}")
    found, sizes = run(model, dataset, picks, centres, tuple(args.scales), args.seed, args.batch_size, device)

    summary = {name: summarize(found[name], found["real"]) for name in found if name != "real"}
    per_window = sizes.pop("error_rms_per_window")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latent_noise.json").write_text(json.dumps({
        "data": args.data, "seed": args.seed, "windows": len(picks), "eligible_windows": int(len(starts)), "scales": args.scales,
        "latent": {"checkpoint": args.latent, "step": checkpoint["step"]},
        "latent_units": "scaled, as the U-Net works on them", **sizes,
        "against_detector_position_in_real_frame": summary,
    }, indent=2) + "\n")
    np.savez(out / "latent_noise.npz", starts=picks, emulator=centres, error_rms=per_window, **{name.replace(" ", "_"): value for name, value in found.items()})

    print("The model's one-step error in the latent, root mean square, in scaled units:")
    print(f"  all cells                    {sizes['error_rms']:.4f}   ({sizes['error_rms'] / sizes['latent_spread'] * 100:.1f}% of the latent's spread, {sizes['latent_spread']:.3f})")
    print(f"  the {2 * NEAR + 1} x {2 * NEAR + 1} cells round the ball  {sizes['error_rms_near_ball']:.4f}")
    print(f"  all other cells              {sizes['error_rms_elsewhere']:.4f}")
    print(table("Distance from where the detector finds the ball in the real frame:", summary))
    print(f"  saved to {out}/latent_noise.json")


if __name__ == "__main__":
    main()
