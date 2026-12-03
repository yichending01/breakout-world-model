"""One-step ball accuracy: after a single generated frame from real history, how far is the ball from where it should be?

    python -m wm.checks.one_step_ball --pixel checkpoints/pixel_v2_checks/step_0500000.pt \
        --latent checkpoints/latent_v1/latest.pt --data data/breakout_heldout

The question it answers. In rollouts the latent model's ball leaves the real ball's path sooner
than the pixel model's. That could come from three places, and this test separates them:

  1. the autoencoder puts the ball back in a slightly wrong place;
  2. predicting one step is less accurate on latents than on frames;
  3. one step is as good, and the errors only build up when generated frames are fed back.

The definition:

  * A window is 4 real frames in a row, the 4 actions, and the real frame that follows, all in
    one episode, with the emulator reporting a ball in all 5 frames. WINDOWS (10,000) windows
    are drawn at random, half from skilled episodes and half from mixed ones.
  * Each model is given the 4 real frames and the actions and generates one frame. Nothing
    generated is fed back, so the feedback setting of wm.world plays no part.
  * The same ball detector looks at four versions of that next frame:
      real      the real next frame: what the detector itself can do
      rebuilt   the real next frame encoded and decoded by the latent model's autoencoder:
                the best a latent model could do
      pixel     the pixel model's frame
      latent    the latent model's frame
  * For each, the distance in pixels between the detector's ball and the emulator's ball.

Reported per version, over all windows:
      within 3 px     the detector finds a ball within ON_TRACK pixels (the bar ball survival uses)
      within 1 px     ... within 1 pixel
      elsewhere       a detection further than 3 pixels away
      nothing found
  and, over the windows where the ball is within 3 px, the median and 90th-percentile distance.

A second block repeats the distances against the detector's own position in the real frame, on
windows where it finds the real ball. That takes out any fixed offset between the emulator's
position and the detector's centre.

Written to --out (default checkpoints/one_step_ball/): one_step_ball.json and one_step_ball.npz
(per-window positions, for looking further).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm import world
from wm.checks.ball_survival import ON_TRACK, ball_positions, recorded_centres
from wm.dataset import WindowDataset, clips_at, to_uint8, valid_window_starts
from wm.train import CONTEXT

WINDOWS = 10_000
CLOSE = 1.0  # pixels: the tighter bar
VERSIONS = ("real", "rebuilt", "pixel", "latent")


def eligible_starts(episode_ids: np.ndarray, ball_xy: np.ndarray, context: int = CONTEXT) -> np.ndarray:
    """Frame indices i where frames i .. i + context are one episode and the emulator has a ball in every one."""
    starts = valid_window_starts(episode_ids, context + 1)
    has_ball = ball_xy[:, 1] >= 0
    every = np.ones(len(starts), dtype=bool)
    for offset in range(context + 1):
        every &= has_ball[starts + offset]
    return starts[every]


def pick_windows(starts: np.ndarray, skilled_frames: np.ndarray, count: int, seed: int) -> np.ndarray:
    """`count` of the starts, half from skilled episodes and half from mixed ones, in random order."""
    rng = np.random.default_rng(seed)
    half = count // 2
    chosen = []
    for want_skilled, size in ((True, half), (False, count - half)):
        pool = starts[skilled_frames[starts].astype(bool) == want_skilled]
        if len(pool) < size:
            kind = "skilled" if want_skilled else "mixed"
            raise ValueError(f"only {len(pool)} eligible windows in {kind} episodes; asked for {size}")
        chosen.append(rng.choice(pool, size=size, replace=False))
    return rng.permutation(np.concatenate(chosen))


def distances(positions: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """(N,) pixels between each detection (N, 2) and its reference (N, 2); nan where either is missing."""
    return np.linalg.norm(positions - centres, axis=-1)


def summarize(positions: np.ndarray, centres: np.ndarray) -> dict:
    """Shares and distances for one version of the frame, over the windows whose reference is known."""
    known = ~np.isnan(centres[:, 0])
    distance = distances(positions[known], centres[known])
    found = ~np.isnan(distance)
    with np.errstate(invalid="ignore"):
        near = found & (distance <= ON_TRACK)
        close = found & (distance <= CLOSE)
    count = int(known.sum())
    return {
        "windows": count,
        "within_3px": float(near.mean()) if count else float("nan"),
        "within_1px": float(close.mean()) if count else float("nan"),
        "elsewhere": float((found & ~near).mean()) if count else float("nan"),
        "nothing_found": float((~found).mean()) if count else float("nan"),
        "median_distance": float(np.median(distance[near])) if near.any() else float("nan"),
        "p90_distance": float(np.percentile(distance[near], 90)) if near.any() else float("nan"),
        "mean_distance": float(distance[near].mean()) if near.any() else float("nan"),
    }


def as_images(frames: torch.Tensor) -> np.ndarray:
    """Frames (N, 3, 64, 64) in [-1, 1] -> (N, 64, 64, 3) uint8."""
    return to_uint8(frames).permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def run(pixel_model, latent_model, dataset: WindowDataset, picks: np.ndarray, seed: int, batch_size: int, device: str) -> dict[str, np.ndarray]:
    """The detector's (row, col) for each version of the next frame, (N, 2) each, nan where it finds nothing."""
    found = {name: [] for name in VERSIONS}
    for batch_number, first in enumerate(range(0, len(picks), batch_size)):
        frames, actions = clips_at(dataset, picks[first : first + batch_size], 1)  # (B, 5, 3, 64, 64), (B, 4)
        past, target, actions = frames[:, :CONTEXT].to(device), frames[:, CONTEXT].to(device), actions.to(device)
        versions = {"real": target, "rebuilt": latent_model.to_frames(latent_model.to_model(target))}
        for name, model in (("pixel", pixel_model), ("latent", latent_model)):
            torch.manual_seed(seed + batch_number)
            versions[name] = model.sample(past, actions)
        for name in VERSIONS:
            found[name].append(ball_positions(as_images(versions[name])[:, None])[:, 0])
        if (batch_number + 1) % 20 == 0 or first + batch_size >= len(picks):
            print(f"  windows {min(first + batch_size, len(picks)):>6} of {len(picks)}", flush=True)
    return {name: np.concatenate(parts) for name, parts in found.items()}


def table(title: str, summary: dict) -> str:
    rows = [("within 3 px", "within_3px", True), ("within 1 px", "within_1px", True), ("elsewhere", "elsewhere", True),
            ("nothing found", "nothing_found", True), ("median distance, px", "median_distance", False),
            ("90th percentile, px", "p90_distance", False), ("mean distance, px", "mean_distance", False)]
    names = [name for name in VERSIONS if name in summary]
    lines = [title, f"  {'':<22}" + "".join(f"{name:>10}" for name in names)]
    for label, key, percent in rows:
        cells = "".join(f"{summary[name][key] * 100:9.1f}%" if percent else f"{summary[name][key]:10.2f}" for name in names)
        lines.append(f"  {label:<22}{cells}")
    lines.append(f"  {'windows':<22}" + "".join(f"{summary[name]['windows']:>10}" for name in names))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pixel", required=True, help="checkpoint of the model of frames")
    parser.add_argument("--latent", required=True, help="checkpoint of the model of latents")
    parser.add_argument("--data", default="data/breakout_heldout")
    parser.add_argument("--windows", type=int, default=WINDOWS, help="number of windows, half skilled and half mixed")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0, help="picks the windows and the static")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--out", default="checkpoints/one_step_ball")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pixel_model, pixel_checkpoint = world.load_world_model(args.pixel, device)
    latent_model, latent_checkpoint = world.load_world_model(args.latent, device)
    if pixel_model.latent or not latent_model.latent:
        raise SystemExit("--pixel must be a model of frames and --latent a model of latents")

    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)
    ball_xy = np.load(Path(args.data) / "ball_xy.npy")
    skilled_frames = np.load(Path(args.data) / "skilled_episode.npy")
    starts = eligible_starts(dataset.episode_ids, ball_xy)
    picks = pick_windows(starts, skilled_frames, args.windows, args.seed)
    centres, _ = recorded_centres(ball_xy[picks + CONTEXT])

    print(f"One-step ball accuracy: {len(picks):,} windows of {len(starts):,} eligible in {args.data}, seed {args.seed}")
    print(f"  pixel model at update {pixel_checkpoint['step']:,}, latent model at update {latent_checkpoint['step']:,}")
    found = run(pixel_model, latent_model, dataset, picks, args.seed, args.batch_size, device)

    against_emulator = {name: summarize(found[name], centres) for name in VERSIONS}
    against_detector = {name: summarize(found[name], found["real"]) for name in VERSIONS if name != "real"}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "one_step_ball.json").write_text(json.dumps({
        "data": args.data, "seed": args.seed, "windows": len(picks), "eligible_windows": int(len(starts)),
        "pixel": {"checkpoint": args.pixel, "step": pixel_checkpoint["step"]},
        "latent": {"checkpoint": args.latent, "step": latent_checkpoint["step"]},
        "against_emulator_position": against_emulator,
        "against_detector_position_in_real_frame": against_detector,
    }, indent=2) + "\n")
    np.savez(out / "one_step_ball.npz", starts=picks, emulator=centres, **found)

    print(table("Distance from the emulator's ball position:", against_emulator))
    print(table("Distance from where the detector finds the ball in the real frame:", against_detector))
    print(f"  saved to {out}/one_step_ball.json")


if __name__ == "__main__":
    main()
