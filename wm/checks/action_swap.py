"""The action-swap test: does the paddle go where the action says?

    python -m wm.checks.action_swap --checkpoint checkpoints/pixel_v1/latest.pt
    python -m wm.checks.action_swap --checkpoint checkpoints/pixel_v1/step_0050000.pt --windows 2000

The test definition:

  * A trial is one window from the training set: 4 real frames in a row and the 3 real
    actions between them.
  * Only windows where the paddle in the newest real frame is at least WALL_MARGIN (10)
    columns from both walls are used, so the paddle has room to move either way.
  * The model samples the next frame twice, from the same 4 frames and the same static:
    once with LEFT as the newest action, once with RIGHT. Nothing else differs.
  * The gap is the paddle's centre column after RIGHT minus its centre column after LEFT.
    In the real game it is 10 columns, whatever the action before.
  * A window passes if the gap is at least MIN_GAP (5) columns. A window where the
    paddle cannot be found in either sampled frame fails.
  * The test passes if at least PASS_FRACTION (90%) of windows pass.

Besides the verdict this prints the average gap, how far the paddle moved from the
newest real frame under each action, and saves an image of the first few trials:
newest real frame, sampled frame after LEFT, sampled frame after RIGHT.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm import sampler, world
from wm.dataset import WindowDataset, to_uint8
from wm.env import LEFT, RIGHT
from wm.tools.frame_grid import make_grid, save_png
from wm.checks.paddle import find_paddle, room_to_move
from wm.train import CONTEXT

WALL_MARGIN = 10  # columns
MIN_GAP = 5.0  # columns
PASS_FRACTION = 0.9
REAL_GAP = 10.0  # measured on the dataset: -5 for LEFT, +5 for RIGHT, on top of what the action before carries over


def pick_windows(dataset: WindowDataset, count: int, seed: int, margin: int = WALL_MARGIN) -> np.ndarray:
    """`count` dataset indices, drawn at random, whose newest past frame has the paddle clear of both walls."""
    rng = np.random.default_rng(seed)
    picks: list[int] = []
    for index in rng.permutation(len(dataset)):
        start = int(dataset.starts[index])
        paddle = find_paddle(np.asarray(dataset.frames[start + CONTEXT - 1]))
        if paddle is not None and room_to_move(paddle) >= margin:
            picks.append(int(index))
            if len(picks) == count:
                break
    if len(picks) < count:
        raise ValueError(f"only {len(picks)} windows have the paddle {margin} columns from both walls; asked for {count}")
    return np.array(picks)


def paddle_centres(frames: torch.Tensor) -> np.ndarray:
    """Paddle centre column in each (3, 64, 64) frame of a batch, in [-1, 1]; nan where there is no paddle."""
    images = to_uint8(frames).permute(0, 2, 3, 1).cpu().numpy()
    found = [find_paddle(image) for image in images]
    return np.array([np.nan if paddle is None else paddle.centre for paddle in found])


@torch.no_grad()
def swap(unet, past_frames: torch.Tensor, actions: torch.Tensor, seed: int, rounds: int = sampler.ROUNDS):
    """Sample the next frame after LEFT and after RIGHT, from the same frames and the same static.

    past_frames (B, 4, 3, 64, 64), actions (B, 4): the newest action, actions[:, 3], is replaced.
    Returns the two batches of sampled frames, (B, 3, 64, 64) each.
    """
    sampled = []
    for action in (LEFT, RIGHT):
        swapped = actions.clone()
        swapped[:, -1] = action
        torch.manual_seed(seed)
        sampled.append(world.sample(unet, past_frames, swapped, rounds))
    return sampled[0], sampled[1]


def summarize(before: np.ndarray, after_left: np.ndarray, after_right: np.ndarray, min_gap: float = MIN_GAP) -> dict:
    """Turn paddle centres (nan = not found) into the test's numbers."""
    gap = after_right - after_left
    found = ~np.isnan(gap)
    passed = found & (gap >= min_gap)
    return {
        "windows": int(len(gap)),
        "passed_fraction": float(passed.mean()),
        "test_passes": bool(passed.mean() >= PASS_FRACTION),
        "paddle_found_fraction": float(found.mean()),
        "mean_gap": float(np.nanmean(gap)) if found.any() else float("nan"),
        "median_gap": float(np.nanmedian(gap)) if found.any() else float("nan"),
        "wrong_way_fraction": float((found & (gap < 0)).mean()),
        "mean_move_after_left": float(np.nanmean(after_left - before)) if found.any() else float("nan"),
        "mean_move_after_right": float(np.nanmean(after_right - before)) if found.any() else float("nan"),
    }


def run(unet, dataset: WindowDataset, windows: int, seed: int, rounds: int, batch_size: int, device: str):
    """The whole test. Returns (summary dict, a few example frames for the image)."""
    picks = pick_windows(dataset, windows, seed)
    before, after_left, after_right, examples = [], [], [], []
    for batch_number, first in enumerate(range(0, windows, batch_size)):
        items = [dataset[int(i)] for i in picks[first : first + batch_size]]
        past = torch.stack([item["frames"][:CONTEXT] for item in items]).to(device)
        actions = torch.stack([item["actions"] for item in items]).to(device)
        left_frames, right_frames = swap(unet, past, actions, seed + batch_number, rounds)
        before.append(paddle_centres(past[:, -1]))
        after_left.append(paddle_centres(left_frames))
        after_right.append(paddle_centres(right_frames))
        if batch_number == 0:
            examples = [past[:8, -1], left_frames[:8], right_frames[:8]]
    summary = summarize(np.concatenate(before), np.concatenate(after_left), np.concatenate(after_right))
    return summary, examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--windows", type=int, default=1000, help="number of trials")
    parser.add_argument("--rounds", type=int, default=sampler.ROUNDS, help="denoising rounds per frame")
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0, help="picks the windows and the static")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    unet, checkpoint = world.load_world_model(args.checkpoint, device)  # frames in, frames out, for a model of frames or of latents
    step = checkpoint["step"]
    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)

    summary, examples = run(unet, dataset, args.windows, args.seed, args.rounds, args.batch_size, device)
    summary.update(step=step, rounds=args.rounds, seed=args.seed, min_gap=MIN_GAP, wall_margin=WALL_MARGIN, pass_fraction=PASS_FRACTION)

    folder = Path(args.checkpoint).parent
    image = folder / f"action_swap_{step:07d}.png"
    rows = to_uint8(torch.cat(examples)).permute(0, 2, 3, 1).cpu().numpy()
    save_png(image, make_grid(rows, cols=8))
    (folder / f"action_swap_{step:07d}.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Action-swap test at update {step:,}: {summary['windows']:,} windows, {args.rounds} rounds, seed {args.seed}")
    print(f"  windows with a gap of at least {MIN_GAP:.0f} columns: {summary['passed_fraction'] * 100:.1f}%   (bar: {PASS_FRACTION * 100:.0f}%)")
    print(f"  gap, RIGHT minus LEFT: mean {summary['mean_gap']:.1f}, median {summary['median_gap']:.1f} columns   (real game: {REAL_GAP:.0f})")
    print(f"  paddle moved from the newest real frame: {summary['mean_move_after_left']:+.1f} after LEFT, {summary['mean_move_after_right']:+.1f} after RIGHT")
    print(f"  paddle found in both sampled frames: {summary['paddle_found_fraction'] * 100:.1f}%   moved the wrong way: {summary['wrong_way_fraction'] * 100:.1f}%")
    print(f"  {'PASS' if summary['test_passes'] else 'FAIL'}. Examples (real, after LEFT, after RIGHT) in {image}")


if __name__ == "__main__":
    main()
