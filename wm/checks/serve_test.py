"""The serve test: with no ball on screen, does FIRE bring one, and does doing nothing bring none?

    python -m wm.checks.serve_test --checkpoint checkpoints/pixel_v1/latest.pt
    python -m wm.checks.serve_test --checkpoint checkpoints/pixel_v1/step_0050000.pt --windows 1000

The definition:

  * A trial is one window from the training set whose 4 frames all have no ball in play
    (recorded by the emulator), with the 3 real actions between them.
  * The model rolls out HOLD (10) steps from that window twice, from the same static:
    once with FIRE held as the new action, once with NO-OP held.
  * A ball counts as present in a generated frame if the ball detector finds one.
  * Two numbers are reported:
      served     share of windows with a ball on the first step after FIRE
      invented   share of windows with a ball on any of the 10 steps of NO-OP
    In the real game these are 100% and 0%: a ball is in play one step after every FIRE
    pressed with no ball, and never appears unasked.

It also prints the other two combinations (a ball within 10 steps of FIRE held, and on
the first step of NO-OP). A model that will not serve leaves the player stuck after a
lost ball; a model that invents balls keeps play going for the wrong reason.

Written next to the checkpoint: serve_test_<step>.json, and serve_test_<step>.png with
the first few trials (newest real frame, first frame after FIRE, first frame after NO-OP).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm import world
from wm.checks.ball import detect_ball
from wm.dataset import WindowDataset, to_uint8
from wm.env import FIRE, NOOP
from wm.tools.frame_grid import make_grid, save_png
from wm.train import CONTEXT

HOLD = 10  # steps the action is held
WINDOWS = 500


def pick_windows(dataset: WindowDataset, ball_xy: np.ndarray, count: int, seed: int) -> np.ndarray:
    """`count` dataset indices, drawn at random, whose 4 past frames all have no ball in play."""
    no_ball = ball_xy[:, 1] < 0
    starts = dataset.starts
    empty = np.all([no_ball[starts + k] for k in range(CONTEXT)], axis=0)
    candidates = np.nonzero(empty)[0]
    if len(candidates) < count:
        raise ValueError(f"only {len(candidates)} windows have no ball in any of their {CONTEXT} frames; asked for {count}")
    return np.sort(np.random.default_rng(seed).choice(candidates, size=count, replace=False))


def ball_found(frames: torch.Tensor) -> np.ndarray:
    """Whether the detector finds a ball in each frame of a (B, T, 3, 64, 64) stack in [-1, 1]. Returns (B, T)."""
    images = to_uint8(frames).permute(0, 1, 3, 4, 2).cpu().numpy()
    return np.array([[detect_ball(image) is not None for image in clip] for clip in images])


@torch.no_grad()
def hold(unet, past_frames: torch.Tensor, actions: torch.Tensor, action: int, seed: int, steps: int = HOLD) -> torch.Tensor:
    """Roll out `steps` frames with `action` held, after the 3 real history actions. Returns (B, steps, 3, 64, 64)."""
    held = torch.full((len(actions), steps), action, dtype=actions.dtype, device=actions.device)
    sequence = torch.cat([actions[:, : CONTEXT - 1], held], dim=1)
    torch.manual_seed(seed)
    return world.rollout(unet, past_frames, sequence)


def summarize(after_fire: np.ndarray, after_noop: np.ndarray) -> dict:
    """after_fire and after_noop are (N, HOLD) bool: ball found at each step."""
    return {
        "windows": int(len(after_fire)),
        "served": float(after_fire[:, 0].mean()),
        "invented": float(after_noop.any(axis=1).mean()),
        "ball_within_hold_of_fire": float(after_fire.any(axis=1).mean()),
        "ball_on_first_step_of_noop": float(after_noop[:, 0].mean()),
        "ball_still_there_at_last_step_of_fire": float(after_fire[:, -1].mean()),
    }


def run(unet, dataset: WindowDataset, ball_xy: np.ndarray, windows: int, seed: int, batch_size: int, device: str):
    """The whole test. Returns (summary dict, a few example frames for the image)."""
    picks = pick_windows(dataset, ball_xy, windows, seed)
    after_fire, after_noop, examples = [], [], []
    for batch_number, first in enumerate(range(0, windows, batch_size)):
        items = [dataset[int(i)] for i in picks[first : first + batch_size]]
        past = torch.stack([item["frames"][:CONTEXT] for item in items]).to(device)
        actions = torch.stack([item["actions"] for item in items]).to(device)
        fired = hold(unet, past, actions, FIRE, seed + batch_number)
        waited = hold(unet, past, actions, NOOP, seed + batch_number)
        after_fire.append(ball_found(fired))
        after_noop.append(ball_found(waited))
        if batch_number == 0:
            examples = [past[:8, -1], fired[:8, 0], waited[:8, 0]]
    return summarize(np.concatenate(after_fire), np.concatenate(after_noop)), examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--windows", type=int, default=WINDOWS, help="number of trials")
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0, help="picks the windows and the static")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--feedback", choices=world.FEEDBACKS, default=None,
                        help="what happens to a generated frame before it becomes history: tidied (rounded to 8-bit; for a model of "
                             "latents, decoded, rounded and encoded again) or straight. Default: tidied for frames, straight for latents")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    unet, checkpoint = world.load_world_model(args.checkpoint, device, feedback=args.feedback)
    step = checkpoint["step"]
    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)
    ball_xy = np.load(Path(args.data) / "ball_xy.npy")

    summary, examples = run(unet, dataset, ball_xy, args.windows, args.seed, args.batch_size, device)
    summary.update(step=step, seed=args.seed, hold=HOLD)

    folder = Path(args.checkpoint).parent
    image = folder / f"serve_test_{step:07d}{unet.suffix}.png"
    rows = to_uint8(torch.cat(examples)).permute(0, 2, 3, 1).cpu().numpy()
    save_png(image, make_grid(rows, cols=8))
    summary["feedback"] = unet.feedback
    (folder / f"serve_test_{step:07d}{unet.suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Serve test at update {step:,}: {summary['windows']:,} windows with no ball, seed {args.seed}, feedback {unet.feedback}")
    print(f"  served:   a ball on the first step after FIRE          {summary['served'] * 100:5.1f}%   (real game: 100%)")
    print(f"  invented: a ball within {HOLD} steps of NO-OP              {summary['invented'] * 100:5.1f}%   (real game: 0%)")
    print(f"  also: a ball within {HOLD} steps of FIRE held {summary['ball_within_hold_of_fire'] * 100:.1f}%, on the first step of NO-OP "
          f"{summary['ball_on_first_step_of_noop'] * 100:.1f}%, still there at step {HOLD} of FIRE {summary['ball_still_there_at_last_step_of_fire'] * 100:.1f}%")
    print(f"  examples (newest real frame, after FIRE, after NO-OP) in {image}")


if __name__ == "__main__":
    main()
