"""Ball survival: at 1, 3 and 5 seconds into a rollout, where is the model's ball?

    python -m wm.checks.ball_survival --checkpoint checkpoints/pixel_v1/latest.pt
    python -m wm.checks.ball_survival --checkpoint checkpoints/pixel_v1/step_0050000.pt --clips 256

The definition:

  * A clip is a recorded stretch of play: 4 real start frames, then 75 more steps of real
    actions and real frames. The model is given the start frames and the actions and
    rolls out. CLIPS (1,024) clips are drawn at random, half from skilled episodes and
    half from mixed ones, as for the drift curve.
  * The ball is looked for with the same detector in real and generated frames.
  * At steps 15, 45 and 75 (1, 3 and 5 seconds), on clips where the real game has a
    ball in play at that step, the generated frame is put in one of four states:
      on track    a ball within ON_TRACK (3) pixels of the recorded ball
      elsewhere   a ball somewhere else that moves like a ball
      stray       something the detector fires on that does not move like a ball
      no ball     nothing found
    "Moves like a ball" means it belongs to 3 or more detections in a row, each 1 to 8
    pixels from the last; the real ball moves 1.2 to 5.4 pixels a step. A stuck dot and
    random speckle both fail it.
  * The real game's own score with the same detector is reported as the reference. It
    is about 96%, not 100%, because a ball passing over bricks cannot be seen. The real
    frames are also put in the other three states, saved as real_game_elsewhere,
    real_game_stray and real_game_no_ball, so the rest of the 100% is accounted for.

How to read it: the 1-second column is the model's own doing. By 5 seconds "no ball"
also contains ordinary misses: the recorded actions steer the paddle towards the real
ball, so once the model's ball has left that path the paddle is not there to catch it.

Written next to the checkpoint, or in --out: ball_survival_<step>.json. With --every-step
the same four shares are also saved for every step from 1 to 75, as ball_survival_steps_<step>.json,
which shows whether two models part at once or drift apart.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm import world
from wm.checks.ball import detect_ball
from wm.dataset import CONTEXT, WindowDataset, clips_at, to_uint8
from wm.checks.drift import pick_clips
from wm.env import BALL_HEIGHT, BALL_WIDTH, FPS, raw_to_small

HORIZONS = (15, 45, 75)  # steps: 1, 3 and 5 seconds
CLIPS = 1024
ON_TRACK = 3.0  # pixels between the model's ball and the recorded ball
MIN_STEP, MAX_STEP = 1.0, 8.0  # pixels a ball may move from one frame to the next
MIN_RUN = 3  # detections in a row that make a moving ball
STATES = ("on_track", "elsewhere", "stray", "no_ball")
# The same states for the real frames. "On track" keeps the name it has always been saved under.
REAL_STATES = {"on_track": "real_game_ball_found", "elsewhere": "real_game_elsewhere", "stray": "real_game_stray", "no_ball": "real_game_no_ball"}


def recorded_centres(ball_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recorded ball positions (..., 2), raw-screen top-left (x, y) with -1 for no ball, as 64x64 (row, col) centres.

    Returns (centres (..., 2), has_ball (...)). Centres are nan where there is no ball.
    """
    has_ball = ball_xy[..., 1] >= 0
    row, col = raw_to_small(ball_xy[..., 0] + BALL_WIDTH / 2, ball_xy[..., 1] + BALL_HEIGHT / 2)
    centres = np.stack([row, col], axis=-1).astype(np.float64)
    centres[~has_ball] = np.nan
    return centres, has_ball


def ball_positions(images: np.ndarray) -> np.ndarray:
    """The detector's (row, col) for every frame of an (N, T, 64, 64, 3) uint8 stack; nan where it finds nothing."""
    positions = np.full(images.shape[:2] + (2,), np.nan)
    for n in range(images.shape[0]):
        for t in range(images.shape[1]):
            found = detect_ball(images[n, t])
            if found is not None:
                positions[n, t] = found
    return positions


def moving_like_a_ball(positions: np.ndarray) -> np.ndarray:
    """True where a detection belongs to MIN_RUN or more in a row, each MIN_STEP to MAX_STEP pixels from the last.

    positions is (N, T, 2) with nan for no detection. Returns (N, T).
    """
    found = ~np.isnan(positions[..., 0])
    moved = np.linalg.norm(positions[:, 1:] - positions[:, :-1], axis=-1)
    with np.errstate(invalid="ignore"):
        linked = found[:, 1:] & found[:, :-1] & (moved >= MIN_STEP) & (moved <= MAX_STEP)  # frame t to frame t + 1
    moving = np.zeros_like(found)
    for n in range(found.shape[0]):
        t = 0
        while t < linked.shape[1]:
            if not linked[n, t]:
                t += 1
                continue
            first = t
            while t < linked.shape[1] and linked[n, t]:
                t += 1
            if t - first + 1 >= MIN_RUN:  # t - first links join t - first + 1 detections
                moving[n, first : t + 1] = True
    return moving


def ball_states(positions: np.ndarray, real_centres: np.ndarray) -> dict[str, np.ndarray]:
    """Put every frame in one of the four states. Each value is a bool array (N, T)."""
    found = ~np.isnan(positions[..., 0])
    with np.errstate(invalid="ignore"):
        near = found & (np.linalg.norm(positions - real_centres, axis=-1) <= ON_TRACK)
    moving = moving_like_a_ball(positions)
    return {
        "on_track": near,
        "elsewhere": found & ~near & moving,
        "stray": found & ~near & ~moving,
        "no_ball": ~found,
    }


def summarize(model: np.ndarray, real: np.ndarray, real_centres: np.ndarray, has_ball: np.ndarray, horizons=HORIZONS) -> dict:
    """Shares of each state at each horizon, over the clips where the real game has a ball at that step.

    model and real are detector positions (N, T, 2) for the generated and the real frames.
    """
    states = ball_states(model, real_centres)
    real_states = ball_states(real, real_centres)
    summary = {}
    for step in horizons:
        counted = has_ball[:, step - 1]
        entry = {"seconds": round(step / FPS, 1), "clips_counted": int(counted.sum())}
        entry.update({saved_as: float(real_states[name][:, step - 1][counted].mean()) for name, saved_as in REAL_STATES.items()})
        entry.update({name: float(states[name][:, step - 1][counted].mean()) for name in STATES})
        summary[str(step)] = entry
    return summary


def every_step(model: np.ndarray, real: np.ndarray, real_centres: np.ndarray, has_ball: np.ndarray) -> dict:
    """The same shares as `summarize`, at every step: lists of length T, with the step numbers and clips counted."""
    steps = list(range(1, model.shape[1] + 1))
    summary = summarize(model, real, real_centres, has_ball, horizons=steps)
    series = {"step": steps, "clips_counted": [summary[str(step)]["clips_counted"] for step in steps]}
    for name in tuple(REAL_STATES.values()) + STATES:
        series[name] = [summary[str(step)][name] for step in steps]
    return series


@torch.no_grad()
def run(unet, dataset: WindowDataset, skilled_frames: np.ndarray, ball_xy: np.ndarray, count: int, seed: int, batch_size: int, device: str):
    """Roll out `count` clips of the longest horizon. Returns (model positions, real positions, recorded centres, has_ball)."""
    steps = max(HORIZONS)
    picks, _ = pick_clips(dataset, skilled_frames, steps, count, seed)
    model, real = [], []
    for batch_number, first in enumerate(range(0, count, batch_size)):
        batch = picks[first : first + batch_size]
        frames, actions = clips_at(dataset, batch, steps)
        torch.manual_seed(seed + batch_number)
        generated = world.rollout(unet, frames[:, :CONTEXT].to(device), actions.to(device))
        as_images = lambda x: to_uint8(x).permute(0, 1, 3, 4, 2).cpu().numpy()
        model.append(ball_positions(as_images(generated)))
        real.append(ball_positions(as_images(frames[:, CONTEXT:])))
        print(f"  clips {first + len(batch):>5} of {count}", flush=True)
    recorded = np.stack([ball_xy[start + CONTEXT : start + CONTEXT + steps] for start in picks])
    centres, has_ball = recorded_centres(recorded)
    return np.concatenate(model), np.concatenate(real), centres, has_ball


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--clips", type=int, default=CLIPS, help="number of rollouts, half skilled and half mixed")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0, help="picks the clips and the static")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--feedback", choices=world.FEEDBACKS, default=None,
                        help="what happens to a generated frame before it becomes history: tidied (rounded to 8-bit; for a model of "
                             "latents, decoded, rounded and encoded again) or straight. Default: tidied for frames, straight for latents")
    parser.add_argument("--every-step", action="store_true", help="also save the shares at every step, as ball_survival_steps_<step>.json")
    parser.add_argument("--out", default=None, help="folder for the result files; default: next to the checkpoint")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    unet, checkpoint = world.load_world_model(args.checkpoint, device, feedback=args.feedback)
    step = checkpoint["step"]
    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)
    skilled_frames = np.load(Path(args.data) / "skilled_episode.npy")
    ball_xy = np.load(Path(args.data) / "ball_xy.npy")

    print(f"Ball survival at update {step:,}: {args.clips} clips of {max(HORIZONS)} steps, seed {args.seed}, feedback {unet.feedback}")
    model, real, centres, has_ball = run(unet, dataset, skilled_frames, ball_xy, args.clips, args.seed, args.batch_size, device)
    summary = summarize(model, real, centres, has_ball)

    folder = Path(args.out) if args.out else Path(args.checkpoint).parent
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"ball_survival_{step:07d}{unet.suffix}.json"
    header = {"step": step, "seed": args.seed, "clips": args.clips, "feedback": unet.feedback, "data": args.data}
    out.write_text(json.dumps({**header, "horizons": summary}, indent=2) + "\n")
    if args.every_step:
        steps_out = folder / f"ball_survival_steps_{step:07d}{unet.suffix}.json"
        steps_out.write_text(json.dumps({**header, "every_step": every_step(model, real, centres, has_ball)}) + "\n")

    labels = {"on_track": "on the real ball's track", "elsewhere": "a ball somewhere else", "stray": "stray hit, not a ball", "no_ball": "no ball"}
    print(f"  {'':<28}" + "".join(f"{entry['seconds']:g} s".rjust(9) for entry in summary.values()))
    print(f"  {'real game: ball found':<28}" + "".join(f"{entry['real_game_ball_found'] * 100:8.1f}%" for entry in summary.values()))
    for name in STATES:
        print(f"  {labels[name]:<28}" + "".join(f"{entry[name] * 100:8.1f}%" for entry in summary.values()))
    print(f"  {'clips counted':<28}" + "".join(f"{entry['clips_counted']:>9}" for entry in summary.values()))
    print(f"  saved to {out}")


if __name__ == "__main__":
    main()
