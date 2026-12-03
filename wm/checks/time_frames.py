"""Time how long a trained world model takes to make one frame, one at a time, as the playable demo does.

    python -m wm.checks.time_frames --checkpoint checkpoints/pixel_v2/latest.pt
    python -m wm.checks.time_frames --checkpoint checkpoints/latent_v1/latest.pt --feedback tidied
    python -m wm.checks.time_frames --checkpoint checkpoints/latent_v1/latest.pt --device cpu

One frame is one call of the model's step: 3 denoising rounds, the feedback, and for a model
of latents the decoder that turns the new latent into a picture. Encoding the 4 start frames
happens once, before the clock starts. Real time at frame-skip 4 is 15 frames a second, 66.7 ms
a frame.

Written next to the checkpoint: time_frames_<step>_<device>.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from wm import world
from wm.dataset import WindowDataset
from wm.train import CONTEXT


def time_frames(model, frames: torch.Tensor, actions: torch.Tensor, steps: int, warmup: int = 10) -> np.ndarray:
    """Milliseconds for each of `steps` single frames, after `warmup` frames that are not counted.

    frames is (1, 4, 3, 64, 64) and actions (1, 4): the same actions are held for every frame.
    """
    on_gpu = frames.is_cuda
    window = model.start(frames)
    times = []
    for i in range(warmup + steps):
        if on_gpu:
            torch.cuda.synchronize()  # GPU calls return before the work is done; without this the clock stops early
        start = time.perf_counter()
        _, window = model.step(window, actions)
        if on_gpu:
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return np.array(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--steps", type=int, default=300, help="frames timed")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--feedback", choices=world.FEEDBACKS, default=None,
                        help="tidied or straight; default: tidied for frames, straight for latents (see wm.world)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = world.load_world_model(args.checkpoint, device, feedback=args.feedback)
    step = checkpoint["step"]
    item = WindowDataset(args.data, context=CONTEXT, in_memory=False)[0]
    frames, actions = item["frames"][None, :CONTEXT].to(device), item["actions"][None].to(device)

    times = time_frames(model, frames, actions, args.steps)
    summary = {
        "step": step,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "kind": "latents" if model.latent else "frames",
        "feedback": model.feedback,
        "frames_timed": args.steps,
        "median_ms": float(np.median(times)),
        "mean_ms": float(times.mean()),
        "slowest_tenth_ms": float(np.percentile(times, 90)),
    }
    out = Path(args.checkpoint).parent / f"time_frames_{step:07d}_{device}{model.suffix}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"One frame at update {step:,} on {summary['device']}, a model of {summary['kind']}, feedback {model.feedback}: "
          f"median {summary['median_ms']:.1f} ms, mean {summary['mean_ms']:.1f} ms, slowest tenth above {summary['slowest_tenth_ms']:.1f} ms")
    print(f"  saved to {out}")


if __name__ == "__main__":
    main()
