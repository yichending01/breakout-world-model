"""Sample next frames with a trained checkpoint and save them beside what the real game showed.

    python -m wm.tools.sample_grid --checkpoint checkpoints/pixel_v1/latest.pt
    python -m wm.tools.sample_grid --checkpoint checkpoints/pixel_v1/step_0050000.pt --rounds 10

One column per window from the dataset, three rows:
    1  the frame before (the newest of the 4 past frames the model is given)
    2  the real next frame
    3  the next frame sampled from pure static, given the 4 past frames and 4 past actions

Each sample is one step, not a rollout: the model always starts from real frames here.
The image is written next to the checkpoint unless --out is given. The same --seed gives
the same windows and the same starting static, so two checkpoints or two round counts
can be compared frame by frame.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from wm import sampler, world
from wm.dataset import WindowDataset, to_uint8
from wm.tools.frame_grid import make_grid, save_png
from wm.train import CONTEXT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--count", type=int, default=8, help="number of windows, one column each")
    parser.add_argument("--rounds", type=int, default=sampler.ROUNDS, help="denoising rounds per frame")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default: samples_<step>_<rounds>rounds.png next to the checkpoint")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    unet, checkpoint = world.load_world_model(args.checkpoint, device)  # frames in, frames out, for a model of frames or of latents
    step = checkpoint["step"]

    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)
    picks = np.sort(np.random.default_rng(args.seed).choice(len(dataset), size=args.count, replace=False))
    items = [dataset[int(i)] for i in picks]
    frames = torch.stack([item["frames"] for item in items]).to(device)  # (count, 5, 3, 64, 64)
    actions = torch.stack([item["actions"] for item in items]).to(device)  # (count, 4)
    past, real_next = frames[:, :-1], frames[:, -1]

    torch.manual_seed(args.seed)
    sampled = world.sample(unet, past, actions, args.rounds)

    rows = torch.cat([past[:, -1], real_next, sampled])
    out = args.out or str(Path(args.checkpoint).parent / f"samples_{step:07d}_{args.rounds}rounds.png")
    save_png(out, make_grid(to_uint8(rows).permute(0, 2, 3, 1).cpu().numpy(), cols=args.count))
    print(f"Saved {args.count} next-frame samples from update {step:,} ({args.rounds} rounds, seed {args.seed}) to {out}")


if __name__ == "__main__":
    main()
