"""Generate frames from pure static with a trained checkpoint and save them as one image.

    python -m wm.sample_grid --checkpoint checkpoints/single_frame/step_0100000.pt
    python -m wm.sample_grid --checkpoint checkpoints/single_frame/step_0010000.pt --rounds 10

The image is written next to the checkpoint unless --out is given. The same
--seed gives the same starting static, so two checkpoints or two round counts
can be compared frame by frame.
"""

import argparse
from pathlib import Path

import torch

from wm import sampler
from wm.dataset import to_uint8
from wm.frame_grid import make_grid, save_png
from wm.train import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=sampler.ROUNDS, help="denoising rounds per frame")
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default: samples_<step>_<rounds>rounds.png next to the checkpoint")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    unet, checkpoint = load_checkpoint(args.checkpoint, device)
    step = checkpoint["step"]

    torch.manual_seed(args.seed)
    frames = sampler.sample(unet, args.count, device, args.rounds)

    out = args.out or str(Path(args.checkpoint).parent / f"samples_{step:07d}_{args.rounds}rounds.png")
    save_png(out, make_grid(to_uint8(frames).permute(0, 2, 3, 1).cpu().numpy(), cols=args.cols))
    print(f"Saved {args.count} samples from update {step:,} ({args.rounds} rounds, seed {args.seed}) to {out}")


if __name__ == "__main__":
    main()
