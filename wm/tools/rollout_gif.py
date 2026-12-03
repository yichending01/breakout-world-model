"""Roll a trained world model out and save a GIF of it beside the real game.

    python -m wm.tools.rollout_gif --checkpoint checkpoints/pixel_v1/latest.pt
    python -m wm.tools.rollout_gif --checkpoint checkpoints/pixel_v1/step_0050000.pt --steps 150 --count 6
    python -m wm.tools.rollout_gif --checkpoint checkpoints/pixel_v1/latest.pt --device cpu   # leave the GPU to a training run

Each column is one recorded clip from the dataset. The model is given the clip's first
4 frames and its actions, and from then on only sees its own frames. The top row is
what the real game showed, the bottom row is the model.

The default of 75 steps is about 5 seconds of play. The same --seed gives the same clips 
and the same starting static, so two checkpoints can be compared frame by frame. The GIF 
is written next to the checkpoint unless --out is given.
"""

import argparse
from pathlib import Path

import torch

from wm import world
from wm.dataset import WindowDataset, rollout_clips, to_uint8
from wm.tools.gif import comparison_frames, save_gif
from wm.train import CONTEXT


def to_images(frames: torch.Tensor):
    """(N, T, 3, H, W) float in [-1, 1] -> (N, T, H, W, 3) uint8 on the CPU."""
    return to_uint8(frames).permute(0, 1, 3, 4, 2).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--steps", type=int, default=75, help="generated frames per clip; 75 is about 5 seconds")
    parser.add_argument("--count", type=int, default=4, help="number of clips, one column each")
    parser.add_argument("--seed", type=int, default=0, help="picks the clips and the starting static")
    parser.add_argument("--scale", type=int, default=3, help="each 64x64 frame is enlarged this many times")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--feedback", choices=world.FEEDBACKS, default=None,
                        help="what happens to a generated frame before it becomes history: tidied (rounded to 8-bit; for a model of "
                             "latents, decoded, rounded and encoded again) or straight. Default: tidied for frames, straight for latents")
    parser.add_argument("--out", default=None, help="default: rollout_<step>_<steps>steps_seed<seed>.gif next to the checkpoint")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    unet, checkpoint = world.load_world_model(args.checkpoint, device, feedback=args.feedback)
    step = checkpoint["step"]

    dataset = WindowDataset(args.data, context=CONTEXT, in_memory=False)
    frames, actions = rollout_clips(dataset, args.steps, args.count, seed=args.seed)
    frames, actions = frames.to(device), actions.to(device)

    torch.manual_seed(args.seed)
    generated = world.rollout(unet, frames[:, :CONTEXT], actions)  # (count, steps, 3, 64, 64)

    gif = comparison_frames(to_images(frames[:, :CONTEXT]), to_images(frames[:, CONTEXT:]), to_images(generated), args.scale)
    out = args.out or str(Path(args.checkpoint).parent / f"rollout_{step:07d}_{args.steps}steps_seed{args.seed}{unet.suffix}.gif")
    save_gif(out, gif)
    print(f"Saved {args.count} rollouts of {args.steps} steps from update {step:,} (seed {args.seed}) to {out}")


if __name__ == "__main__":
    main()
