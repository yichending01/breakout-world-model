"""Write the weights of a trained model to a small file that is safe to share.

    python -m wm.export_weights --checkpoint checkpoints/pixel_v2/step_0500000.pt --out breakout_world_model.pt

A training checkpoint is 51 MB: it holds the raw weights, their running average and the
optimizer's state. Playing or checking the model needs only one set of weights, which is
13 MB. The exported file holds the averaged weights (or the raw ones with --weights raw),
the settings needed to rebuild the U-Net, and the update count. It contains nothing but
tensors and plain values, so `torch.load(..., weights_only=True)` can read it and it
cannot run code when loaded. Every script that takes --checkpoint accepts it; training
cannot resume from it.
"""

import argparse
from pathlib import Path

import torch

from wm.train import load_checkpoint


def export_weights(checkpoint_path: str | Path, out: str | Path, weights: str = "average") -> dict:
    """Save one set of weights from the checkpoint at `checkpoint_path` to `out`. Returns what was saved."""
    unet, checkpoint = load_checkpoint(checkpoint_path, "cpu", weights=weights)
    exported = {
        "step": int(checkpoint["step"]),
        "unet": unet.state_dict(),
        "unet_settings": dict(checkpoint["unet_settings"]),
        "weights": checkpoint["weights_loaded"],
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, out)
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", choices=("average", "raw"), default="average")
    args = parser.parse_args()

    exported = export_weights(args.checkpoint, args.out, args.weights)
    size = Path(args.out).stat().st_size / 1e6
    print(f"Saved the {exported['weights']} weights of update {exported['step']:,} to {args.out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
