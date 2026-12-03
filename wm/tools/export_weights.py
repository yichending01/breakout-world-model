"""Write the weights of a trained model to a small file that is safe to share.

    python -m wm.tools.export_weights --checkpoint checkpoints/pixel_v2/step_0500000.pt --out breakout_world_model.pt

A training checkpoint is 51 MB: it holds the raw weights, their running average and the
optimizer's state. Playing or checking the model needs only one set of weights, which is
13 MB. The exported file holds the averaged weights (or the raw ones with --weights raw),
the settings needed to rebuild the U-Net, and the update count. It contains nothing but
tensors and plain values, so `torch.load(..., weights_only=True)` can read it and it
cannot run code when loaded. Every script that takes --checkpoint accepts it; training
cannot resume from it.

    python -m wm.tools.export_weights --checkpoint checkpoints/latent_v1/latest.pt --out breakout_world_model_latent.pt

A model of latents is no use without the autoencoder that made its latents, so its exported
file also holds that autoencoder's weights and settings (2.4 MB more) and the description of
the latents, including the spread the latent scale needs. The file then works on its own:
nothing has to be at the path the training checkpoint pointed to.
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
    latents = checkpoint.get("latents")
    if latents:
        exported["latents"] = dict(latents)
        if "autoencoder" in checkpoint:  # already an exported file: carry its autoencoder along
            exported["autoencoder"] = checkpoint["autoencoder"]
            exported["autoencoder_settings"] = dict(checkpoint["autoencoder_settings"])
        else:
            from wm.train_autoencoder import load_autoencoder  # here, not at the top: that module imports wm.train

            autoencoder, saved = load_autoencoder(latents["autoencoder"], "cpu")
            exported["autoencoder"] = autoencoder.state_dict()
            exported["autoencoder_settings"] = dict(saved["autoencoder_settings"])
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
    if "autoencoder" in exported:
        print(f"  with the autoencoder from {exported['latents']['autoencoder']} and the latents' spread, {exported['latents']['spread']:.4f}")


if __name__ == "__main__":
    main()
