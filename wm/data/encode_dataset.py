"""Encode a collected dataset with a trained autoencoder: one latent per frame, saved once.

    python -m wm.data.encode_dataset --autoencoder checkpoints/ae_v4/latest.pt --data data/breakout

Written next to frames.npy, named after the autoencoder's run folder (here "ae_v4"):
    latents_ae_v4.npy    (N, 4, 16, 16) float32, exactly as the encoder returns them: not scaled
    latents_ae_v4.json   which autoencoder made them, and what the latents look like:
                           spread            standard deviation over every number in the file
                           mean              mean over every number
                           channel_spread    standard deviation of each of the latent's channels
                           channel_mean      mean of each channel

The spread is what the latent scale is worked out from: the diffusion code assumes clean
data with a spread of edm.SIGMA_DATA (0.5), and latents come out with whatever spread the
autoencoder's training gave them. The numbers are measured over this dataset, so encode the
training data first and reuse its spread for any other dataset.

latents[i] is the latent of frames[i], so actions.npy and episode_ids.npy line up with the
latents exactly as they do with the frames.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm.dataset import latent_paths, to_model_range
from wm.train_autoencoder import load_autoencoder


@torch.no_grad()
def encode_dataset(autoencoder_path: str | Path, data_dir: str | Path, name: str | None = None, batch_size: int = 500, device: str | None = None) -> dict:
    """Encode every frame in `data_dir`. Returns the description that is also written as JSON."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    autoencoder_path = Path(autoencoder_path)
    name = name or autoencoder_path.parent.name
    autoencoder, checkpoint = load_autoencoder(autoencoder_path, device)
    frames = np.load(Path(data_dir) / "frames.npy", mmap_mode="r")
    latents_path, info_path = latent_paths(data_dir, name)

    first = autoencoder.encode(to_model_range(torch.from_numpy(np.array(frames[:1])).to(device).permute(0, 3, 1, 2)))
    shape = (len(frames), *first.shape[1:])
    out = np.lib.format.open_memmap(latents_path, mode="w+", dtype=np.float32, shape=shape)

    # Running sums in float64, so the mean and spread of 300 million numbers are exact enough.
    channels = shape[1]
    total, total_sq = np.zeros(channels), np.zeros(channels)
    for start in range(0, len(frames), batch_size):
        batch = to_model_range(torch.from_numpy(np.array(frames[start : start + batch_size])).to(device).permute(0, 3, 1, 2))
        latents = autoencoder.encode(batch).float()
        out[start : start + len(batch)] = latents.cpu().numpy()
        as_double = latents.double()
        total += as_double.sum(dim=(0, 2, 3)).cpu().numpy()
        total_sq += (as_double**2).sum(dim=(0, 2, 3)).cpu().numpy()
    out.flush()

    per_channel = shape[0] * shape[2] * shape[3]
    channel_mean = total / per_channel
    channel_spread = np.sqrt(total_sq / per_channel - channel_mean**2)
    mean = total.sum() / (per_channel * channels)
    spread = np.sqrt(total_sq.sum() / (per_channel * channels) - mean**2)
    info = {
        "name": name,
        "autoencoder": str(autoencoder_path),
        "autoencoder_step": int(checkpoint["step"]),
        "autoencoder_settings": checkpoint["autoencoder_settings"],
        "frames": int(shape[0]),
        "latent_shape": [int(n) for n in shape[1:]],
        "spread": float(spread),
        "mean": float(mean),
        "channel_spread": [float(v) for v in channel_spread],
        "channel_mean": [float(v) for v in channel_mean],
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--autoencoder", required=True, help="an autoencoder checkpoint, such as checkpoints/ae_v4/latest.pt")
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--name", default=None, help="name for the latents; default: the autoencoder's run folder")
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    info = encode_dataset(args.autoencoder, args.data, args.name, args.batch_size)
    latents_path, info_path = latent_paths(args.data, info["name"])
    print(f"Encoded {info['frames']:,} frames with {info['autoencoder']} (update {info['autoencoder_step']:,})")
    print(f"  latent shape {tuple(info['latent_shape'])}, spread {info['spread']:.4f}, mean {info['mean']:.4f}")
    print(f"  per channel: spread {[round(v, 3) for v in info['channel_spread']]}, mean {[round(v, 3) for v in info['channel_mean']]}")
    print(f"  saved {latents_path} and {info_path}")


if __name__ == "__main__":
    main()
