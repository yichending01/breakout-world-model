"""Average the weights of several checkpoints from one run into a new checkpoint.

    python -m wm.tools.average_checkpoints --run pixel_v1 --first 210000 --last 250000 --out-run pixel_v1_avg

With a constant learning rate the weights keep moving to the end of training, and a
behaviour the data shows rarely (serving a ball, about one window in 200) swings from
one checkpoint to the next. Averaging the weights of checkpoints that are close
together cancels much of that movement. This is stochastic weight averaging, done
after the fact on checkpoints that already exist.

The result is written to checkpoints/<out-run>/step_<last>.pt, in its own folder so
that the check scripts, which name their output by step, do not overwrite the results
of the single checkpoints. It holds weights only: it can be sampled from and checked,
but training cannot resume from it.
"""

import argparse
from pathlib import Path

import torch

from wm.train import build_unet, require_world_model


def average_weights(unet: torch.nn.Module, state_dicts: list[dict]) -> dict:
    """The mean of each trained weight over `state_dicts`. Fixed buffers are copied from the last one."""
    trained = {name for name, _ in unet.named_parameters()}
    averaged = {}
    for name, last in state_dicts[-1].items():
        if name in trained:
            averaged[name] = torch.stack([state[name].float() for state in state_dicts]).mean(dim=0).to(last.dtype)
        else:
            averaged[name] = last.clone()
    return averaged


def average_checkpoints(paths: list[Path], out: Path) -> dict:
    """Average the U-Net weights of the checkpoints at `paths` and save the result at `out`."""
    checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    for checkpoint, path in zip(checkpoints, paths):
        require_world_model(checkpoint, path)
    settings = checkpoints[-1]["unet_settings"]
    if any(checkpoint["unet_settings"] != settings for checkpoint in checkpoints):
        raise SystemExit("The checkpoints do not all hold the same U-Net; they cannot be averaged.")
    latents = checkpoints[-1].get("latents")  # None for a model of frames
    if any(checkpoint.get("latents") != latents for checkpoint in checkpoints):
        raise SystemExit("The checkpoints were not all trained on the same latents; they cannot be averaged.")
    unet = build_unet(settings)
    result = {
        "step": checkpoints[-1]["step"],
        "unet": average_weights(unet, [checkpoint["unet"] for checkpoint in checkpoints]),
        "unet_settings": settings,
        "latents": latents,
        "averaged_from": [checkpoint["step"] for checkpoint in checkpoints],
    }
    unet.load_state_dict(result["unet"])  # fails loudly if anything is missing or the wrong shape
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="the run whose checkpoints are averaged")
    parser.add_argument("--first", type=int, required=True, help="first update to include")
    parser.add_argument("--last", type=int, required=True, help="last update to include")
    parser.add_argument("--out-run", required=True, help="name of the folder the averaged checkpoint goes in")
    parser.add_argument("--checkpoints", default="checkpoints")
    args = parser.parse_args()

    folder = Path(args.checkpoints) / args.run
    paths = [path for path in sorted(folder.glob("step_*.pt")) if args.first <= int(path.stem.split("_")[1]) <= args.last]
    if len(paths) < 2:
        raise SystemExit(f"Found {len(paths)} checkpoints between {args.first:,} and {args.last:,} in {folder}; need at least 2.")
    out = Path(args.checkpoints) / args.out_run / f"step_{args.last:07d}.pt"
    if out.exists():
        raise SystemExit(f"{out} already exists. Pick another --out-run or delete it first.")
    result = average_checkpoints(paths, out)
    print(f"Averaged {len(paths)} checkpoints of {args.run} (updates {', '.join(f'{s:,}' for s in result['averaged_from'])}) into {out}")


if __name__ == "__main__":
    main()
