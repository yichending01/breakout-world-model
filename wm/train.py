"""Train the U-Net denoiser with the EDM loss.

    python -m wm.train --run single_frame --updates 10000
    python -m wm.train --run single_frame --updates 100000 --resume     # carry on from latest.pt

Everything for a run goes in checkpoints/<run>/:
    latest.pt, step_0002000.pt, ...   weights, optimizer state and the settings used
    log.csv                           step, loss, learning rate, seconds
    preview_0001000.png, ...          clean / noisy / denoised rows at three noise levels

The previews use edm.denoise once on a noisy real frame. They show whether the
network is learning to clean frames up; they are not samples from pure static.

Optimizer settings follow DIAMOND's denoiser config: AdamW, lr 1e-4, weight decay
1e-2, gradient norm clipped at 1, 100 warm-up updates.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from wm import edm
from wm.dataset import WindowDataset, to_uint8
from wm.frame_grid import make_grid, save_png
from wm.unet import UNet

PREVIEW_SIGMAS = (0.3, 1.0, 5.0)
PREVIEW_FRAMES = 8


def build_unet(settings: dict) -> UNet:
    """The one place that decides the U-Net's size, so checkpoints can rebuild the same network."""
    return UNet(settings["in_channels"], settings["out_channels"], settings["hidden_channels"], settings["v_size"])


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[UNet, dict]:
    """Rebuild the U-Net saved at `path`. Returns it in eval mode, with the whole checkpoint dict."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    unet = build_unet(checkpoint["unet_settings"]).to(device)
    unet.load_state_dict(checkpoint["unet"])
    return unet.eval(), checkpoint


def batches(dataset: WindowDataset, batch_size: int, count: int, workers: int, seed: int):
    """`count` random batches, drawn with replacement so the stream never runs out."""
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(dataset, replacement=True, num_samples=count * batch_size, generator=generator)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=workers > 0,
    )


def make_preview_inputs(dataset: WindowDataset, device: str) -> list[tuple[float, torch.Tensor, torch.Tensor]]:
    """Fixed clean frames and fixed noisy versions of them, so previews are comparable across steps."""
    picks = np.linspace(0, len(dataset) - 1, PREVIEW_FRAMES).astype(int)
    clean = torch.stack([dataset[int(i)]["frames"][-1] for i in picks]).to(device)
    inputs = []
    for sigma_value in PREVIEW_SIGMAS:
        sigma = torch.full((len(clean),), sigma_value, device=device)
        inputs.append((sigma_value, clean, edm.add_noise(clean, sigma)))
    return inputs


@torch.no_grad()
def save_preview(unet: UNet, inputs, path: Path) -> None:
    """Three rows per noise level: clean, noisy, denoised."""
    was_training = unet.training
    unet.eval()
    rows = []
    for sigma_value, clean, noisy in inputs:
        sigma = torch.full((len(clean),), sigma_value, device=clean.device)
        denoised = edm.denoise(unet, noisy, sigma)
        rows += [clean, noisy, denoised]
    unet.train(was_training)
    frames = to_uint8(torch.cat(rows)).permute(0, 2, 3, 1).cpu().numpy()
    save_png(path, make_grid(frames, cols=PREVIEW_FRAMES, scale=3))


def save_checkpoint(path: Path, unet, optimizer, scaler, step: int, unet_settings: dict, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "unet": unet.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "unet_settings": unet_settings,
            "args": vars(args),
        },
        temporary,
    )
    temporary.replace(path)  # a crash mid-write cannot leave a broken latest.pt


def train(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(args.checkpoints) / args.run
    latest = run_dir / "latest.pt"
    if latest.exists() and not args.resume:
        raise SystemExit(f"{latest} already exists. Pass --resume to continue it, or pick another --run name.")
    if args.resume and not latest.exists():
        raise SystemExit(f"--resume was given but {latest} does not exist.")

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    # context=0: single frames, no history and no actions (session 2).
    dataset = WindowDataset(args.data, context=0, in_memory=args.in_memory)
    unet_settings = {"in_channels": 3, "out_channels": 3, "hidden_channels": 64, "v_size": 256}
    unet = build_unet(unet_settings).to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-8)
    scaler = torch.amp.GradScaler(device, enabled=args.amp)

    step = 0
    if args.resume:
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        unet.load_state_dict(checkpoint["unet"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        step = checkpoint["step"]
        print(f"Resumed {latest} at update {step:,}")
    if step >= args.updates:
        raise SystemExit(f"The run is already at update {step:,}; --updates {args.updates:,} leaves nothing to do.")

    weights = sum(p.numel() for p in unet.parameters())
    print(f"{device}, {weights:,} weights, {len(dataset):,} frames, batch {args.batch_size}, "
          f"updates {step:,} -> {args.updates:,}, run dir {run_dir}")

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.csv"
    new_log = not log_path.exists()
    log_file = log_path.open("a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "loss", "lr", "seconds"])

    preview_inputs = make_preview_inputs(dataset, device)
    if step == 0:
        save_preview(unet, preview_inputs, run_dir / "preview_0000000.png")

    unet.train()
    recent_losses: list[float] = []
    started = time.perf_counter()
    first_step = step
    # A different seed per resume, so a resumed run does not replay the same batches.
    loader = batches(dataset, args.batch_size, args.updates - step, args.workers, seed=args.seed + step)

    try:
        for batch in loader:
            frames = batch["frames"][:, -1].to(device, non_blocking=True)  # (B, 3, 64, 64) in [-1, 1]

            warmup = min(1.0, (step + 1) / args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * warmup

            with torch.autocast(device, dtype=torch.float16, enabled=args.amp):
                loss = edm.edm_loss(unet, frames)

            if not math.isfinite(loss.item()):
                raise SystemExit(f"Loss became {loss.item()} at update {step:,}. Stopping; latest.pt is the last good save.")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            recent_losses.append(loss.item())

            if step % args.log_every == 0 or step == args.updates:
                mean_loss = sum(recent_losses) / len(recent_losses)
                recent_losses.clear()
                elapsed = time.perf_counter() - started
                per_update = elapsed / (step - first_step)
                remaining = (args.updates - step) * per_update
                print(f"update {step:>7,}  loss {mean_loss:.4f}  {per_update * 1000:.0f} ms/update  "
                      f"{remaining / 60:.0f} min left", flush=True)
                log.writerow([step, f"{mean_loss:.6f}", f"{optimizer.param_groups[0]['lr']:.2e}", f"{elapsed:.1f}"])
                log_file.flush()

            if step % args.preview_every == 0 or step == args.updates:
                save_preview(unet, preview_inputs, run_dir / f"preview_{step:07d}.png")

            if step % args.checkpoint_every == 0 or step == args.updates:
                save_checkpoint(latest, unet, optimizer, scaler, step, unet_settings, args)
                if step % args.keep_every == 0 or step == args.updates:
                    save_checkpoint(run_dir / f"step_{step:07d}.pt", unet, optimizer, scaler, step, unet_settings, args)
    except KeyboardInterrupt:
        print(f"\nInterrupted at update {step:,}; saving latest.pt")
        save_checkpoint(latest, unet, optimizer, scaler, step, unet_settings, args)
    finally:
        log_file.close()

    print(f"Done at update {step:,}. Checkpoints, log.csv and previews are in {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="name of the run; files go to checkpoints/<run>/")
    parser.add_argument("--updates", type=int, default=10_000, help="total updates the run should reach")
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/latest.pt")
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=100, help="updates over which the learning rate ramps up")
    parser.add_argument("--amp", action="store_true", help="mixed precision; off by default")
    parser.add_argument("--workers", type=int, default=4, help="data loading processes")
    parser.add_argument("--in-memory", action="store_true", help="load all frames into RAM (3.7 GB) instead of reading from disk")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--preview-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="how often latest.pt is rewritten")
    parser.add_argument("--keep-every", type=int, default=10_000, help="how often a numbered checkpoint is kept")
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
