"""Train the world model: a U-Net that denoises the next frame, given the 4 frames and 4 actions before it.

    python -m wm.train --run pixel_v1 --updates 50000
    python -m wm.train --run pixel_v1 --updates 100000 --resume     # carry on from latest.pt
    python -m wm.train --run latent_v1 --latents ae_v4 --rollout-every 0 --updates 500000   # stage 2: on latents

With --latents <name> the same loop trains on latents made by wm.encode_dataset
(data/breakout/latents_<name>.npy) in place of frames. Nothing about the diffusion changes:
the U-Net takes 16 + 4 = 20 channels and returns 4, and wm.edm is called exactly as before.
Each window's latents go through wm.latent.scale on the way in, and the preview images are
made by wm.latent.unscale and the autoencoder's decoder on the way out, so they show pictures.
The checkpoint records which latents, which autoencoder and what spread it was trained with.
Rollout images are not made in this mode yet (pass --rollout-every 0): wm/rollout.py rounds
every generated frame to 8-bit, which is right for pictures and wrong for latents.

Everything for a run goes in checkpoints/<run>/:
    latest.pt, step_0010000.pt, ...   weights, optimizer state and the settings used
    log.csv                           step, loss, learning rate, seconds
    preview_0001000.png, ...          one column per fixed window from the dataset, 9 rows:
                                        1    the frame before (the newest of the 4 past frames)
                                        2    the real next frame
                                        3-8  noisy and denoised, at sigma 0.3, 1 and 5 (edm.denoise once)
                                        9    the next frame sampled from pure static (sampler.sample)
    rollout_0002000.png, ...          4 recorded clips, two rows each: what the real game showed,
                                      and the model's rollout from the same 4 start frames and the
                                      same actions, at every 4th step of 32

The preview and rollout images always use the same windows, clips and static, so two
steps of a run, or two runs, can be compared frame by frame.

Two sets of weights are kept. The raw weights are what the optimizer trains. The
averaged weights are a running average of them (an exponential moving average): after
every update, average = decay x average + (1 - decay) x raw. With the default decay of
0.9999 the average reflects roughly the last 10,000 updates and older weights fade out.
The learning rate is constant, so the raw weights keep moving to the end, and things
the data shows rarely (serving a ball) swing from checkpoint to checkpoint; the average
is steadier. Checkpoints hold both. Previews, rollout images and every script that
loads a checkpoint use the averaged weights; training continues from the raw ones.

Optimizer settings follow DIAMOND's denoiser config: AdamW, lr 1e-4, weight decay
1e-2, gradient norm clipped at 1, 100 warm-up updates.
"""

import argparse
import contextlib
import csv
import functools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from wm import edm, rollout, sampler
from wm.dataset import LatentWindowDataset, WindowDataset, latent_paths, rollout_clips, to_uint8
from wm.frame_grid import make_grid, save_png
from wm.unet import UNet

CONTEXT = 4  # past frames and past actions per window; settled in the plan
IN_CHANNELS = 3 * (CONTEXT + 1)  # the noisy next frame stacked with the past frames

PREVIEW_SIGMAS = (0.3, 1.0, 5.0)
PREVIEW_FRAMES = 8
PREVIEW_SEED = 1234  # static for the sampled row and the rollouts, the same at every step

ROLLOUT_CLIPS = 4
ROLLOUT_STEPS = 32  # about 2 seconds of play at frame-skip 4
ROLLOUT_SHOW_EVERY = 4  # steps 4, 8, ..., 32 go in the image


def build_unet(settings: dict) -> UNet:
    """The one place that decides the U-Net's size, so checkpoints can rebuild the same network."""
    return UNet(settings["in_channels"], settings["out_channels"], settings["hidden_channels"], settings["v_size"])


def require_world_model(checkpoint: dict, path: str | Path) -> None:
    """Stop with a clear message on a checkpoint from the single-frame model of session 2."""
    in_channels = checkpoint["unet_settings"]["in_channels"]
    # The single-frame model takes only the noisy frame: as many channels in as out. A world model,
    # on pixels (15 in, 3 out) or on latents (20 in, 4 out), also takes the past frames.
    if in_channels == checkpoint["unet_settings"]["out_channels"]:
        raise SystemExit(
            f"{path} holds a U-Net with {in_channels} input channels: the single-frame model from session 2. "
            f"The U-Net now takes {IN_CHANNELS} channels and the past actions, so it cannot load those weights. "
            "Check out commit 552a7f9 to use that checkpoint."
        )


def load_checkpoint(path: str | Path, device: str = "cpu", weights: str = "average") -> tuple[UNet, dict]:
    """Rebuild the U-Net saved at `path`. Returns it in eval mode, with the whole checkpoint dict.

    weights="average" loads the running average of the weights if the checkpoint has one,
    and the raw weights otherwise (checkpoints from before the average existed, and ones
    made by wm.average_checkpoints or wm.export_weights, which hold a single set).
    weights="raw" loads the raw weights of a training checkpoint.
    The checkpoint dict gains "weights_loaded": "average" or "raw", saying what was loaded.
    """
    if weights not in ("average", "raw"):
        raise ValueError(f"weights must be 'average' or 'raw', got {weights!r}")
    # weights_only=True refuses anything but tensors and plain values, so a downloaded file cannot run code.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    require_world_model(checkpoint, path)
    unet = build_unet(checkpoint["unet_settings"]).to(device)
    use_average = weights == "average" and "unet_average" in checkpoint
    unet.load_state_dict(checkpoint["unet_average"] if use_average else checkpoint["unet"])
    # A file with one set of weights says which it holds: exported files in "weights", averaged ones in "averaged_from".
    one_set = checkpoint.get("weights", "average" if "averaged_from" in checkpoint else "raw")
    checkpoint["weights_loaded"] = "average" if use_average else one_set
    return unet.eval(), checkpoint


def average_decay(decay: float, updates_averaged: int) -> float:
    """The decay to use for the next update of the running average.

    Early on the average would be dominated by where it started, so the decay ramps up:
    (1 + n) / (10 + n) after n updates, capped at `decay`. It reaches 0.9999 after about
    90,000 updates; before that the average simply covers a shorter stretch.
    """
    return min(decay, (1 + updates_averaged) / (10 + updates_averaged))


@torch.no_grad()
def update_average(average: UNet, unet: UNet, decay: float) -> None:
    """Move every averaged weight a fraction (1 - decay) of the way towards the raw weight."""
    for averaged, raw in zip(average.parameters(), unet.parameters()):
        averaged.lerp_(raw, 1 - decay)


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


@contextlib.contextmanager
def fixed_seed(seed: int):
    """Draw random numbers from `seed` inside the block, then put the generators back as they were.

    Lets the previews use the same static every time without disturbing the training stream.
    """
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def latent_scaling():
    """The owner's latent scale: wm.latent.scale and wm.latent.unscale, each taking (latents, spread)."""
    try:
        from wm import latent
    except ImportError:
        raise SystemExit(
            "--latents needs wm/latent.py with scale(latents, spread) and unscale(latents, spread). "
            "That file is the latent scale, which is not written yet."
        ) from None
    return latent.scale, latent.unscale


def latent_to_images(latent_info: dict, unscale, device: str):
    """A function that turns scaled latents (N, 4, 16, 16) into uint8 pictures (N, 3, 64, 64), for previews."""
    from wm.train_autoencoder import load_autoencoder  # here, not at the top: that module imports this one

    autoencoder, _ = load_autoencoder(latent_info["autoencoder"], device)

    @torch.no_grad()
    def to_images(latents: torch.Tensor) -> torch.Tensor:
        return to_uint8(autoencoder.decode(unscale(latents.float(), latent_info["spread"])))

    return to_images


def make_preview_inputs(dataset: WindowDataset, device: str) -> dict:
    """Fixed windows from the dataset and fixed noisy versions of their next frames."""
    picks = np.linspace(0, len(dataset) - 1, PREVIEW_FRAMES).astype(int)
    items = [dataset[int(i)] for i in picks]
    frames = torch.stack([item["frames"] for item in items]).to(device)  # (N, 5, 3, 64, 64)
    clean = frames[:, -1]
    with fixed_seed(PREVIEW_SEED):
        noisy = [edm.add_noise(clean, torch.full((len(clean),), sigma, device=device)) for sigma in PREVIEW_SIGMAS]
    return {
        "past": frames[:, :-1],  # (N, 4, 3, 64, 64)
        "clean": clean,  # (N, 3, 64, 64)
        "actions": torch.stack([item["actions"] for item in items]).to(device),  # (N, 4)
        "noisy": noisy,  # one (N, 3, 64, 64) per PREVIEW_SIGMAS
    }


@torch.no_grad()
def save_preview(unet: UNet, inputs: dict, path: Path, to_images=to_uint8) -> None:
    """Rows: frame before, real next frame, noisy and denoised per noise level, sampled from static.

    to_images turns what the model works on into uint8 pictures: to_uint8 for frames, and the
    decoder for latents (see latent_to_images).
    """
    was_training = unet.training
    unet.eval()
    past, clean, actions = inputs["past"], inputs["clean"], inputs["actions"]
    rows = [past[:, -1], clean]
    for sigma_value, noisy in zip(PREVIEW_SIGMAS, inputs["noisy"]):
        sigma = torch.full((len(clean),), sigma_value, device=clean.device)
        rows += [noisy, edm.denoise(unet, noisy, sigma, past, actions)]
    with fixed_seed(PREVIEW_SEED):
        rows.append(sampler.sample(unet, past, actions))
    unet.train(was_training)
    frames = to_images(torch.cat(rows)).permute(0, 2, 3, 1).cpu().numpy()
    save_png(path, make_grid(frames, cols=PREVIEW_FRAMES, scale=3))


@torch.no_grad()
def save_rollout_preview(unet: UNet, clips: tuple[torch.Tensor, torch.Tensor], path: Path) -> None:
    """Two rows per clip: the real game, then the model's rollout, at every ROLLOUT_SHOW_EVERY-th step."""
    was_training = unet.training
    unet.eval()
    frames, actions = clips  # (N, steps + 4, 3, 64, 64), (N, steps + 3)
    with fixed_seed(PREVIEW_SEED):
        generated = rollout.rollout(unet, frames[:, :CONTEXT], actions)  # (N, steps, 3, 64, 64)
    unet.train(was_training)
    real = frames[:, CONTEXT:]
    shown = slice(ROLLOUT_SHOW_EVERY - 1, None, ROLLOUT_SHOW_EVERY)
    rows = []
    for clip in range(len(frames)):
        rows += [real[clip, shown], generated[clip, shown]]
    images = to_uint8(torch.cat(rows)).permute(0, 2, 3, 1).cpu().numpy()
    save_png(path, make_grid(images, cols=ROLLOUT_STEPS // ROLLOUT_SHOW_EVERY, scale=3))


def save_checkpoint(path: Path, unet, average, updates_averaged: int, optimizer, scaler, step: int, unet_settings: dict, args, latents: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "unet": unet.state_dict(),
            "unet_average": average.state_dict(),
            "updates_averaged": updates_averaged,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "unet_settings": unet_settings,
            "latents": latents,  # None for a model of frames; for a model of latents, which ones (see wm.encode_dataset)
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

    # Each item is 5 frames in a row and the 4 actions between them: 4 past frames, then the frame to predict.
    latents_name = getattr(args, "latents", None)
    latent_info, to_images, channels = None, to_uint8, 3
    if latents_name:
        if args.rollout_every:
            raise SystemExit("Rollout images are not made with --latents yet: wm/rollout.py rounds every generated "
                             "frame to 8-bit, which is wrong for latents. Pass --rollout-every 0.")
        scale, unscale = latent_scaling()
        latent_info = json.loads(latent_paths(args.data, latents_name)[1].read_text())
        dataset = LatentWindowDataset(args.data, latents_name, context=CONTEXT, in_memory=args.in_memory,
                                      scale=functools.partial(scale, spread=latent_info["spread"]))
        to_images = latent_to_images(latent_info, unscale, device)
        channels = latent_info["latent_shape"][0]
    else:
        dataset = WindowDataset(args.data, context=CONTEXT, in_memory=args.in_memory)
    unet_settings = {"in_channels": channels * (CONTEXT + 1), "out_channels": channels, "hidden_channels": 64, "v_size": 256}
    unet = build_unet(unet_settings).to(device)
    average = build_unet(unet_settings).to(device).eval().requires_grad_(False)  # the running average of the weights
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-8)
    scaler = torch.amp.GradScaler(device, enabled=args.amp)

    step = 0
    updates_averaged = 0
    if args.resume:
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        require_world_model(checkpoint, latest)
        if checkpoint["unet_settings"] != unet_settings or (checkpoint.get("latents") or {}).get("name") != latents_name:
            raise SystemExit(f"{latest} was trained on {(checkpoint.get('latents') or {}).get('name') or 'frames'} with "
                             f"{checkpoint['unet_settings']}; this call asks for {latents_name or 'frames'} with {unet_settings}.")
        unet.load_state_dict(checkpoint["unet"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        step = checkpoint["step"]
        print(f"Resumed {latest} at update {step:,}")
        if "unet_average" in checkpoint:
            average.load_state_dict(checkpoint["unet_average"])
            updates_averaged = checkpoint["updates_averaged"]
        else:
            print("  It has no running average of the weights; starting one from the raw weights.")
    if updates_averaged == 0:
        average.load_state_dict(unet.state_dict())
    if step >= args.updates:
        raise SystemExit(f"The run is already at update {step:,}; --updates {args.updates:,} leaves nothing to do.")

    weights = sum(p.numel() for p in unet.parameters())
    print(f"{device}, {weights:,} weights, {len(dataset):,} windows, batch {args.batch_size}, "
          f"updates {step:,} -> {args.updates:,}, run dir {run_dir}")
    if latent_info:
        print(f"training on latents {latents_name}: shape {tuple(latent_info['latent_shape'])}, spread {latent_info['spread']:.4f} "
              f"before scaling, from {latent_info['autoencoder']}")

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.csv"
    new_log = not log_path.exists()
    log_file = log_path.open("a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "loss", "lr", "seconds"])

    preview_inputs = make_preview_inputs(dataset, device)
    if args.rollout_every:  # 0 turns rollout images off
        clip_frames, clip_actions = rollout_clips(dataset, ROLLOUT_STEPS, ROLLOUT_CLIPS)
        clips = (clip_frames.to(device), clip_actions.to(device))
    if step == 0:
        save_preview(average, preview_inputs, run_dir / "preview_0000000.png", to_images)

    unet.train()
    recent_losses: list[float] = []
    started = time.perf_counter()
    first_step = step
    # A different seed per resume, so a resumed run does not replay the same batches.
    loader = batches(dataset, args.batch_size, args.updates - step, args.workers, seed=args.seed + step)

    try:
        for batch in loader:
            frames = batch["frames"].to(device, non_blocking=True)  # (B, 5, 3, 64, 64) in [-1, 1]
            actions = batch["actions"].to(device, non_blocking=True)  # (B, 4); actions[:, 3] produced frames[:, 4]
            past_frames, next_frame = frames[:, :-1], frames[:, -1]

            warmup = min(1.0, (step + 1) / args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * warmup

            with torch.autocast(device, dtype=torch.float16, enabled=args.amp):
                loss = edm.edm_loss(unet, next_frame, past_frames, actions)

            if not math.isfinite(loss.item()):
                raise SystemExit(f"Loss became {loss.item()} at update {step:,}. Stopping; latest.pt is the last good save.")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            update_average(average, unet, average_decay(args.average_decay, updates_averaged))
            updates_averaged += 1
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
                save_preview(average, preview_inputs, run_dir / f"preview_{step:07d}.png", to_images)

            if args.rollout_every and (step % args.rollout_every == 0 or step == args.updates):
                save_rollout_preview(average, clips, run_dir / f"rollout_{step:07d}.png")

            if step % args.checkpoint_every == 0 or step == args.updates:
                save_checkpoint(latest, unet, average, updates_averaged, optimizer, scaler, step, unet_settings, args, latent_info)
                if step % args.keep_every == 0 or step == args.updates:
                    save_checkpoint(run_dir / f"step_{step:07d}.pt", unet, average, updates_averaged, optimizer, scaler, step, unet_settings, args, latent_info)
    except KeyboardInterrupt:
        print(f"\nInterrupted at update {step:,}; saving latest.pt")
        save_checkpoint(latest, unet, average, updates_averaged, optimizer, scaler, step, unet_settings, args, latent_info)
    finally:
        log_file.close()

    print(f"Done at update {step:,}. Checkpoints, log.csv, previews and rollouts are in {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="name of the run; files go to checkpoints/<run>/")
    parser.add_argument("--updates", type=int, default=10_000, help="total updates the run should reach")
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/latest.pt")
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--latents", default=None,
                        help="train on latents of this name, made by wm.encode_dataset (such as ae_v4); default: train on frames")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=100, help="updates over which the learning rate ramps up")
    parser.add_argument("--average-decay", type=float, default=0.9999,
                        help="decay of the running average of the weights; 0.9999 covers roughly the last 10,000 updates")
    parser.add_argument("--amp", action="store_true", help="mixed precision; off by default")
    parser.add_argument("--workers", type=int, default=4, help="data loading processes")
    parser.add_argument("--in-memory", action="store_true", help="load all frames into RAM (3.7 GB) instead of reading from disk")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--preview-every", type=int, default=1000)
    parser.add_argument("--rollout-every", type=int, default=2000, help="how often a rollout image is saved; 0 for never")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="how often latest.pt is rewritten")
    parser.add_argument("--keep-every", type=int, default=10_000, help="how often a numbered checkpoint is kept")
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
