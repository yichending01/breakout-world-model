"""Train the autoencoder: squeeze a 64×64×3 frame into a 16×16×4 latent and rebuild it.

    python -m wm.train_autoencoder --run ae_v1 --updates 20000
    python -m wm.train_autoencoder --run ae_v1 --updates 40000 --resume     # carry on from latest.pt
    python -m wm.train_autoencoder --run ae_v1 --check-data data/breakout_heldout   # check on games it never trains on

The model and its loss are in wm/autoencoder.py. This file only feeds them single frames
(no actions, no history, no noise) and watches what comes out.

Everything for a run goes in checkpoints/<run>/:
    latest.pt, step_0010000.pt, ...   weights, optimizer state and the settings used
    log.csv                           step, loss, learning rate, seconds
    preview_0001000.png, ...          16 fixed frames with a ball in play, in pairs of rows:
                                      the real frame above, the rebuilt frame below
    ball_check.csv                    one row per check, on a fixed set of frames:
                                        rebuilt_found     share of frames with a ball in play where the detector
                                                          finds it in the rebuilt frame, within 3 pixels of where
                                                          the emulator says the ball is
                                        real_found        the same on the real frames: the most the detector
                                                          can score, about 96%
                                        rebuilt_invented  share of frames with no ball in play where the detector
                                                          fires on the rebuilt frame
                                        real_invented     the same on the real frames
                                        rmse              error per pixel value, on the 0 to 255 scale
                                        latent_std        spread of the latents, before any scaling

The ball check uses the detector and the 3-pixel distance of wm/checks/ball_survival.py. It reports
numbers only: what counts as good enough to go on is the owner's call.

The preview and the ball check always use the same frames, so two steps of a run, or two
runs, can be compared directly.

The loss can be told where the ball is. If autoencoder_loss takes a third argument, every
call gets a ball mask for the batch: a (B, 1, 64, 64) tensor that is 1 on the pixels the
ball covers in each frame and 0 everywhere else (all 0 for a frame with no ball in play).
It is built from the emulator's ball position stored with the dataset, not from the picture.
What the loss does with it is up to the loss. If autoencoder_loss takes only the model and
the frames, it is called as before and no mask is made.

Gradients are clipped: if the gradient of an update is longer than --grad-clip (its norm
over all the weights), it is scaled down to that length, keeping its direction. Ordinary
updates measure 0.01 to 0.1 once training is under way; the first hundred or so reach 1
to 6. So the default of 1 shortens the opening steps and the rare very large one, and
leaves the rest alone. Each progress line shows the largest gradient since the last one,
before clipping.
"""

import argparse
import csv
import inspect
import math
import time
from pathlib import Path

import numpy as np
import torch

from wm.autoencoder import Autoencoder, autoencoder_loss
from wm.checks.ball_survival import ON_TRACK, ball_positions, recorded_centres
from wm.dataset import WindowDataset, to_model_range, to_uint8
from wm.env import BALL_HEIGHT, BALL_WIDTH, FRAME_SIZE, RAW_HEIGHT, RAW_WIDTH
from wm.tools.frame_grid import make_grid, save_png
from wm.train import batches

FRAME_CHANNELS = 3

CHECK_FRAMES = 2000  # frames the ball check runs on
CHECK_SEED = 1234  # which frames those are, the same in every run
PREVIEW_FRAMES = 16  # frames in the preview image
PREVIEW_COLS = 8


def ball_mask(ball_xy: np.ndarray) -> np.ndarray:
    """Which pixels of the 64x64 frame the ball covers: (N, 64, 64) float32, 1 on the ball and 0 elsewhere.

    ball_xy is (N, 2): the ball's top-left corner on the raw 160x210 screen, -1 where no ball is in play.
    The ball is 2x4 raw pixels and one small pixel spans 2.5 x 3.3 raw pixels, so it touches 1 or 2
    columns and 2 or 3 rows: 2 to 6 pixels. A frame with no ball, or a ball off the screen, is all 0.
    """
    mask = np.zeros((len(ball_xy), FRAME_SIZE, FRAME_SIZE), dtype=np.float32)
    across, down = RAW_WIDTH / FRAME_SIZE, RAW_HEIGHT / FRAME_SIZE  # raw pixels per small pixel
    for k, (x, y) in enumerate(ball_xy):
        if y < 0:
            continue
        left, right = int(np.floor(x / across)), int(np.ceil((x + BALL_WIDTH) / across))
        top, bottom = int(np.floor(y / down)), int(np.ceil((y + BALL_HEIGHT) / down))
        mask[k, max(top, 0) : min(bottom, FRAME_SIZE), max(left, 0) : min(right, FRAME_SIZE)] = 1.0
    return mask


class FramesWithBall(WindowDataset):
    """Single frames, each with its ball mask.

    Each item is a dict:
        frames   float32 (1, 3, 64, 64) in [-1, 1]
        actions  empty; unused here
        ball     float32 (1, 64, 64); see ball_mask. All 0 if the dataset has no ball_xy.npy.
    """

    def __init__(self, data_dir: str | Path, in_memory: bool = True):
        super().__init__(data_dir, context=0, in_memory=in_memory)
        ball_path = Path(data_dir) / "ball_xy.npy"
        self.ball_xy = np.load(ball_path) if ball_path.exists() else np.full((len(self.frames), 2), -1, dtype=np.int16)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = super().__getitem__(index)
        i = int(self.starts[index])
        item["ball"] = torch.from_numpy(ball_mask(self.ball_xy[i : i + 1]))
        return item


def loss_takes_ball() -> bool:
    """True if autoencoder_loss has a third argument, for the ball mask."""
    return len(inspect.signature(autoencoder_loss).parameters) >= 3


def build_autoencoder(settings: dict) -> Autoencoder:
    """The one place that decides the autoencoder's size, so checkpoints can rebuild the same network."""
    return Autoencoder(settings["in_channels"], settings["out_channels"], settings["hidden_channels"])


def load_autoencoder(path: str | Path, device: str = "cpu") -> tuple[Autoencoder, dict]:
    """Rebuild the autoencoder saved at `path`. Returns it in eval mode, with the whole checkpoint dict."""
    # weights_only=True refuses anything but tensors and plain values, so a downloaded file cannot run code.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    autoencoder = build_autoencoder(checkpoint["autoencoder_settings"]).to(device)
    autoencoder.load_state_dict(checkpoint["autoencoder"])
    return autoencoder.eval(), checkpoint


def save_checkpoint(path: Path, autoencoder: Autoencoder, optimizer, step: int, settings: dict, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "autoencoder": autoencoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "autoencoder_settings": settings,
            "args": vars(args),
        },
        temporary,
    )
    temporary.replace(path)  # a crash mid-write cannot leave a broken latest.pt


def pick_check_frames(data_dir: str | Path, count: int = CHECK_FRAMES, seed: int = CHECK_SEED) -> tuple[np.ndarray, np.ndarray]:
    """`count` frames drawn at random from a dataset, with the emulator's ball position for each.

    Returns (frames (N, 64, 64, 3) uint8, ball_xy (N, 2): raw-screen top-left, -1 where no ball is in play).
    """
    data_dir = Path(data_dir)
    frames = np.load(data_dir / "frames.npy", mmap_mode="r")
    ball_xy = np.load(data_dir / "ball_xy.npy")
    picks = np.sort(np.random.default_rng(seed).choice(len(frames), size=min(count, len(frames)), replace=False))
    return np.stack([np.array(frames[i]) for i in picks]), ball_xy[picks]


@torch.no_grad()
def rebuild(autoencoder: Autoencoder, frames: np.ndarray, device: str, batch_size: int = 250) -> tuple[np.ndarray, torch.Tensor]:
    """Encode and decode (N, 64, 64, 3) uint8 frames. Returns (rebuilt frames, same shape and type; the latents, on the CPU)."""
    was_training = autoencoder.training
    autoencoder.eval()
    rebuilt, latents = [], []
    for start in range(0, len(frames), batch_size):
        batch = to_model_range(torch.from_numpy(frames[start : start + batch_size]).to(device).permute(0, 3, 1, 2))
        latent = autoencoder.encode(batch)
        latents.append(latent.float().cpu())
        rebuilt.append(to_uint8(autoencoder.decode(latent)).permute(0, 2, 3, 1).cpu().numpy())
    autoencoder.train(was_training)
    return np.concatenate(rebuilt), torch.cat(latents)


def found_near_recorded(images: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """(N,) bool: the detector finds a ball within ON_TRACK pixels of the recorded centre. False where there is none recorded."""
    positions = ball_positions(images[:, None])[:, 0]  # (N, 2), nan where nothing is found
    with np.errstate(invalid="ignore"):
        return np.linalg.norm(positions - centres, axis=-1) <= ON_TRACK


def found_anything(images: np.ndarray) -> np.ndarray:
    """(N,) bool: the detector fires at all."""
    return ~np.isnan(ball_positions(images[:, None])[:, 0, 0])


def share(flags: np.ndarray) -> float:
    return float(flags.mean()) if len(flags) else float("nan")


def ball_check(real: np.ndarray, rebuilt: np.ndarray, ball_xy: np.ndarray) -> dict:
    """How well the rebuilt frames keep the ball, with the real frames' own score as the reference.

    real and rebuilt are (N, 64, 64, 3) uint8; ball_xy is the emulator's ball position per frame.
    """
    centres, has_ball = recorded_centres(ball_xy)
    error = rebuilt.astype(np.float32) - real.astype(np.float32)
    return {
        "frames_with_ball": int(has_ball.sum()),
        "frames_without_ball": int((~has_ball).sum()),
        "rebuilt_found": share(found_near_recorded(rebuilt[has_ball], centres[has_ball])),
        "real_found": share(found_near_recorded(real[has_ball], centres[has_ball])),
        "rebuilt_invented": share(found_anything(rebuilt[~has_ball])),
        "real_invented": share(found_anything(real[~has_ball])),
        "rmse": float(np.sqrt((error**2).mean())),
    }


def pick_preview_frames(frames: np.ndarray, ball_xy: np.ndarray, count: int = PREVIEW_FRAMES) -> np.ndarray:
    """`count` of the check frames, spread evenly, taken from those with a ball in play when there are enough."""
    with_ball = np.nonzero(ball_xy[:, 1] >= 0)[0]
    pool = with_ball if len(with_ball) >= count else np.arange(len(frames))
    return frames[pool[np.linspace(0, len(pool) - 1, min(count, len(pool))).astype(int)]]


def save_preview(autoencoder: Autoencoder, frames: np.ndarray, device: str, path: Path) -> None:
    """Pairs of rows: real frames above, the same frames rebuilt below."""
    rebuilt, _ = rebuild(autoencoder, frames, device)
    rows = []
    for start in range(0, len(frames), PREVIEW_COLS):
        rows += [frames[start : start + PREVIEW_COLS], rebuilt[start : start + PREVIEW_COLS]]
    save_png(path, make_grid(np.concatenate(rows), cols=PREVIEW_COLS, scale=3))


def run_ball_check(autoencoder: Autoencoder, frames: np.ndarray, ball_xy: np.ndarray, device: str) -> dict:
    rebuilt, latents = rebuild(autoencoder, frames, device)
    result = ball_check(frames, rebuilt, ball_xy)
    result["latent_std"] = float(latents.std())
    return result


CHECK_COLUMNS = ("rebuilt_found", "real_found", "rebuilt_invented", "real_invented", "rmse", "latent_std")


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

    # Each item is one frame, with no actions, and the mask of where its ball is.
    dataset = FramesWithBall(args.data, in_memory=args.in_memory)
    with_ball = loss_takes_ball()
    settings = {"in_channels": FRAME_CHANNELS, "out_channels": args.latent_channels, "hidden_channels": args.hidden_channels}
    autoencoder = build_autoencoder(settings).to(device)
    optimizer = torch.optim.AdamW(autoencoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    step = 0
    if args.resume:
        checkpoint = torch.load(latest, map_location=device, weights_only=True)
        if checkpoint["autoencoder_settings"] != settings:
            raise SystemExit(f"{latest} was trained with {checkpoint['autoencoder_settings']}, not {settings}.")
        autoencoder.load_state_dict(checkpoint["autoencoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = checkpoint["step"]
        print(f"Resumed {latest} at update {step:,}")
    if step >= args.updates:
        raise SystemExit(f"The run is already at update {step:,}; --updates {args.updates:,} leaves nothing to do.")

    check_data = args.check_data or args.data
    check_frames, check_ball_xy = pick_check_frames(check_data, CHECK_FRAMES, CHECK_SEED)
    preview_frames = pick_preview_frames(check_frames, check_ball_xy, PREVIEW_FRAMES)

    weights = sum(p.numel() for p in autoencoder.parameters())
    print(f"{device}, {weights:,} weights, {len(dataset):,} frames, batch {args.batch_size}, "
          f"updates {step:,} -> {args.updates:,}, run dir {run_dir}")
    print(f"ball check on {len(check_frames):,} frames from {check_data}")
    print("the loss is given a ball mask" if with_ball else "the loss is given the frames only (it takes no ball mask)")

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path, check_path = run_dir / "log.csv", run_dir / "ball_check.csv"
    new_log, new_check = not log_path.exists(), not check_path.exists()
    log_file, check_file = log_path.open("a", newline=""), check_path.open("a", newline="")
    log, check_log = csv.writer(log_file), csv.writer(check_file)
    if new_log:
        log.writerow(["step", "loss", "lr", "seconds"])
    if new_check:
        check_log.writerow(["step", *CHECK_COLUMNS])

    def check(at_step: int) -> None:
        result = run_ball_check(autoencoder, check_frames, check_ball_xy, device)
        print(f"  ball check at update {at_step:,}: found in {result['rebuilt_found']:.1%} of rebuilt frames "
              f"(real frames {result['real_found']:.1%}), invented in {result['rebuilt_invented']:.1%} of empty ones "
              f"(real {result['real_invented']:.1%}), RMSE {result['rmse']:.2f}, latent spread {result['latent_std']:.3f}", flush=True)
        check_log.writerow([at_step, *(f"{result[name]:.4f}" for name in CHECK_COLUMNS)])
        check_file.flush()

    if step == 0:
        save_preview(autoencoder, preview_frames, device, run_dir / "preview_0000000.png")

    autoencoder.train()
    recent_losses: list[float] = []
    largest_gradient = 0.0  # before clipping, since the last progress line
    started = time.perf_counter()
    first_step = step
    # A different seed per resume, so a resumed run does not replay the same batches.
    loader = batches(dataset, args.batch_size, args.updates - step, args.workers, seed=args.seed + step)

    try:
        for batch in loader:
            frames = batch["frames"][:, 0].to(device, non_blocking=True)  # (B, 3, 64, 64) in [-1, 1]

            warmup = min(1.0, (step + 1) / args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * warmup

            if with_ball:
                ball = batch["ball"].to(device, non_blocking=True)  # (B, 1, 64, 64): 1 on the ball's pixels
                loss = autoencoder_loss(autoencoder, frames, ball)
            else:
                loss = autoencoder_loss(autoencoder, frames)
            if not math.isfinite(loss.item()):
                raise SystemExit(f"Loss became {loss.item()} at update {step:,}. Stopping; latest.pt is the last good save.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Returns the gradient's length before clipping.
            gradient = torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), args.grad_clip)
            optimizer.step()
            step += 1
            recent_losses.append(loss.item())
            largest_gradient = max(largest_gradient, gradient.item())

            if step % args.log_every == 0 or step == args.updates:
                mean_loss = sum(recent_losses) / len(recent_losses)
                recent_losses.clear()
                elapsed = time.perf_counter() - started
                per_update = elapsed / (step - first_step)
                remaining = (args.updates - step) * per_update
                print(f"update {step:>7,}  loss {mean_loss:.6f}  largest gradient {largest_gradient:.3f}  "
                      f"{per_update * 1000:.0f} ms/update  {remaining / 60:.0f} min left", flush=True)
                largest_gradient = 0.0
                log.writerow([step, f"{mean_loss:.8f}", f"{optimizer.param_groups[0]['lr']:.2e}", f"{elapsed:.1f}"])
                log_file.flush()

            if step % args.preview_every == 0 or step == args.updates:
                save_preview(autoencoder, preview_frames, device, run_dir / f"preview_{step:07d}.png")

            if step % args.check_every == 0 or step == args.updates:
                check(step)

            if step % args.checkpoint_every == 0 or step == args.updates:
                save_checkpoint(latest, autoencoder, optimizer, step, settings, args)
                if step % args.keep_every == 0 or step == args.updates:
                    save_checkpoint(run_dir / f"step_{step:07d}.pt", autoencoder, optimizer, step, settings, args)
    except KeyboardInterrupt:
        print(f"\nInterrupted at update {step:,}; saving latest.pt")
        save_checkpoint(latest, autoencoder, optimizer, step, settings, args)
    finally:
        log_file.close()
        check_file.close()

    print(f"Done at update {step:,}. Checkpoints, log.csv, ball_check.csv and previews are in {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="name of the run; files go to checkpoints/<run>/")
    parser.add_argument("--updates", type=int, default=20_000, help="total updates the run should reach")
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/latest.pt")
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--check-data", default=None, help="dataset for the preview and the ball check; default: the training data")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--latent-channels", type=int, default=4, help="channels of the latent; 4 is settled in the plan")
    parser.add_argument("--hidden-channels", type=int, default=64, help="working width of the encoder and decoder")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="longest gradient an update may use; longer ones are scaled down")
    parser.add_argument("--warmup", type=int, default=100, help="updates over which the learning rate ramps up")
    parser.add_argument("--workers", type=int, default=4, help="data loading processes")
    parser.add_argument("--in-memory", action="store_true", help="load all frames into RAM (3.7 GB) instead of reading from disk")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--preview-every", type=int, default=1000)
    parser.add_argument("--check-every", type=int, default=2000, help="how often the ball check runs")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="how often latest.pt is rewritten")
    parser.add_argument("--keep-every", type=int, default=10_000, help="how often a numbered checkpoint is kept")
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
