"""The pictures and clips for the write-up in docs/, made from the trained models.

    python -m page.figures latent          # a frame, its latent, and the frame rebuilt from it
    python -m page.figures autoencoders    # the ball as each version of the autoencoder rebuilds it
    python -m page.figures rollouts        # real game, pixel version and latent version, with the real ball ringed
    python -m page.figures states          # one example frame for each thing the ball check can report
    python -m page.figures players         # real play by a player that only follows the ball, and by the one that made the data
    python -m page.figures all

Each writes one file into docs/media/. Everything is measured on the games held back from
training (data/breakout_heldout) unless a flag says otherwise, and every figure is drawn on
the page's dark background, with frames enlarged by whole numbers so single pixels stay sharp.

The ring drawn on the frames is the ball check itself: it is centred where the emulator
recorded the real ball and is ON_TRACK (3) pixels in radius, so a model's ball inside the
ring is "on the real ball's path" and one outside it is not.

This file only draws. The models are run through wm.world, the ball is found by wm.checks.ball,
and the states come from wm.checks.ball_survival, exactly as in the checks.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from wm import world
from wm.checks.ball_survival import ON_TRACK, ball_positions, ball_states, recorded_centres
from wm.dataset import CONTEXT, WindowDataset, clips_at, to_model_range, to_uint8, valid_window_starts
from wm.tools.gif import _font, save_gif

OUT = Path("docs/media")
PAGE = (12, 13, 15)  # the page's background, --page in docs/demo.css
INK = (233, 231, 226)
SOFT = (160, 157, 150)
ACCENT = (236, 109, 67)
RING = (255, 255, 255)
GAP = 8  # pixels of page between cells
LABEL = 20  # height of a line of text

PIXEL = "checkpoints/pixel_v2/latest.pt"
LATENT = "checkpoints/latent_v1/latest.pt"
HELDOUT = "data/breakout_heldout"
# One version of the autoencoder per row of the table on the page, in order.
# Each label names what that version adds to the one before it, in the words of the page's list of changes.
AUTOENCODERS = (("ae_v1", "first autoencoder"), ("ae_v2", "+ hidden channels"), ("ae_v3", "+ ball-weighted loss"), ("ae_v4", "+ one more layer"))
PREVIEW_STEP = 40000


# ---- drawing ----

def enlarge(image: np.ndarray, scale: int) -> np.ndarray:
    """(H, W, 3) -> (H * scale, W * scale, 3), each pixel repeated, so nothing is blurred."""
    return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)


def sheet(rows: int, cols: int, cell: int, labels_above: int = 0, labels_below: int = 0) -> tuple[np.ndarray, callable]:
    """A blank image for `rows` x `cols` square cells with text lines above and below each row.

    Returns (canvas, origin): origin(row, col) is the (top, left) of that cell.
    """
    band = labels_above * LABEL + cell + labels_below * LABEL
    canvas = np.full((rows * band + (rows + 1) * GAP, cols * cell + (cols + 1) * GAP, 3), PAGE, dtype=np.uint8)

    def origin(row: int, col: int) -> tuple[int, int]:
        return GAP + row * (band + GAP) + labels_above * LABEL, GAP + col * (cell + GAP)

    return canvas, origin


def close_up(canvas: np.ndarray, keep: int = GAP) -> np.ndarray:
    """Drop empty bands: any run of blank rows taller than `keep` is cut down to `keep` rows."""
    blank = (canvas == np.asarray(PAGE, dtype=np.uint8)).all(axis=(1, 2))
    run, kept = 0, []
    for row, empty in enumerate(blank):
        run = run + 1 if empty else 0
        if run <= keep:
            kept.append(row)
    return canvas[kept]


def write(canvas: np.ndarray, top: int, left: int, text: str, colour=INK, size: int = 13) -> None:
    """Draw one line of text into `canvas` with its top-left corner at (top, left)."""
    image = Image.fromarray(canvas)
    ImageDraw.Draw(image).text((left, top + 2), text, fill=colour, font=_font(size))
    canvas[:] = np.asarray(image)


def ring_centre(centre: np.ndarray, top: int, left: int, scale: int) -> tuple[float, float]:
    """Where a (row, col) position in pixel-index coordinates falls on an enlarged cell: (x, y) on the canvas."""
    return left + (float(centre[1]) + 0.5) * scale, top + (float(centre[0]) + 0.5) * scale


def draw_ring(canvas: np.ndarray, centre: np.ndarray, top: int, left: int, scale: int, radius: float = ON_TRACK, colour=RING) -> None:
    """A thin circle of `radius` frame pixels round `centre` (row, col), on the cell at (top, left). Nothing if centre is nan."""
    if np.isnan(centre).any():
        return
    x, y = ring_centre(centre, top, left, scale)
    r = radius * scale
    image = Image.fromarray(canvas)
    ImageDraw.Draw(image).ellipse((x - r, y - r, x + r, y + r), outline=colour, width=1)
    canvas[:] = np.asarray(image)


def draw_corners(canvas: np.ndarray, centre: np.ndarray, top: int, left: int, scale: int, half: float = 2.5, colour=ACCENT) -> None:
    """Four corner marks round `centre` (row, col): used for the model's own ball, where a ring means the real one."""
    if np.isnan(centre).any():
        return
    x, y = ring_centre(centre, top, left, scale)
    h, arm = half * scale, scale
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = x + sx * h, y + sy * h
            draw.line((cx, cy, cx - sx * arm, cy), fill=colour, width=1)
            draw.line((cx, cy, cx, cy - sy * arm), fill=colour, width=1)
    canvas[:] = np.asarray(image)


def as_images(frames: torch.Tensor) -> np.ndarray:
    """(..., 3, H, W) float in [-1, 1] -> (..., H, W, 3) uint8 on the CPU."""
    return to_uint8(frames).movedim(-3, -1).cpu().numpy()


def crop_round(image: np.ndarray, centre: np.ndarray, half: int) -> np.ndarray:
    """A (2 * half, 2 * half) window of `image` centred as nearly as the frame allows on (row, col)."""
    size = image.shape[0]
    top = int(np.clip(round(float(centre[0])) - half + 1, 0, size - 2 * half))
    left = int(np.clip(round(float(centre[1])) - half + 1, 0, size - 2 * half))
    return image[top : top + 2 * half, left : left + 2 * half]


def cells_of_preview(image: np.ndarray, cols: int = 8, scale: int = 3, pad: int = 2, size: int = 64) -> np.ndarray:
    """Undo wm.tools.frame_grid.make_grid: the grid image -> (N, size, size, 3) frames, in reading order."""
    step = size * scale + pad
    rows = (image.shape[0] - pad) // step
    frames = [image[pad + r * step : pad + r * step + size * scale : scale, pad + c * step : pad + c * step + size * scale : scale]
              for r in range(rows) for c in range(cols)]
    return np.stack(frames)


def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    print(f"  saved {path}  ({image.shape[1]}x{image.shape[0]})")


# ---- data ----

def clips_with_a_ball(data: str, steps: int, count: int, seed: int, ball_steps: int = 30):
    """`count` recorded clips, drawn at random from those where a ball is in play for the first `ball_steps` generated frames.

    Returns (frames, actions, centres, has_ball): frames and actions as wm.dataset.clips_at gives them, and the
    emulator's ball centre (count, steps, 2) with whether there is one (count, steps), for the generated frames.
    """
    dataset = WindowDataset(data, context=CONTEXT, in_memory=False)
    ball_xy = np.load(Path(data) / "ball_xy.npy")
    starts = valid_window_starts(dataset.episode_ids, steps + CONTEXT)
    ball_steps = min(ball_steps, steps)  # a clip shorter than that only has to have a ball throughout
    in_play = ball_xy[:, 1] >= 0
    running = np.concatenate([[0], np.cumsum(in_play)])
    first = starts + CONTEXT - 1  # the newest start frame, then the generated ones
    starts = starts[running[first + ball_steps + 1] - running[first] == ball_steps + 1]
    picks = np.sort(np.random.default_rng(seed).choice(starts, size=count, replace=False))
    frames, actions = clips_at(dataset, picks, steps)
    centres, has_ball = recorded_centres(np.stack([ball_xy[i + CONTEXT : i + CONTEXT + steps] for i in picks]))
    return frames, actions, centres, has_ball


@torch.no_grad()
def roll(checkpoint: str, frames: torch.Tensor, actions: torch.Tensor, seed: int, device: str, batch: int = 32) -> np.ndarray:
    """Roll one model out on the clips. Returns (N, steps, 64, 64, 3) uint8."""
    model, _ = world.load_world_model(checkpoint, device)
    out = []
    for k, first in enumerate(range(0, len(frames), batch)):
        torch.manual_seed(seed + k)
        out.append(as_images(model.rollout(frames[first : first + batch, :CONTEXT].to(device), actions[first : first + batch].to(device))))
    return np.concatenate(out)


# ---- the figures ----

def latent_figure(args) -> None:
    """A real frame, the 4 channels of its 16x16 latent, and the frame the decoder rebuilds from them."""
    from wm.train_autoencoder import load_autoencoder, pick_check_frames, pick_preview_frames

    autoencoder, _ = load_autoencoder(args.autoencoder, args.device)
    frames, ball_xy = pick_check_frames(args.data)
    frame = pick_preview_frames(frames, ball_xy)[args.frame]
    with torch.no_grad():
        latent = autoencoder.encode(to_model_range(torch.from_numpy(frame[None]).to(args.device).permute(0, 3, 1, 2)))
        rebuilt = as_images(autoencoder.decode(latent))[0]
    latent = latent[0].float().cpu().numpy()  # (4, 16, 16)

    cell, small = 256, 124  # a 64x64 frame at 4x; a 16x16 channel at 7.75x would blur, so 7x (112) inside a 124 box
    canvas, origin = sheet(1, 3, cell, labels_above=1, labels_below=1)
    top, left = origin(0, 0)
    canvas[top : top + cell, left : left + cell] = enlarge(frame, 4)
    write(canvas, top - LABEL, left, "frame")
    write(canvas, top + cell, left, "64 x 64 pixels x 3 colours = 12,288 numbers", SOFT, 12)

    top, left = origin(0, 1)
    for k, channel in enumerate(latent):
        # Each channel is shown in grey, stretched from its own lowest value (black) to its highest (white).
        low, high = float(channel.min()), float(channel.max())
        grey = np.round((channel - low) / max(high - low, 1e-6) * 255).astype(np.uint8)
        tile = enlarge(np.stack([grey] * 3, axis=-1), 7)
        r, c = divmod(k, 2)
        y, x = top + r * (small + GAP), left + c * (small + GAP)
        canvas[y : y + 112, x : x + 112] = tile
    write(canvas, top - LABEL, left, "latent: 4 channels")
    write(canvas, top + cell, left, "16 x 16 cells x 4 = 1,024 numbers", SOFT, 12)

    top, left = origin(0, 2)
    canvas[top : top + cell, left : left + cell] = enlarge(rebuilt, 4)
    write(canvas, top - LABEL, left, "rebuilt by the decoder")
    write(canvas, top + cell, left, "drawn back from those 1,024 numbers", SOFT, 12)
    save(OUT / "latent.png", canvas)


def autoencoders_figure(args) -> None:
    """The ball as each version of the autoencoder rebuilds it, cut from the previews saved while they trained."""
    from wm.checks.ball import detect_ball
    from wm.train_autoencoder import pick_check_frames, pick_preview_frames

    frames, ball_xy = pick_check_frames(args.data)
    with_ball = np.nonzero(ball_xy[:, 1] >= 0)[0]
    centres, _ = recorded_centres(ball_xy[with_ball[np.linspace(0, len(with_ball) - 1, 16).astype(int)]])
    real = pick_preview_frames(frames, ball_xy)

    rebuilt = {}
    for name, _ in AUTOENCODERS:
        preview = np.asarray(Image.open(f"checkpoints/{name}/preview_{PREVIEW_STEP:07d}.png").convert("RGB"))
        cells = cells_of_preview(preview)  # rows: 8 real, 8 rebuilt, 8 real, 8 rebuilt
        if not np.array_equal(np.concatenate([cells[0:8], cells[16:24]]), real):
            raise SystemExit(f"the preview of {name} does not show the frames this script picks; was it trained on other data?")
        rebuilt[name] = np.concatenate([cells[8:16], cells[24:32]])

    found = {name: np.array([detect_ball(image) is not None for image in images]) for name, images in rebuilt.items()}
    for name, label in AUTOENCODERS:
        print(f"  {name} ({label}): ball found in {int(found[name].sum())} of 16 preview frames")
    # Frames where some version loses the ball come first; each row is one frame.
    order = np.argsort(sum(found[name].astype(int) for name, _ in AUTOENCODERS), kind="stable")
    # The plainest example goes on top and the hardest (a version loses the ball) at the bottom, so the
    # reader has seen what the ball looks like before meeting the frame where it is hard to spot.
    rows = [int(k) for k in order if detect_ball(real[k]) is not None][: args.rows][::-1]

    half, scale = 6, 10  # a 12x12 window round the ball, each pixel drawn 10x
    cell = 2 * half * scale
    canvas, origin = sheet(len(rows), 1 + len(AUTOENCODERS), cell, labels_above=1, labels_below=1)
    for r, k in enumerate(rows):
        for c, (name, label) in enumerate((("real", "real frame"),) + AUTOENCODERS):
            image = real[k] if name == "real" else rebuilt[name][k]
            top, left = origin(r, c)
            canvas[top : top + cell, left : left + cell] = enlarge(crop_round(image, centres[k], half), scale)
            if r == 0:
                write(canvas, top - LABEL, left, label)
            if name != "real" and not found[name][k]:
                write(canvas, top + cell, left, "detector finds no ball", ACCENT, 11)
    save(OUT / "autoencoder_ball.png", close_up(canvas, 2 * GAP))  # only one row has a note under it


def rollouts_figure(args) -> None:
    """A clip of the real game above the pixel version and the latent version, the real ball's place ringed on all three."""
    frames, actions, centres, _ = clips_with_a_ball(args.data, args.steps, args.count, args.seed)
    real = as_images(frames)
    rows = [("real game", real[:, CONTEXT:])]
    for label, checkpoint in (("pixel version", args.pixel), ("latent version", args.latent)):
        generated = roll(checkpoint, frames, actions, args.seed, args.device)
        positions = ball_positions(generated)
        on_track = ball_states(positions, centres)["on_track"]
        print(f"  {label}: on the real ball's path in {int(on_track[:, 14].sum())}, {int(on_track[:, 44].sum())}, {int(on_track[:, -1].sum())} "
              f"of {args.count} clips after 1, 3 and {args.steps / 15:.0f} seconds")
        rows.append((label, generated))

    scale, cell = args.scale, 64 * args.scale
    out = []
    for t in range(CONTEXT + args.steps):
        canvas, origin = sheet(len(rows), args.count, cell, labels_above=1)
        for r, (label, clip) in enumerate(rows):
            for c in range(args.count):
                top, left = origin(r, c)
                image = real[c, t] if t < CONTEXT else clip[c, t - CONTEXT]
                canvas[top : top + cell, left : left + cell] = enlarge(image, scale)
                if t >= CONTEXT:
                    draw_ring(canvas, centres[c, t - CONTEXT], top, left, scale)
            when = f"start frame {t + 1} of {CONTEXT}, the same for all three" if t < CONTEXT else f"{(t - CONTEXT + 1) / 15:4.1f} s"
            write(canvas, origin(r, 0)[0] - LABEL, GAP, f"{label}   {when}")
        out.append(canvas)
    path = OUT / "rollout_three.gif"
    save_gif(path, np.stack(out))
    print(f"  saved {path}  ({out[0].shape[1]}x{out[0].shape[0]}, {len(out)} frames)")


def states_figure(args) -> None:
    """One example frame for each of the three states the ball check reports, with the ring that decides it."""
    frames, actions, centres, has_ball = clips_with_a_ball(args.data, 75, args.clips, args.seed)
    real = as_images(frames)[:, CONTEXT:]
    generated = roll(args.latent, frames, actions, args.seed, args.device)
    positions, real_positions = ball_positions(generated), ball_positions(real)
    states = ball_states(positions, centres)
    real_found = ~np.isnan(real_positions[..., 0])
    apart = np.linalg.norm(positions - centres, axis=-1)
    open_field = (centres[..., 0] > 30) & (centres[..., 0] < 52) & (centres[..., 1] > 10) & (centres[..., 1] < 54)
    late = np.arange(75)[None, :] >= 10

    def first(what: str, mask: np.ndarray) -> tuple[int, int]:
        hits = np.argwhere(mask)
        if len(hits) == 0:
            raise SystemExit(f"no example of '{what}' in these clips; try another --seed or more --clips")
        return tuple(hits[len(hits) // 2])  # one from the middle, not the earliest or latest

    picks = [
        ("on the real ball's path", "the model's ball is inside the ring", generated,
         first("on the path", states["on_track"] & has_ball & open_field & late), True),
        ("a ball somewhere else", "it moves like a ball, outside the ring", generated,
         first("somewhere else", states["elsewhere"] & has_ball & open_field & late & (apart > 8)), True),
        ("no ball", "nothing is found in the frame", generated,
         first("no ball", states["no_ball"] & has_ball & open_field & late & real_found), False),
    ]
    scale, cell = 3, 192
    canvas, origin = sheet(1, len(picks), cell, labels_above=1, labels_below=1)
    for c, (title, note, source, (n, t), mark) in enumerate(picks):
        top, left = origin(0, c)
        canvas[top : top + cell, left : left + cell] = enlarge(source[n, t], scale)
        draw_ring(canvas, centres[n, t], top, left, scale)
        if mark:
            draw_corners(canvas, positions[n, t], top, left, scale)
        write(canvas, top - LABEL, left, title)
        write(canvas, top + cell, left, note, SOFT, 11)
    save(OUT / "ball_states.png", canvas)


def pick_stretch(in_play: np.ndarray, random: np.ndarray, episode: np.ndarray, steps: int, share: tuple[float, float], skip: int = 30) -> int:
    """The first step from which `steps` steps lie in one episode, have a ball in play nearly throughout,
    and have a share of random presses inside `share` (lowest and highest)."""
    for start in range(skip, len(in_play) - steps + 1):
        window = slice(start, start + steps)
        if episode[start] != episode[start + steps - 1] or in_play[window].mean() < 0.95:
            continue
        if share[0] <= random[window].mean() <= share[1]:
            return start
    raise ValueError(f"no stretch of {steps} steps with a ball in play and {share[0]:.0%} to {share[1]:.0%} of presses random")


def play_stretch(random_fraction: float, share: tuple[float, float], steps: int, seed: int, played: int = 6000) -> dict:
    """`steps` steps of real play in the emulator by the scripted player: the 64x64 frames, and which presses were random.

    `random_fraction` is the player's share of random segments (0 turns its random presses off), and `share`
    is the lowest and highest share of random presses the stretch may have. The games are the ordinary kind,
    not the "skilled" ones.
    """
    from wm.data.policy import MixedPolicy
    from wm.env import ball_position, make_env, resize_frame

    env = make_env()
    policy = MixedPolicy(np.random.default_rng(seed), random_fraction=random_fraction, skilled_episode_fraction=0.0)
    raw, _ = env.reset(seed=seed)
    policy.reset()
    frames, in_play, random, episode, count = [], [], [], [], 0
    for _ in range(played):
        frames.append(resize_frame(raw))
        in_play.append(ball_position(env) is not None)
        action = policy.act(env, raw)
        random.append(policy.last_action_was_random)
        episode.append(count)
        raw, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raw, _ = env.reset()
            policy.reset()
            count += 1
    env.close()
    random = np.array(random)
    start = pick_stretch(np.array(in_play), random, np.array(episode), steps, share)
    return {"frames": np.stack(frames[start : start + steps]), "random": random[start : start + steps]}


def outline(canvas: np.ndarray, top: int, left: int, cell: int, colour=ACCENT, width: int = 2) -> None:
    """A frame of `width` pixels just outside the cell at (top, left), in the gap round it."""
    canvas[top - width : top + cell + width, left - width : left + cell + width][
        ~np.pad(np.ones((cell, cell), dtype=bool), width, constant_values=False)] = colour


def players_figure(args) -> None:
    """Two clips of real play side by side: the scripted player with its random presses off, and the player that made the data."""
    clips = (("only moves to where the ball will land", play_stretch(0.0, (0.0, 0.0), args.steps, args.seed)),
             ("with stretches of random presses", play_stretch(0.65, (0.30, 0.40), args.steps, args.seed)))
    for label, clip in clips:
        print(f"  {label}: {clip['random'].mean():.0%} of {args.steps} presses random")
    scale, cell = args.scale, 64 * args.scale
    out = []
    for t in range(args.steps):
        canvas, origin = sheet(1, len(clips), cell, labels_above=1, labels_below=1)
        for c, (label, clip) in enumerate(clips):
            top, left = origin(0, c)
            canvas[top : top + cell, left : left + cell] = enlarge(clip["frames"][t], scale)
            write(canvas, top - LABEL, left, label)
            if clip["random"][t]:
                outline(canvas, top, left, cell)
                write(canvas, top + cell, left, "pressing at random", ACCENT)
            else:
                write(canvas, top + cell, left, "moving to where the ball will land", SOFT)
        out.append(canvas)
    path = OUT / "players.gif"
    save_gif(path, np.stack(out))
    print(f"  saved {path}  ({out[0].shape[1]}x{out[0].shape[0]}, {len(out)} frames)")


FIGURES = {"latent": latent_figure, "autoencoders": autoencoders_figure, "rollouts": rollouts_figure,
           "states": states_figure, "players": players_figure}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figure", choices=list(FIGURES) + ["all"])
    parser.add_argument("--data", default=HELDOUT)
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    parser.add_argument("--seed", type=int, default=None, help="picks the clips and the static; each figure has its own default")
    parser.add_argument("--pixel", default=PIXEL)
    parser.add_argument("--latent", default=LATENT)
    parser.add_argument("--autoencoder", default="checkpoints/ae_v4/latest.pt")
    args = parser.parse_args()
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # What each figure shows by default. --seed overrides the seed for whichever figure is asked for.
    settings = {
        "latent": dict(frame=13),  # ball in open field, clear of the bricks and the paddle, so it can be seen in the latent
        "autoencoders": dict(rows=3),
        "rollouts": dict(seed=0, steps=75, count=4, scale=3),
        "states": dict(seed=0, clips=64),
        "players": dict(seed=0, steps=120, scale=4),
    }
    for name in FIGURES if args.figure == "all" else [args.figure]:
        chosen = dict(settings[name])
        if args.seed is not None and "seed" in chosen:
            chosen["seed"] = args.seed
        print(f"{name}:")
        FIGURES[name](argparse.Namespace(**{**vars(args), **chosen}))


if __name__ == "__main__":
    main()
