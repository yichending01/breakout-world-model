"""Write GIFs, and lay out a rollout beside what the real game showed.

`save_gif` writes any stack of frames. `comparison_frames` builds the picture used for
rollout GIFs: one column per clip, the real game on the top row and the model's rollout
on the bottom row, with a caption above each row.

Pillow writes the files.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 15  # the emulator runs at 60 frames a second and the dataset keeps every 4th
BACKGROUND = 40  # grey level between cells, the same as frame_grid.make_grid
CAPTION_HEIGHT = 18
CAPTION_COLOUR = (230, 230, 230)
PAD = 2


def save_gif(path: str | Path, frames: np.ndarray, fps: float = FPS) -> None:
    """(T, H, W, 3) uint8 RGB frames -> an animated GIF that loops forever.

    A GIF frame holds at most 256 colours. Each frame gets its own palette, picked from
    that frame, with no dithering: dithering scatters single pixels of a nearby colour,
    which would look like extra balls. A frame with 256 colours or fewer is stored exactly.

    GIF timing is in hundredths of a second, so 15 frames a second is stored as 70 ms a frame.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"expected (T, H, W, 3) uint8 frames, got {frames.shape} {frames.dtype}")
    images = [
        Image.fromarray(frame).quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for frame in frames
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=max(20, round(100 / fps) * 10),
        loop=0,
        optimize=False,
        disposal=1,
    )


def _font(size: int = 13) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):  # older Pillow, or one built without FreeType
        return ImageFont.load_default()


def _caption(canvas: np.ndarray, top: int, text: str) -> None:
    """Write `text` into the caption strip of `canvas` that starts at row `top`."""
    strip = Image.fromarray(canvas[top : top + CAPTION_HEIGHT])
    ImageDraw.Draw(strip).text((PAD + 2, 1), text, fill=CAPTION_COLOUR, font=_font())
    canvas[top : top + CAPTION_HEIGHT] = np.asarray(strip)


def cell_origin(row: int, col: int, frame_size: int = 64, scale: int = 3) -> tuple[int, int]:
    """(top, left) of the cell for `row` (0 real, 1 model) and clip `col` in a comparison frame."""
    cell = frame_size * scale + PAD
    top = CAPTION_HEIGHT + row * (CAPTION_HEIGHT + cell) + PAD
    return top, PAD + col * cell


def comparison_frames(start: np.ndarray, real: np.ndarray, generated: np.ndarray, scale: int = 3) -> np.ndarray:
    """Frames of a GIF that plays the real game above the model's rollout.

        start      (N, C, H, W, 3) uint8   the C real frames every rollout was started from
        real       (N, T, H, W, 3) uint8   what the real game showed next
        generated  (N, T, H, W, 3) uint8   what the model produced, from the same start and actions

    Returns (C + T, height, width, 3) uint8. The first C frames show the start frames on
    both rows, so the two rows begin in step; after that the top row is `real` and the
    bottom row is `generated`. Captions say which is which and count the steps. Frames are
    enlarged with nearest-neighbour, so single pixels (the ball) stay sharp.
    """
    if real.shape != generated.shape:
        raise ValueError(f"real {real.shape} and generated {generated.shape} must have the same shape")
    clips, context, height, width, _ = start.shape
    if height != width:
        raise ValueError("frames must be square")
    steps = real.shape[1]
    top_row = np.concatenate([start, real], axis=1)
    bottom_row = np.concatenate([start, generated], axis=1)

    cell = height * scale + PAD
    canvas_height = 2 * (CAPTION_HEIGHT + cell) + PAD
    canvas_width = clips * cell + PAD
    out = np.full((context + steps, canvas_height, canvas_width, 3), BACKGROUND, dtype=np.uint8)

    for t in range(context + steps):
        canvas = out[t]
        for row, frames in enumerate((top_row, bottom_row)):
            for col in range(clips):
                big = np.repeat(np.repeat(frames[col, t], scale, axis=0), scale, axis=1)
                top, left = cell_origin(row, col, height, scale)
                canvas[top : top + height * scale, left : left + width * scale] = big
        if t < context:
            _caption(canvas, 0, f"real game   start frame {t + 1} of {context}")
            _caption(canvas, CAPTION_HEIGHT + cell, "world model   given the same start frames")
        else:
            step = t - context + 1
            _caption(canvas, 0, f"real game   step {step} of {steps}")
            _caption(canvas, CAPTION_HEIGHT + cell, "world model   generated from its own frames")
    return out
