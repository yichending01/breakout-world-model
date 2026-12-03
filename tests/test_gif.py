"""A GIF must hold the frames it was given, pixel for pixel, and the comparison layout must put each frame where it says."""

import numpy as np
import pytest
from PIL import Image

from wm.tools.gif import BACKGROUND, cell_origin, comparison_frames, save_gif


def read_gif(path) -> tuple[np.ndarray, list[int]]:
    """Every frame of a GIF as (T, H, W, 3) uint8, and each frame's duration in ms."""
    gif = Image.open(path)
    frames, durations = [], []
    for index in range(gif.n_frames):
        gif.seek(index)
        frames.append(np.asarray(gif.convert("RGB")))
        durations.append(gif.info["duration"])
    return np.stack(frames), durations


def breakout_like(count: int, seed: int = 0) -> np.ndarray:
    """Frames with a few flat colours and one lone dim-red pixel that moves: a stand-in for the ball."""
    rng = np.random.default_rng(seed)
    frames = np.zeros((count, 64, 64, 3), dtype=np.uint8)
    frames[:, 8:20] = rng.integers(0, 256, (1, 12, 1, 3), dtype=np.uint8)  # brick rows
    frames[:, :, :3] = 142  # wall
    for t in range(count):
        frames[t, 30 + t, 10 + 2 * t] = (200, 72, 72)
    return frames


# ---- save_gif ----


def test_gif_holds_every_frame_exactly(tmp_path):
    frames = breakout_like(6)
    save_gif(tmp_path / "a.gif", frames)
    back, _ = read_gif(tmp_path / "a.gif")
    assert back.shape == frames.shape
    assert np.array_equal(back, frames)


def test_a_single_ball_pixel_survives(tmp_path):
    # The reason OpenCV's writer was rejected: it shifted colours enough to lose a one-pixel ball.
    frames = breakout_like(6)
    save_gif(tmp_path / "a.gif", frames)
    back, _ = read_gif(tmp_path / "a.gif")
    for t in range(6):
        assert tuple(back[t, 30 + t, 10 + 2 * t]) == (200, 72, 72)
        assert tuple(back[t, 31 + t, 10 + 2 * t]) == (0, 0, 0)  # and nothing is smeared beside it


def test_frames_with_more_than_256_colours_stay_close_and_are_not_dithered(tmp_path):
    # Generated frames can hold more colours than a GIF frame allows. A flat area must stay flat.
    rng = np.random.default_rng(1)
    frames = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    frames[:, :32] = rng.integers(0, 256, (2, 32, 64, 3), dtype=np.uint8)  # 2,048 random colours
    frames[:, 32:] = (10, 20, 30)
    save_gif(tmp_path / "a.gif", frames)
    back, _ = read_gif(tmp_path / "a.gif")
    flat = back[:, 32:].reshape(-1, 3)
    assert len(np.unique(flat, axis=0)) == 1
    assert np.abs(flat[0].astype(int) - (10, 20, 30)).max() <= 8


def test_real_dataset_frames_survive_exactly(tmp_path, short_dataset):
    frames = np.load(short_dataset / "frames.npy")[100:140]
    save_gif(tmp_path / "a.gif", frames)
    back, _ = read_gif(tmp_path / "a.gif")
    assert np.array_equal(back, frames)


def test_gif_plays_at_about_15_frames_a_second_and_loops(tmp_path):
    save_gif(tmp_path / "a.gif", breakout_like(4))
    _, durations = read_gif(tmp_path / "a.gif")
    assert durations == [70] * 4  # GIF timing is in hundredths of a second: 1/15 s rounds to 70 ms
    assert Image.open(tmp_path / "a.gif").info["loop"] == 0


def test_save_gif_refuses_float_frames(tmp_path):
    with pytest.raises(ValueError):
        save_gif(tmp_path / "a.gif", np.zeros((2, 64, 64, 3), dtype=np.float32))


# ---- comparison_frames ----

CLIPS, CONTEXT, STEPS, SCALE = 3, 4, 5, 2


def flat(shape: tuple[int, ...], offset: int) -> np.ndarray:
    """Frames where clip n, time t is the flat grey level offset + 10 n + t, so every cell is recognisable."""
    clips, time = shape
    levels = offset + 10 * np.arange(clips)[:, None] + np.arange(time)[None, :]
    return np.broadcast_to(levels[:, :, None, None, None], (clips, time, 64, 64, 3)).astype(np.uint8).copy()


@pytest.fixture(scope="module")
def layout():
    start, real, generated = flat((CLIPS, CONTEXT), 50), flat((CLIPS, STEPS), 100), flat((CLIPS, STEPS), 200)
    return start, real, generated, comparison_frames(start, real, generated, scale=SCALE)


def cell(frame: np.ndarray, row: int, col: int) -> np.ndarray:
    top, left = cell_origin(row, col, 64, SCALE)
    return frame[top : top + 64 * SCALE, left : left + 64 * SCALE]


def test_there_is_one_gif_frame_per_start_frame_and_per_step(layout):
    *_, out = layout
    assert out.shape[0] == CONTEXT + STEPS
    assert out.dtype == np.uint8 and out.shape[-1] == 3


def test_start_frames_show_on_both_rows(layout):
    start, _, _, out = layout
    for t in range(CONTEXT):
        for col in range(CLIPS):
            assert (cell(out[t], 0, col) == start[col, t, 0, 0, 0]).all()
            assert (cell(out[t], 1, col) == start[col, t, 0, 0, 0]).all()


def test_after_the_start_the_top_row_is_real_and_the_bottom_row_is_generated(layout):
    _, real, generated, out = layout
    for step in range(STEPS):
        for col in range(CLIPS):
            assert (cell(out[CONTEXT + step], 0, col) == real[col, step, 0, 0, 0]).all()
            assert (cell(out[CONTEXT + step], 1, col) == generated[col, step, 0, 0, 0]).all()


def test_frames_are_enlarged_without_blurring():
    # One lit pixel becomes one SCALE x SCALE block, with untouched neighbours.
    start = np.zeros((1, 4, 64, 64, 3), dtype=np.uint8)
    real = np.zeros((1, 1, 64, 64, 3), dtype=np.uint8)
    generated = real.copy()
    generated[0, 0, 40, 25] = (200, 72, 72)
    out = comparison_frames(start, real, generated, scale=SCALE)
    block = cell(out[4], 1, 0)
    lit = (block != 0).any(axis=-1)
    assert lit.sum() == SCALE * SCALE
    assert lit[40 * SCALE : 41 * SCALE, 25 * SCALE : 26 * SCALE].all()
    assert not (cell(out[4], 0, 0) != 0).any()


def test_cells_do_not_touch_and_captions_are_written(layout):
    *_, out = layout
    frame = out[CONTEXT]
    top, left = cell_origin(0, 1, 64, SCALE)
    assert (frame[top : top + 64 * SCALE, left - 1] == BACKGROUND).all()  # the gap between clip 0 and clip 1
    first_caption, second_caption = frame[: top - 2], frame[cell_origin(1, 0, 64, SCALE)[0] - 18 : cell_origin(1, 0, 64, SCALE)[0] - 2]
    assert (first_caption != BACKGROUND).any() and (second_caption != BACKGROUND).any()
    assert not np.array_equal(out[0][: top - 2], out[CONTEXT][: top - 2])  # the top caption changes after the start frames


def test_comparison_refuses_rows_of_different_lengths():
    with pytest.raises(ValueError):
        comparison_frames(flat((1, 4), 0), flat((1, 5), 0), flat((1, 6), 0))
