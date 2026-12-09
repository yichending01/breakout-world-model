"""The drawing helpers behind the page's figures: sizes, positions, and what is left untouched.

The figures themselves need the trained models and are checked by eye; these are the parts that
can be wrong without it showing.
"""

import numpy as np
import pytest

from wm.checks.ball_survival import ON_TRACK
from wm.tools.frame_grid import make_grid
from page.figures import (ACCENT, GAP, LABEL, PAGE, cells_of_preview, close_up, crop_round, draw_corners, draw_ring, enlarge,
                          outline, pick_stretch, ring_centre, sheet)


def test_enlarging_repeats_each_pixel_and_mixes_none():
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    big = enlarge(image, 3)
    assert big.shape == (6, 6, 3)
    assert (big[0:3, 3:6] == image[0, 1]).all() and (big[3:6, 0:3] == image[1, 0]).all()
    assert set(map(tuple, big.reshape(-1, 3))) == set(map(tuple, image.reshape(-1, 3)))


def test_a_sheet_is_page_coloured_and_its_cells_do_not_touch_or_overhang():
    canvas, origin = sheet(rows=2, cols=3, cell=64, labels_above=1, labels_below=2)
    assert (canvas == np.array(PAGE, dtype=np.uint8)).all()
    assert origin(0, 0) == (GAP + LABEL, GAP)
    top, left = origin(1, 2)
    assert left - origin(1, 1)[1] == 64 + GAP
    assert top - origin(0, 2)[0] == LABEL + 64 + 2 * LABEL + GAP
    assert top + 64 + 2 * LABEL + GAP == canvas.shape[0] and left + 64 + GAP == canvas.shape[1]


def test_a_position_lands_on_the_middle_of_its_enlarged_pixel():
    # Pixel (row 2, col 5) at 4x, in a cell whose corner is at (top 10, left 100): x from the column, y from the row.
    assert ring_centre(np.array([2.0, 5.0]), top=10, left=100, scale=4) == (122.0, 20.0)


def test_the_ring_is_the_width_of_the_check_and_leaves_its_middle_alone():
    canvas = np.zeros((64, 64, 3), dtype=np.uint8)
    draw_ring(canvas, np.array([7.5, 7.5]), top=0, left=0, scale=4)
    rows, cols = np.nonzero(canvas.any(axis=2))
    assert cols.max() - cols.min() == pytest.approx(2 * ON_TRACK * 4, abs=1)
    assert rows.max() - rows.min() == pytest.approx(2 * ON_TRACK * 4, abs=1)
    assert not canvas[28:36, 28:36].any()


def test_no_ball_means_nothing_is_drawn():
    canvas = np.zeros((32, 32, 3), dtype=np.uint8)
    nowhere = np.array([np.nan, np.nan])
    draw_ring(canvas, nowhere, 0, 0, 2)
    draw_corners(canvas, nowhere, 0, 0, 2)
    assert not canvas.any()


def test_a_crop_is_centred_on_the_ball_and_stays_inside_the_frame():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[30, 40] = 255
    crop = crop_round(image, np.array([30.0, 40.0]), half=6)
    assert crop.shape == (12, 12, 3)
    assert crop[5, 5].all() and crop.sum() == 3 * 255
    assert crop_round(image, np.array([1.0, 63.0]), half=6).shape == (12, 12, 3)


def test_frames_cut_back_out_of_a_grid_are_the_frames_that_went_in():
    frames = np.random.default_rng(0).integers(0, 256, size=(16, 64, 64, 3), dtype=np.uint8)
    assert (cells_of_preview(make_grid(frames)) == frames).all()


def test_closing_up_cuts_tall_empty_bands_and_leaves_the_pictures_alone():
    canvas, origin = sheet(rows=2, cols=1, cell=16, labels_above=1, labels_below=1)
    for row in range(2):
        top, left = origin(row, 0)
        canvas[top : top + 16, left : left + 16] = (200, 10 * row, 0)
    closed = close_up(canvas, keep=GAP)
    # Each empty band is now GAP tall: above the first cell, between the two, and below the last.
    assert closed.shape == (GAP + 16 + GAP + 16 + GAP, canvas.shape[1], 3)
    assert (closed[GAP : GAP + 16, GAP : GAP + 16] == (200, 0, 0)).all()
    assert (closed[2 * GAP + 16 : 2 * GAP + 32, GAP : GAP + 16] == (200, 10, 0)).all()


def test_closing_up_keeps_a_row_that_has_a_note_in_it():
    canvas, origin = sheet(rows=1, cols=1, cell=16, labels_below=1)
    top, left = origin(0, 0)
    canvas[top : top + 16, left : left + 16] = (200, 0, 0)
    canvas[top + 16 + 4, left + 2] = (255, 255, 255)  # one lit pixel of a note, 4 rows under the cell
    closed = close_up(canvas, keep=2)
    assert closed.shape[0] == 2 + 16 + 2 + 1 + 2
    assert (closed[2 + 16 + 2, left + 2] == 255).all()


def test_a_stretch_is_picked_with_a_ball_in_play_one_episode_and_the_share_of_random_presses_asked_for():
    steps = 200
    in_play, random, episode = np.ones(steps, dtype=bool), np.zeros(steps, dtype=bool), np.zeros(steps, dtype=int)
    in_play[40:60] = False  # no ball for 20 steps
    episode[100:] = 1  # a new game starts at step 100
    random[110:130] = True
    # No random presses: the first 20 steps after the skipped opening with a ball in at least 19 of them.
    assert pick_stretch(in_play, random, episode, 20, (0.0, 0.0), skip=30) == 59
    # Half random: the stretch has to lie inside the second game, round the random presses.
    start = pick_stretch(in_play, random, episode, 20, (0.5, 0.5), skip=30)
    assert start == 100 and random[start : start + 20].mean() == 0.5
    # A stretch may not run from one game into the next.
    assert pick_stretch(in_play, np.zeros(steps, dtype=bool), episode, 30, (0.0, 0.0), skip=75) == 100
    with pytest.raises(ValueError, match="no stretch"):
        pick_stretch(in_play, random, episode, 40, (0.9, 1.0))  # only 20 presses are random, so no 40 steps are nine tenths random


def test_an_outline_goes_round_a_cell_and_leaves_the_cell_alone():
    canvas, origin = sheet(rows=1, cols=2, cell=16)
    top, left = origin(0, 1)
    canvas[top : top + 16, left : left + 16] = 7
    outline(canvas, top, left, 16, width=2)
    assert (canvas[top : top + 16, left : left + 16] == 7).all()
    assert (canvas[top - 2 : top, left - 2 : left + 18] == np.array(ACCENT, dtype=np.uint8)).all()
    assert (canvas[top - 2 : top + 18, left + 16 : left + 18] == np.array(ACCENT, dtype=np.uint8)).all()
    assert (canvas[:, : left - 2] == np.array(PAGE, dtype=np.uint8)).all()  # the cell beside it is untouched
