"""The paddle finder must agree with the emulator on real frames and cope with what generated frames do."""

import numpy as np
import pytest

from wm.env import LEFT, PADDLE_ROW, RIGHT, WALL_LEFT, WALL_RIGHT, make_env, raw_to_small, resize_frame
from wm.checks.paddle import PLAY_LEFT, PLAY_RIGHT, Paddle, find_paddle, room_to_move

PADDLE_COLOUR = (200, 72, 72)


def frame_with_paddle(left: int, width: int = 7, brightness: float = 0.82) -> np.ndarray:
    """A black 64x64 frame with a red bar where the real paddle sits: full strength in row 58, dimmer in 57."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    colour = np.array(PADDLE_COLOUR) * brightness
    frame[58, left : left + width] = colour
    frame[57, left : left + width] = colour * 0.5
    return frame


# ---- against the emulator ----


def raw_paddle_centre(raw: np.ndarray) -> float | None:
    """Centre of the paddle on a raw 210x160 frame: the longest lit run in the paddle's row.

    env.paddle_center takes the first and last lit pixel of the row instead, which lands
    between the ball and the paddle whenever the ball is crossing that row.
    """
    lit = np.nonzero(raw[PADDLE_ROW, WALL_LEFT:WALL_RIGHT].any(axis=-1))[0]
    if len(lit) == 0:
        return None
    run = max(np.split(lit, np.nonzero(np.diff(lit) > 1)[0] + 1), key=len)
    return WALL_LEFT + (run[0] + run[-1]) / 2


@pytest.fixture(scope="module")
def emulator_frames():
    """Raw frames from 600 steps of mostly left and right, so the paddle visits both walls."""
    env = make_env()
    raw, _ = env.reset(seed=5)
    rng = np.random.default_rng(5)
    frames, action = [raw], RIGHT
    for step in range(600):
        if step % 12 == 0:
            action = int(rng.choice([LEFT, RIGHT, 0, 1]))
        raw, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raw, _ = env.reset()
        frames.append(raw)
    env.close()
    return frames


def test_finder_agrees_with_the_emulator_to_within_a_pixel(emulator_frames):
    errors = []
    for raw in emulator_frames:
        truth = raw_paddle_centre(raw)
        found = find_paddle(resize_frame(raw))
        assert (truth is None) == (found is None)
        if truth is not None:
            _, col = raw_to_small(truth, PADDLE_ROW)
            errors.append(abs(found.centre - col))
    assert len(errors) > 500
    assert max(errors) < 0.75
    assert np.mean(errors) < 0.4


def test_the_paddle_stays_inside_the_play_columns(emulator_frames):
    found = [find_paddle(resize_frame(raw)) for raw in emulator_frames]
    lefts = [p.left for p in found if p is not None]
    rights = [p.right for p in found if p is not None]
    assert min(lefts) >= PLAY_LEFT and max(rights) <= PLAY_RIGHT
    assert min(lefts) <= PLAY_LEFT + 1 and max(rights) >= PLAY_RIGHT - 1  # the run reached both walls


def test_finder_works_on_every_dataset_frame(natural_dataset):
    frames = np.load(natural_dataset / "frames.npy")
    assert all(find_paddle(frame) is not None for frame in frames[::7])


# ---- on made-up frames ----


@pytest.mark.parametrize("left", [3, 20, 41, 54])
def test_finder_reports_centre_and_edges(left):
    paddle = find_paddle(frame_with_paddle(left))
    assert paddle == Paddle(pytest.approx(left + 3.0), left, left + 6)


def test_narrow_paddle_is_found():
    assert find_paddle(frame_with_paddle(30, width=4)).centre == pytest.approx(31.5)


def test_centre_moves_by_less_than_a_column_when_the_paddle_does():
    # A paddle halfway between two columns shows as soft edges; the centre should land between.
    frame = frame_with_paddle(30)
    frame[58, 30] = np.array(PADDLE_COLOUR) * 0.41
    frame[58, 37] = np.array(PADDLE_COLOUR) * 0.41
    assert find_paddle(frame).centre == pytest.approx(33.5, abs=0.05)


def test_an_empty_frame_has_no_paddle():
    assert find_paddle(np.zeros((64, 64, 3), dtype=np.uint8)) is None


def test_a_ball_in_the_paddle_rows_is_not_the_paddle():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[58, 20] = PADDLE_COLOUR
    assert find_paddle(frame) is None
    with_paddle = frame_with_paddle(40)
    with_paddle[58, 20] = PADDLE_COLOUR
    assert find_paddle(with_paddle).centre == pytest.approx(43.0)


def test_grey_walls_and_white_noise_are_not_red():
    frame = np.full((64, 64, 3), 142, dtype=np.uint8)
    assert find_paddle(frame) is None
    rng = np.random.default_rng(0)
    speckle = rng.integers(0, 40, (64, 64, 3), dtype=np.uint8)  # the dark speckle of a drifting rollout
    assert find_paddle(speckle) is None


def test_a_dimmer_blurred_paddle_is_still_found():
    # Generated paddles are often fainter than the real one.
    paddle = find_paddle(frame_with_paddle(25, brightness=0.45))
    assert paddle is not None and paddle.centre == pytest.approx(28.0)


def test_room_to_move_is_the_distance_to_the_nearer_wall():
    assert room_to_move(Paddle(6.0, 3, 9)) == 0
    assert room_to_move(Paddle(20.0, 17, 23)) == 14
    assert room_to_move(Paddle(54.0, 51, 57)) == 3
