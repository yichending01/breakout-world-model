"""Breakout environment helpers: creation, resizing, and emulator ground truth."""

import ale_py
import cv2
import gymnasium as gym
import numpy as np

ENV_ID = "ALE/Breakout-v5"
FRAME_SIZE = 64
FPS = 15  # frames a second in a dataset: the emulator runs at 60 and each step holds its action for 4 of them

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
NUM_ACTIONS = 4

# Raw screen geometry (210x160), measured from the emulator.
RAW_HEIGHT, RAW_WIDTH = 210, 160
BALL_WIDTH, BALL_HEIGHT = 2, 4
PADDLE_TOP = 189  # first row of the paddle
PADDLE_ROW = 190  # a row that always crosses the paddle
WALL_LEFT, WALL_RIGHT = 8, 152  # play area is WALL_LEFT <= x < WALL_RIGHT

# RAM addresses, measured against the rendered screen.
_RAM_PADDLE_X = 72  # left edge of paddle = value - 47
_RAM_BALL_X = 99  # left edge of ball = value - 49
_RAM_BALL_Y = 101  # top edge of ball = value + 9; 0 means no ball in play

gym.register_envs(ale_py)


def make_env(max_frames_per_episode: int | None = None) -> gym.Env:
    """Breakout with sticky actions off and no preprocessing wrapper.

    max_frames_per_episode shortens the truncation limit (in emulator frames,
    4 per step). It exists so tests can force truncated episodes.
    """
    kwargs = {}
    if max_frames_per_episode is not None:
        kwargs["max_num_frames_per_episode"] = max_frames_per_episode
    return gym.make(ENV_ID, repeat_action_probability=0, **kwargs)


def resize_frame(frame: np.ndarray) -> np.ndarray:
    """Raw 210x160 RGB frame -> 64x64 RGB uint8, area interpolation."""
    return cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)


def ball_position(env: gym.Env) -> tuple[int, int] | None:
    """Top-left (x, y) of the ball on the raw screen, or None if no ball is in play."""
    ram = env.unwrapped.ale.getRAM()
    if ram[_RAM_BALL_Y] == 0:
        return None
    return int(ram[_RAM_BALL_X]) - 49, int(ram[_RAM_BALL_Y]) + 9


def paddle_center(frame: np.ndarray) -> float | None:
    """Horizontal centre of the paddle on a raw frame, or None if not visible.

    Read from pixels rather than RAM because the paddle changes width
    (16 px, then 8 px after the ball reaches the top wall).
    """
    row = frame[PADDLE_ROW, 8:152]
    xs = np.nonzero(row.any(axis=-1))[0]
    if len(xs) == 0:
        return None
    return 8 + (xs[0] + xs[-1]) / 2


def raw_to_small(x: float, y: float) -> tuple[float, float]:
    """Raw-screen point -> (row, col) in 64x64 pixel-index coordinates."""
    col = x * FRAME_SIZE / RAW_WIDTH - 0.5
    row = y * FRAME_SIZE / RAW_HEIGHT - 0.5
    return row, col
