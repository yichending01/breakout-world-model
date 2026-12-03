"""Find the paddle in a 64x64 frame, real or generated.
"""

from typing import NamedTuple

import numpy as np

PADDLE_ROWS = slice(57, 59)
PLAY_LEFT, PLAY_RIGHT = 3, 60  # first and last column the paddle can cover, measured on real frames
MIN_REDNESS = 40  # red minus the larger of green and blue; the real paddle scores about 105, its soft edges less
MIN_WIDTH = 3  # columns; the ball is 1 wide, the narrow paddle 4


class Paddle(NamedTuple):
    centre: float  # column of the paddle's centre, weighted by how red each column is
    left: int  # first column of the paddle
    right: int  # last column of the paddle


def find_paddle(frame: np.ndarray) -> Paddle | None:
    """The paddle in a (64, 64, 3) uint8 RGB frame, or None if there is no red bar in its rows.

    It takes the longest run of red columns, so a ball passing through the paddle's rows
    is ignored unless it touches the paddle.
    """
    band = frame[PADDLE_ROWS, PLAY_LEFT : PLAY_RIGHT + 1].astype(np.float32)
    redness = (band[..., 0] - band[..., 1:].max(axis=-1)).max(axis=0)  # one number per column
    lit = np.nonzero(redness >= MIN_REDNESS)[0]
    if len(lit) == 0:
        return None
    runs = np.split(lit, np.nonzero(np.diff(lit) > 1)[0] + 1)
    run = max(runs, key=len)
    if len(run) < MIN_WIDTH:
        return None
    weights = redness[run]
    centre = float((run * weights).sum() / weights.sum()) + PLAY_LEFT
    return Paddle(centre, int(run[0]) + PLAY_LEFT, int(run[-1]) + PLAY_LEFT)


def room_to_move(paddle: Paddle) -> int:
    """Columns between the paddle and the nearer wall."""
    return min(paddle.left - PLAY_LEFT, PLAY_RIGHT - paddle.right)
