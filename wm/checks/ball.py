"""Find the ball in a 64x64 Breakout frame.

The ball is 2x4 px on the raw screen: 0.8 px wide and 1.2 px tall here. Its
light lands on 1 to 6 pixels depending on where it sits on the pixel grid,
and blur spreads it further, but the total stays about the same: roughly 195
brightness units for the red ball (0.8 x 1.2 x 200) and 140 for the grey ball
above the bricks. Everything else on screen is much heavier: a single brick or
a short paddle carries 500 or more. So the detector looks for a small group of
lit pixels whose total brightness ("mass") is ball-sized.

Steps:

1. Brightness is the largest colour channel. The top rows (score, top wall)
   are skipped.
2. Each column's median is subtracted. This removes the side walls wherever
   they are and however thick, and any even background level. Columns that
   are mostly wall are ignored.
3. Whatever is 5 or more pixels wide in its row is removed: brick rows, the
   long paddle, and their blurred edges.
4. Blur-tolerant pass: what is left is grouped into blobs. A blob is a
   candidate if its mass is between min_mass and max_mass, it fits in 5x5
   pixels, and it stands well clear of any wide thing underneath it.
5. Sharp pass: lit runs of at most 2 pixels in a row, grouped the same way.
   Because it works row by row it finds a ball directly above or below a
   single brick or a short paddle, which step 4 merges with its neighbour.
6. The heaviest candidate wins.

Thresholds rise with the frame's noise level, measured from the background.

What it tolerates, measured on real frames with synthetic changes: side walls
a pixel thicker or thinner, the whole picture shifted by any amount up to 2
px, Gaussian blur up to sigma 1.0, pixel noise up to sigma 10.

What it cannot find:
- a ball drawn over intact bricks: it takes the colour of the brick row and
  is invisible on the original screen too;
- a ball with a brick or another lit pixel immediately to its left or right,
  including most single-brick gaps;
- a blurred ball touching a single brick or a short paddle;
- a ball blurred beyond about sigma 1.0, or with under 15% of its light left.

It can also be fooled when the whole frame is darker than about half normal
brightness, because bricks and paddle then weigh as little as a ball.

This is a tool for measuring, not a definition of what counts as "ball
survived". min_mass and max_mass are the knobs for that.
"""

import cv2
import numpy as np

# The score and the top wall fill rows 0-9. A few rows either way is harmless:
# wall rows inside the search area are wide and get removed in step 3.
TOP_ROWS = 10

# Structures at least this many pixels wide in a row are not the ball. A single
# brick is 3.2 px, so 5 leaves it whole for the mass test to reject.
WIDE = 5
_WIDE_KERNEL = np.ones((1, WIDE), np.uint8)

# Total brightness of a candidate. A real ball measures 140 to 195; the lightest
# other object, one row of a single brick, measures about 500.
DEFAULT_MIN_MASS = 30.0
DEFAULT_MAX_MASS = 300.0

# A pixel counts as lit above DARK, or above NOISE_FLOOR x noise if that is higher.
# A candidate must also weigh at least NOISE_MASS x noise.
DARK = 10.0
NOISE_FLOOR = 3.0
NOISE_MASS = 6.0

# A candidate's brightest pixel must be this many times brighter than the wide
# structure under it (blur-tolerant pass) or than the lit threshold (sharp pass).
PROMINENCE = 3.0


def _short_runs(lit: np.ndarray) -> np.ndarray:
    """Pixels that belong to a horizontal run of 1 or 2 lit pixels."""
    padded = np.pad(lit, ((0, 0), (2, 2)))
    left1, left2 = padded[:, 1:-3], padded[:, :-4]
    right1, right2 = padded[:, 3:-1], padded[:, 4:]
    alone = ~left1 & ~right1
    right_of_pair = left1 & ~left2 & ~right1
    left_of_pair = right1 & ~right2 & ~left1
    return lit & (alone | right_of_pair | left_of_pair)


def _blobs(mask: np.ndarray, values: np.ndarray, max_width: int, max_height: int):
    """Connected groups of mask pixels that fit the size limit.

    Yields (mass, row, col, peak_row, peak_col): the sum of `values` over the
    group, its brightness-weighted centre, and its brightest pixel.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for label in range(1, count):
        left, top, width, height, _ = stats[label]
        if width > max_width or height > max_height:
            continue
        patch = values[top : top + height, left : left + width]
        patch = patch * (labels[top : top + height, left : left + width] == label)
        mass = float(patch.sum())
        rows, cols = np.mgrid[top : top + height, left : left + width]
        peak_row, peak_col = np.unravel_index(int(patch.argmax()), patch.shape)
        yield (
            mass,
            float((rows * patch).sum() / mass),
            float((cols * patch).sum() / mass),
            top + int(peak_row),
            left + int(peak_col),
        )


def detect_ball(
    frame: np.ndarray, min_mass: float = DEFAULT_MIN_MASS, max_mass: float = DEFAULT_MAX_MASS
) -> tuple[float, float] | None:
    """Return the ball's (row, col) centre in a 64x64 uint8 RGB frame, or None.

    The centre is brightness-weighted, in pixel-index coordinates. min_mass and
    max_mass bound the total brightness of what counts as a ball; a real ball
    measures 140 to 195.
    """
    if frame.shape != (64, 64, 3) or frame.dtype != np.uint8:
        raise ValueError(f"expected a (64, 64, 3) uint8 frame, got {frame.shape} {frame.dtype}")

    brightness = frame[TOP_ROWS:].max(axis=-1).astype(np.float32)
    column_level = np.median(brightness, axis=0)
    above_column = brightness - column_level
    noise = 1.4826 * float(np.median(np.abs(above_column)))  # robust standard deviation of the background
    field = np.clip(above_column, 0, None)
    if column_level.max() > 30:
        field[:, column_level > 0.5 * column_level.max()] = 0  # wall columns

    lit = max(DARK, NOISE_FLOOR * noise)
    lightest = max(min_mass, NOISE_MASS * noise)

    # Blur-tolerant pass. Replicating the border makes anything touching the
    # edge of the frame count as wide.
    wide = cv2.morphologyEx(field, cv2.MORPH_OPEN, _WIDE_KERNEL, borderType=cv2.BORDER_REPLICATE)
    narrow = field - wide
    candidates = [
        blob for blob in _blobs(narrow > lit, narrow, 5, 5) if narrow[blob[3], blob[4]] >= PROMINENCE * wide[blob[3], blob[4]]
    ]
    # Sharp pass.
    candidates += [
        blob for blob in _blobs(_short_runs(field > lit), field, 2, 3) if field[blob[3], blob[4]] > PROMINENCE * lit
    ]

    candidates = [blob for blob in candidates if lightest <= blob[0] <= max_mass]
    if not candidates:
        return None
    _, row, col, _, _ = max(candidates)
    return TOP_ROWS + row, col
