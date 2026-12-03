"""Tile frames into one image for checking by eye.

    python -m wm.tools.frame_grid --data data/breakout --out data/breakout/grid.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def make_grid(frames: np.ndarray, cols: int = 8, scale: int = 3, pad: int = 2) -> np.ndarray:
    """(N, H, W, 3) uint8 RGB frames -> one RGB image, `cols` frames per row.

    Frames are enlarged with nearest-neighbour so single pixels (the ball) stay sharp.
    """
    n, height, width, _ = frames.shape
    rows = -(-n // cols)
    cell_h, cell_w = height * scale + pad, width * scale + pad
    grid = np.full((rows * cell_h + pad, cols * cell_w + pad, 3), 40, dtype=np.uint8)
    for k, frame in enumerate(frames):
        big = np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)
        top, left = pad + (k // cols) * cell_h, pad + (k % cols) * cell_w
        grid[top : top + height * scale, left : left + width * scale] = big
    return grid


def save_png(path: str | Path, rgb: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data/breakout")
    parser.add_argument("--out", default=None, help="default: <data>/grid.png")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    frames = np.load(Path(args.data) / "frames.npy", mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    picks = np.sort(rng.choice(len(frames), size=min(args.count, len(frames)), replace=False))
    out = args.out or str(Path(args.data) / "grid.png")
    save_png(out, make_grid(np.asarray(frames[picks]), cols=args.cols))
    print(f"Saved {len(picks)} random frames to {out}")


if __name__ == "__main__":
    main()
