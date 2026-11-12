"""Load a collected dataset and sample training windows that stay inside one episode."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def to_model_range(frames_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float32 [-1, 1]. Use this going into the model."""
    return frames_uint8.float() / 127.5 - 1.0


def to_uint8(frames_float: torch.Tensor) -> torch.Tensor:
    """float [-1, 1] -> uint8 [0, 255]. Use this on anything coming out of the model."""
    return ((frames_float.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)


def valid_window_starts(episode_ids: np.ndarray, window: int) -> np.ndarray:
    """Indices i where frames i .. i + window - 1 all belong to one episode.

    Episode ids never decrease, so first == last means the whole window matches.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    if len(episode_ids) < window:
        return np.empty(0, dtype=np.int64)
    last = len(episode_ids) - window + 1
    return np.nonzero(episode_ids[:last] == episode_ids[window - 1 :])[0]


class WindowDataset(Dataset):
    """Windows of `context` past frames plus the next frame, with the actions between them.

    Each item is a dict:
        frames   float32 (context + 1, 3, 64, 64) in [-1, 1]; the last one is the target
        actions  int64   (context,); actions[k] turned frames[k] into frames[k + 1]

    With context=0 an item is a single frame and an empty action tensor, which
    is what unconditional single-frame diffusion needs.
    """

    def __init__(self, data_dir: str | Path, context: int = 4, in_memory: bool = True):
        data_dir = Path(data_dir)
        self.context = context
        self.frames = np.load(data_dir / "frames.npy", mmap_mode=None if in_memory else "r")
        self.actions = np.load(data_dir / "actions.npy")
        self.episode_ids = np.load(data_dir / "episode_ids.npy")
        self.starts = valid_window_starts(self.episode_ids, context + 1)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        i = int(self.starts[index])
        frames = torch.from_numpy(np.array(self.frames[i : i + self.context + 1]))
        actions = torch.from_numpy(self.actions[i : i + self.context].astype(np.int64))
        return {
            "frames": to_model_range(frames.permute(0, 3, 1, 2)),
            "actions": actions,
        }
