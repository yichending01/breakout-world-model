"""Load a collected dataset and sample training windows that stay inside one episode."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CONTEXT = 4  # past frames and past actions the model is given; settled in the plan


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


def latent_paths(data_dir: str | Path, name: str) -> tuple[Path, Path]:
    """Where the latents called `name` and their description live inside a dataset folder."""
    data_dir = Path(data_dir)
    return data_dir / f"latents_{name}.npy", data_dir / f"latents_{name}.json"


class LatentWindowDataset(Dataset):
    """The same windows as WindowDataset, with each frame replaced by its latent (see wm.data.encode_dataset).

    Each item is a dict:
        frames   float32 (context + 1, 4, 16, 16): latents, not pictures; the last one is the target.
                 The key is still "frames" so the training loop reads both kinds the same way.
        actions  int64   (context,); actions[k] turned frame k into frame k + 1

    `scale` is applied to each window's latents before they are returned: the latent scale,
    which brings their spread to what the diffusion code expects. With scale=None the latents
    come back exactly as the encoder made them. `info` is the description saved with the latents.
    """

    def __init__(self, data_dir: str | Path, name: str, context: int = 4, in_memory: bool = True, scale=None):
        data_dir = Path(data_dir)
        latents_path, info_path = latent_paths(data_dir, name)
        if not latents_path.exists():
            raise FileNotFoundError(f"{latents_path} does not exist. Make it with: python -m wm.data.encode_dataset --autoencoder <checkpoint> --data {data_dir}")
        self.context = context
        self.scale = scale
        self.info = json.loads(info_path.read_text())
        self.latents = np.load(latents_path, mmap_mode=None if in_memory else "r")
        self.actions = np.load(data_dir / "actions.npy")
        self.episode_ids = np.load(data_dir / "episode_ids.npy")
        self.starts = valid_window_starts(self.episode_ids, context + 1)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        i = int(self.starts[index])
        latents = torch.from_numpy(np.array(self.latents[i : i + self.context + 1]))
        actions = torch.from_numpy(self.actions[i : i + self.context].astype(np.int64))
        return {"frames": latents if self.scale is None else self.scale(latents), "actions": actions}


def clips_at(dataset: WindowDataset, starts: np.ndarray, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The recorded stretches of play that begin at the given frame indices.

    Returns
        frames   float32 (len(starts), steps + 4, 3, 64, 64) in [-1, 1]
        actions  int64   (len(starts), steps + 3); actions[:, k] turned frames[:, k] into frames[:, k + 1]

    frames[:, :4] and actions are what `rollout.rollout` takes. frames[:, 4 + i] is what the
    real game showed where the rollout produces generated frame i. The caller must pick
    starts that leave the whole clip inside one episode: see `valid_window_starts`.
    """
    frames = np.stack([np.array(dataset.frames[i : i + steps + 4]) for i in starts])
    actions = np.stack([dataset.actions[i : i + steps + 3].astype(np.int64) for i in starts])
    return to_model_range(torch.from_numpy(frames).permute(0, 1, 4, 2, 3)), torch.from_numpy(actions)


def rollout_clips(dataset: WindowDataset, steps: int, count: int, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`count` recorded stretches of play, each long enough for a rollout of `steps` frames.

    Shapes and meaning as in `clips_at`. Every clip stays inside one episode. With
    seed=None the clips are spread evenly over the dataset, so the same call always
    returns the same clips; with a seed they are drawn at random.
    """
    starts = valid_window_starts(dataset.episode_ids, steps + 4)
    if len(starts) == 0:
        raise ValueError(f"no episode is long enough for a clip of {steps + 4} frames")
    if seed is None:
        picks = starts[np.linspace(0, len(starts) - 1, count).astype(int)]
    else:
        picks = np.sort(np.random.default_rng(seed).choice(starts, size=count, replace=len(starts) < count))
    return clips_at(dataset, picks, steps)
