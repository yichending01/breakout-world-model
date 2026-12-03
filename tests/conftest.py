import pytest

from wm.data.collect import collect

# 400 emulator frames = 100 steps per episode, so a short collection crosses
# several episode boundaries, all of them truncations.
SHORT_EPISODE_FRAMES = 400
SEED = 3


@pytest.fixture(scope="session")
def short_dataset(tmp_path_factory):
    """1,000 frames collected with forced 100-step episodes."""
    path = tmp_path_factory.mktemp("short")
    collect(path, 1000, seed=SEED, max_frames_per_episode=SHORT_EPISODE_FRAMES)
    return path


@pytest.fixture(scope="session")
def natural_dataset(tmp_path_factory):
    """6,000 frames with normal episodes, which end by losing all lives."""
    path = tmp_path_factory.mktemp("natural")
    collect(path, 6000, seed=SEED)
    return path


@pytest.fixture(scope="session")
def encoded_dataset(short_dataset, tmp_path_factory):
    """A copy of the short dataset, encoded by a small untrained autoencoder saved as tiny_ae/latest.pt.

    Returns (dataset folder, autoencoder checkpoint path, the description wm.data.encode_dataset wrote).
    """
    import argparse
    import shutil

    import torch

    from wm.data.encode_dataset import encode_dataset
    from wm.train_autoencoder import build_autoencoder, save_checkpoint

    data = tmp_path_factory.mktemp("encoded") / "data"
    shutil.copytree(short_dataset, data)
    torch.manual_seed(0)
    settings = {"in_channels": 3, "out_channels": 4, "hidden_channels": 8}
    autoencoder = build_autoencoder(settings)
    path = tmp_path_factory.mktemp("autoencoders") / "tiny_ae" / "latest.pt"
    save_checkpoint(path, autoencoder, torch.optim.AdamW(autoencoder.parameters()), 7, settings, argparse.Namespace())
    return data, path, encode_dataset(path, data, device="cpu")
