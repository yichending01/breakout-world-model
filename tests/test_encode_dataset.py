"""Encoding a dataset must save one latent per frame, in order, with an honest description of them."""

import json

import numpy as np
import pytest
import torch

from wm.dataset import latent_paths, to_model_range
from wm.train_autoencoder import load_autoencoder


def test_one_latent_per_frame_named_after_the_autoencoders_folder(encoded_dataset):
    data, _, info = encoded_dataset
    latents_path, info_path = latent_paths(data, "tiny_ae")
    latents = np.load(latents_path, mmap_mode="r")
    assert info["name"] == "tiny_ae"
    assert latents.shape == (1000, 4, 16, 16) and latents.dtype == np.float32
    assert info["frames"] == 1000 and info["latent_shape"] == [4, 16, 16]
    assert json.loads(info_path.read_text()) == info


def test_each_latent_is_the_encoding_of_its_own_frame(encoded_dataset):
    data, path, _ = encoded_dataset
    autoencoder, _ = load_autoencoder(path)
    frames = np.load(data / "frames.npy", mmap_mode="r")
    latents = np.load(latent_paths(data, "tiny_ae")[0], mmap_mode="r")
    for i in (0, 1, 499, 500, 999):  # 499 and 500 sit either side of a batch boundary
        frame = to_model_range(torch.from_numpy(np.array(frames[i : i + 1])).permute(0, 3, 1, 2))
        with torch.no_grad():
            expected = autoencoder.encode(frame)[0]
        assert torch.allclose(torch.from_numpy(np.array(latents[i])), expected, atol=1e-5), i


def test_the_description_matches_the_saved_latents(encoded_dataset):
    data, path, info = encoded_dataset
    latents = np.load(latent_paths(data, "tiny_ae")[0]).astype(np.float64)
    assert info["spread"] == pytest.approx(latents.std(), rel=1e-5)
    assert info["mean"] == pytest.approx(latents.mean(), abs=1e-6)
    assert info["channel_spread"] == pytest.approx(latents.std(axis=(0, 2, 3)), rel=1e-5)
    assert info["channel_mean"] == pytest.approx(latents.mean(axis=(0, 2, 3)), abs=1e-6)
    assert info["autoencoder"] == str(path) and info["autoencoder_step"] == 7
    assert info["autoencoder_settings"] == {"in_channels": 3, "out_channels": 4, "hidden_channels": 8}
