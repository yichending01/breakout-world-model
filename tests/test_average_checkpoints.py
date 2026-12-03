"""Averaging checkpoints must give the mean of the trained weights and a file the check scripts can load."""

import pytest
import torch

from wm.tools.average_checkpoints import average_checkpoints, average_weights
from wm.train import build_unet, load_checkpoint

SETTINGS = {"in_channels": 15, "out_channels": 3, "hidden_channels": 64, "v_size": 256}


def save(path, step: int, seed: int, settings=SETTINGS):
    torch.manual_seed(seed)
    unet = build_unet(settings)
    torch.save({"step": step, "unet": unet.state_dict(), "unet_settings": settings}, path)
    return unet.state_dict()


def test_trained_weights_are_the_mean_and_fixed_buffers_are_copied():
    torch.manual_seed(0)
    unet = build_unet(SETTINGS)
    first = {name: value.clone() for name, value in unet.state_dict().items()}
    second = {name: value + 2.0 for name, value in first.items()}
    averaged = average_weights(unet, [first, second])
    assert torch.allclose(averaged["first_conv.weight"], first["first_conv.weight"] + 1.0)
    assert torch.allclose(averaged["action_embedding.weight"], first["action_embedding.weight"] + 1.0)
    # The noise frequencies are fixed at creation, not trained: taken from the last checkpoint as they are.
    assert torch.equal(averaged["noise_embedding.freqs"], second["noise_embedding.freqs"])
    assert set(averaged) == set(first)


def test_averaged_checkpoint_loads_and_carries_the_last_step(tmp_path):
    a = save(tmp_path / "step_0000010.pt", 10, seed=1)
    b = save(tmp_path / "step_0000020.pt", 20, seed=2)
    out = tmp_path / "avg" / "step_0000020.pt"
    result = average_checkpoints([tmp_path / "step_0000010.pt", tmp_path / "step_0000020.pt"], out)
    assert result["step"] == 20 and result["averaged_from"] == [10, 20]
    unet, checkpoint = load_checkpoint(out)
    assert checkpoint["step"] == 20 and checkpoint["weights_loaded"] == "average"
    assert torch.allclose(unet.state_dict()["last_conv.weight"], (a["last_conv.weight"] + b["last_conv.weight"]) / 2)
    assert "optimizer" not in checkpoint  # weights only: nothing to resume training from


def test_checkpoints_of_different_networks_are_refused(tmp_path):
    save(tmp_path / "a.pt", 10, seed=1)
    save(tmp_path / "b.pt", 20, seed=2, settings={**SETTINGS, "hidden_channels": 32})
    with pytest.raises(SystemExit):
        average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"], tmp_path / "out.pt")


# ---- models of latents ----

LATENT_SETTINGS = {"in_channels": 20, "out_channels": 4, "hidden_channels": 64, "v_size": 256}


def save_latent(path, step: int, seed: int, name: str):
    torch.manual_seed(seed)
    info = {"name": name, "autoencoder": f"checkpoints/{name}/latest.pt", "spread": 3.3, "latent_shape": [4, 16, 16]}
    torch.save({"step": step, "unet": build_unet(LATENT_SETTINGS).state_dict(), "unet_settings": LATENT_SETTINGS, "latents": info}, path)
    return info


def test_an_average_of_latent_checkpoints_keeps_the_record_of_its_latents(tmp_path):
    info = save_latent(tmp_path / "a.pt", 10, seed=1, name="ae")
    save_latent(tmp_path / "b.pt", 20, seed=2, name="ae")
    result = average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"], tmp_path / "out" / "avg.pt")
    assert result["latents"] == info
    assert torch.load(tmp_path / "out" / "avg.pt", weights_only=True)["latents"] == info


def test_checkpoints_trained_on_different_latents_are_refused(tmp_path):
    save_latent(tmp_path / "a.pt", 10, seed=1, name="ae_one")
    save_latent(tmp_path / "b.pt", 20, seed=2, name="ae_two")
    with pytest.raises(SystemExit, match="same latents"):
        average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"], tmp_path / "out" / "avg.pt")


def test_an_average_of_frame_checkpoints_records_no_latents(tmp_path):
    save(tmp_path / "a.pt", 10, seed=1)
    save(tmp_path / "b.pt", 20, seed=2)
    assert average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"], tmp_path / "out" / "avg.pt")["latents"] is None
