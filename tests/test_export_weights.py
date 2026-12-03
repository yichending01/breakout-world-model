"""An exported file must hold one set of weights, load in safe mode, and work wherever a checkpoint does."""

import torch

from wm.tools.export_weights import export_weights
from wm.train import build_unet, load_checkpoint

SETTINGS = {"in_channels": 15, "out_channels": 3, "hidden_channels": 64, "v_size": 256}


def training_checkpoint(path):
    """A checkpoint shaped like the ones training writes, with different raw and averaged weights."""
    torch.manual_seed(1)
    raw = build_unet(SETTINGS)
    torch.manual_seed(2)
    average = build_unet(SETTINGS)
    optimizer = torch.optim.AdamW(raw.parameters())
    torch.save(
        {"step": 123, "unet": raw.state_dict(), "unet_average": average.state_dict(), "updates_averaged": 123,
         "optimizer": optimizer.state_dict(), "unet_settings": SETTINGS, "args": {"lr": 1e-4}},
        path,
    )
    return raw.state_dict(), average.state_dict()


def test_export_holds_the_averaged_weights_by_default(tmp_path):
    _, average = training_checkpoint(tmp_path / "latest.pt")
    exported = export_weights(tmp_path / "latest.pt", tmp_path / "model.pt")
    assert exported["weights"] == "average" and exported["step"] == 123
    assert torch.equal(exported["unet"]["last_conv.weight"], average["last_conv.weight"])


def test_export_can_take_the_raw_weights(tmp_path):
    raw, _ = training_checkpoint(tmp_path / "latest.pt")
    exported = export_weights(tmp_path / "latest.pt", tmp_path / "model.pt", weights="raw")
    assert exported["weights"] == "raw"
    assert torch.equal(exported["unet"]["last_conv.weight"], raw["last_conv.weight"])


def test_exported_file_has_no_optimizer_and_is_smaller(tmp_path):
    training_checkpoint(tmp_path / "latest.pt")
    export_weights(tmp_path / "latest.pt", tmp_path / "model.pt")
    saved = torch.load(tmp_path / "model.pt", weights_only=True)  # safe mode: tensors and plain values only
    assert sorted(saved) == ["step", "unet", "unet_settings", "weights"]
    assert (tmp_path / "model.pt").stat().st_size < 0.6 * (tmp_path / "latest.pt").stat().st_size


def test_exported_file_loads_like_a_checkpoint(tmp_path):
    _, average = training_checkpoint(tmp_path / "latest.pt")
    export_weights(tmp_path / "latest.pt", tmp_path / "model.pt")
    unet, info = load_checkpoint(tmp_path / "model.pt")
    assert info["step"] == 123
    assert info["weights_loaded"] == "average"  # the file says what it holds, even though it has one set
    assert torch.equal(unet.state_dict()["last_conv.weight"], average["last_conv.weight"])
    assert not unet.training


# ---- a model of latents: the exported file must work on its own ----

LATENT_SETTINGS = {"in_channels": 20, "out_channels": 4, "hidden_channels": 64, "v_size": 256}


def latent_training_checkpoint(path, info: dict) -> None:
    """A checkpoint shaped like the ones `wm.train --latents` writes: it names its autoencoder by path."""
    torch.manual_seed(3)
    unet = build_unet(LATENT_SETTINGS)
    torch.save({"step": 77, "unet": unet.state_dict(), "unet_average": unet.state_dict(), "updates_averaged": 77,
                "unet_settings": LATENT_SETTINGS, "latents": info, "args": {}}, path)


def frames_and_actions():
    g = torch.Generator().manual_seed(1)
    return torch.rand(2, 4, 3, 64, 64, generator=g) * 2 - 1, torch.randint(0, 4, (2, 6), generator=g)


def test_a_latent_export_carries_its_autoencoder_and_the_spread(tmp_path, encoded_dataset):
    _, autoencoder_path, info = encoded_dataset
    latent_training_checkpoint(tmp_path / "latest.pt", info)
    export_weights(tmp_path / "latest.pt", tmp_path / "model.pt")
    saved = torch.load(tmp_path / "model.pt", weights_only=True)  # still safe mode
    assert sorted(saved) == ["autoencoder", "autoencoder_settings", "latents", "step", "unet", "unet_settings", "weights"]
    assert saved["latents"] == info and saved["latents"]["spread"] == info["spread"]
    original = torch.load(autoencoder_path, weights_only=True)
    assert saved["autoencoder_settings"] == original["autoencoder_settings"]
    assert all(torch.equal(saved["autoencoder"][name], weights) for name, weights in original["autoencoder"].items())


def test_a_latent_export_runs_without_the_autoencoders_own_file(tmp_path, encoded_dataset, monkeypatch):
    from wm import train_autoencoder, world

    _, _, info = encoded_dataset
    latent_training_checkpoint(tmp_path / "latest.pt", info)
    export_weights(tmp_path / "latest.pt", tmp_path / "model.pt")
    frames, actions = frames_and_actions()
    from_training, _ = world.load_world_model(tmp_path / "latest.pt")
    torch.manual_seed(9)
    expected = from_training.rollout(frames, actions)

    def not_available(*args, **kwargs):
        raise AssertionError("the exported file should not need the autoencoder's own checkpoint")

    monkeypatch.setattr(train_autoencoder, "load_autoencoder", not_available)
    exported, checkpoint = world.load_world_model(tmp_path / "model.pt", feedback="tidied")
    assert exported.latent and exported.spread == info["spread"] and checkpoint["step"] == 77
    assert not exported.autoencoder.training
    exported.feedback = "straight"
    torch.manual_seed(9)
    assert torch.equal(exported.rollout(frames, actions), expected)


def test_exporting_an_exported_latent_file_keeps_everything(tmp_path, encoded_dataset, monkeypatch):
    from wm import train_autoencoder

    _, _, info = encoded_dataset
    latent_training_checkpoint(tmp_path / "latest.pt", info)
    first = export_weights(tmp_path / "latest.pt", tmp_path / "model.pt")
    monkeypatch.setattr(train_autoencoder, "load_autoencoder", lambda *a, **k: (_ for _ in ()).throw(AssertionError("not needed")))
    second = export_weights(tmp_path / "model.pt", tmp_path / "again.pt")
    assert sorted(second) == sorted(first)
    assert all(torch.equal(second["autoencoder"][name], weights) for name, weights in first["autoencoder"].items())
