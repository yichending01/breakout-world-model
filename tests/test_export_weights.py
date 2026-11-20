"""An exported file must hold one set of weights, load in safe mode, and work wherever a checkpoint does."""

import torch

from wm.export_weights import export_weights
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
