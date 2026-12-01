"""The training loop must keep a running average of the weights, save both sets, and resume both."""

import argparse
import sys
import types

import cv2
import pytest
import torch

import wm

from wm import train
from wm.train import average_decay, build_unet, load_checkpoint, update_average

SETTINGS = {"in_channels": 15, "out_channels": 3, "hidden_channels": 64, "v_size": 256}


def tiny_args(tmp_path, data, **changes) -> argparse.Namespace:
    args = dict(
        run="tiny", updates=6, resume=False, data=str(data), checkpoints=str(tmp_path), batch_size=2, lr=1e-4,
        weight_decay=1e-2, grad_clip=1.0, warmup=100, average_decay=0.9999, amp=False, workers=0, in_memory=False,
        log_every=2, preview_every=1000, rollout_every=1000, checkpoint_every=3, keep_every=3, seed=0,
    )
    args.update(changes)
    return argparse.Namespace(**args)


@pytest.fixture
def small_previews(monkeypatch):
    """Shrink the preview and rollout images so a training run of a few updates takes seconds."""
    monkeypatch.setattr(train, "PREVIEW_FRAMES", 2)
    monkeypatch.setattr(train, "ROLLOUT_CLIPS", 2)
    monkeypatch.setattr(train, "ROLLOUT_STEPS", 4)
    monkeypatch.setattr(train, "ROLLOUT_SHOW_EVERY", 2)


# ---- the running average ----


def test_average_moves_a_fraction_of_the_way_towards_the_raw_weights():
    torch.manual_seed(0)
    raw, average = build_unet(SETTINGS), build_unet(SETTINGS)
    before = average.first_conv.weight.clone()
    update_average(average, raw, decay=0.9)
    expected = 0.9 * before + 0.1 * raw.first_conv.weight
    assert torch.allclose(average.first_conv.weight, expected, atol=1e-6)


def test_average_leaves_the_raw_weights_and_the_fixed_frequencies_alone():
    torch.manual_seed(0)
    raw, average = build_unet(SETTINGS), build_unet(SETTINGS)
    raw_before = raw.first_conv.weight.clone()
    freqs_before = average.noise_embedding.freqs.clone()
    update_average(average, raw, decay=0.5)
    assert torch.equal(raw.first_conv.weight, raw_before)
    assert torch.equal(average.noise_embedding.freqs, freqs_before)


def test_old_weights_fade_out_of_the_average():
    # Start the average far away, then feed it the same raw weights many times: it must end up on them.
    torch.manual_seed(0)
    raw, average = build_unet(SETTINGS), build_unet(SETTINGS)
    with torch.no_grad():
        average.first_conv.weight.add_(100.0)
    for _ in range(200):
        update_average(average, raw, decay=0.9)
    assert torch.allclose(average.first_conv.weight, raw.first_conv.weight, atol=1e-4)


def test_decay_ramps_up_and_stops_at_the_setting():
    assert average_decay(0.9999, 0) == pytest.approx(0.1)
    assert average_decay(0.9999, 90) == pytest.approx(0.91)
    assert average_decay(0.9999, 10_000) == pytest.approx(1 - 9 / 10_010)
    assert average_decay(0.9999, 1_000_000) == 0.9999
    assert all(average_decay(0.9999, n) <= average_decay(0.9999, n + 1) for n in range(0, 200_000, 997))


# ---- checkpoints ----


def test_training_saves_both_sets_of_weights_and_they_differ(tmp_path, short_dataset, small_previews):
    train.train(tiny_args(tmp_path, short_dataset))
    checkpoint = torch.load(tmp_path / "tiny" / "latest.pt", weights_only=False, map_location="cpu")
    assert checkpoint["step"] == 6 and checkpoint["updates_averaged"] == 6
    assert set(checkpoint["unet"]) == set(checkpoint["unet_average"])
    assert not torch.equal(checkpoint["unet"]["last_conv.weight"], checkpoint["unet_average"]["last_conv.weight"])
    assert (tmp_path / "tiny" / "step_0000003.pt").exists() and (tmp_path / "tiny" / "rollout_0000006.png").exists()


def test_load_checkpoint_gives_the_average_by_default_and_the_raw_weights_on_request(tmp_path, short_dataset, small_previews):
    train.train(tiny_args(tmp_path, short_dataset))
    path = tmp_path / "tiny" / "latest.pt"
    saved = torch.load(path, weights_only=False, map_location="cpu")
    averaged, info = load_checkpoint(path)
    raw, raw_info = load_checkpoint(path, weights="raw")
    assert info["weights_loaded"] == "average" and raw_info["weights_loaded"] == "raw"
    assert torch.equal(averaged.state_dict()["last_conv.weight"], saved["unet_average"]["last_conv.weight"])
    assert torch.equal(raw.state_dict()["last_conv.weight"], saved["unet"]["last_conv.weight"])
    with pytest.raises(ValueError):
        load_checkpoint(path, weights="best")


def test_a_checkpoint_without_an_average_loads_its_raw_weights(tmp_path):
    torch.manual_seed(0)
    unet = build_unet(SETTINGS)
    torch.save({"step": 5, "unet": unet.state_dict(), "unet_settings": SETTINGS}, tmp_path / "old.pt")
    loaded, info = load_checkpoint(tmp_path / "old.pt")
    assert info["weights_loaded"] == "raw"
    assert torch.equal(loaded.state_dict()["last_conv.weight"], unet.state_dict()["last_conv.weight"])


# ---- resuming ----


def test_resume_carries_on_both_sets_of_weights(tmp_path, short_dataset, small_previews):
    train.train(tiny_args(tmp_path, short_dataset))
    before = torch.load(tmp_path / "tiny" / "latest.pt", weights_only=False, map_location="cpu")
    train.train(tiny_args(tmp_path, short_dataset, updates=9, resume=True))
    after = torch.load(tmp_path / "tiny" / "latest.pt", weights_only=False, map_location="cpu")
    assert after["step"] == 9 and after["updates_averaged"] == 9
    # Three more updates at a decay near 0.5 to 0.6: the average has moved, but not jumped to the raw weights.
    moved = (after["unet_average"]["last_conv.weight"] - before["unet_average"]["last_conv.weight"]).abs().max()
    assert moved > 0
    assert not torch.equal(after["unet_average"]["last_conv.weight"], after["unet"]["last_conv.weight"])


def test_resuming_a_checkpoint_from_before_the_average_starts_one_from_the_raw_weights(tmp_path, short_dataset, small_previews, capsys):
    train.train(tiny_args(tmp_path, short_dataset))
    path = tmp_path / "tiny" / "latest.pt"
    old = torch.load(path, weights_only=False, map_location="cpu")
    raw_at_6 = old["unet"]["last_conv.weight"].clone()
    del old["unet_average"], old["updates_averaged"]
    torch.save(old, path)

    train.train(tiny_args(tmp_path, short_dataset, updates=7, resume=True))
    assert "no running average" in capsys.readouterr().out
    after = torch.load(path, weights_only=False, map_location="cpu")
    assert after["updates_averaged"] == 1
    # One update at decay 0.1: the average is 10% the old raw weights and 90% the new ones.
    expected = 0.1 * raw_at_6 + 0.9 * after["unet"]["last_conv.weight"]
    assert torch.allclose(after["unet_average"]["last_conv.weight"], expected, atol=1e-6)


# ---- training on latents ----


@pytest.fixture
def stand_in_scale(monkeypatch):
    """A stand-in for wm/latent.py, the latent scale, so these tests do not depend on it. Records the spread it is given."""
    seen = []

    def scale(latents, spread):
        seen.append(spread)
        return latents / 4

    def unscale(latents, spread):
        seen.append(spread)
        return latents * 4

    module = types.ModuleType("wm.latent")
    module.scale, module.unscale = scale, unscale
    monkeypatch.setitem(sys.modules, "wm.latent", module)
    monkeypatch.setattr(wm, "latent", module, raising=False)
    return seen


def latent_args(tmp_path, encoded_dataset, **changes) -> argparse.Namespace:
    data, _, _ = encoded_dataset
    return tiny_args(tmp_path, data, **{"latents": "tiny_ae", "rollout_every": 0, **changes})


def test_a_latent_run_builds_a_20_in_4_out_unet_and_records_its_latents(tmp_path, encoded_dataset, small_previews, stand_in_scale):
    _, autoencoder_path, info = encoded_dataset
    train.train(latent_args(tmp_path, encoded_dataset))
    unet, checkpoint = load_checkpoint(tmp_path / "tiny" / "latest.pt")
    assert checkpoint["step"] == 6
    assert checkpoint["unet_settings"] == {"in_channels": 20, "out_channels": 4, "hidden_channels": 64, "v_size": 256}
    assert checkpoint["latents"] == info and checkpoint["latents"]["autoencoder"] == str(autoencoder_path)
    assert unet.first_conv.in_channels == 20 and unet.last_conv.out_channels == 4
    # The scale and unscale were given the spread measured when the dataset was encoded.
    assert stand_in_scale and all(spread == info["spread"] for spread in stand_in_scale)


def test_a_latent_run_saves_previews_as_pictures_and_no_rollout_images(tmp_path, encoded_dataset, small_previews, stand_in_scale):
    train.train(latent_args(tmp_path, encoded_dataset, preview_every=3))
    run_dir = tmp_path / "tiny"
    image = cv2.imread(str(run_dir / "preview_0000006.png"))
    # 9 rows of 2 decoded 64x64 frames at 3x, with 2-pixel gaps: the same layout as a preview of frames.
    assert image.shape == (9 * (64 * 3 + 2) + 2, 2 * (64 * 3 + 2) + 2, 3)
    assert (run_dir / "preview_0000000.png").exists() and (run_dir / "preview_0000003.png").exists()
    assert not list(run_dir.glob("rollout_*.png"))


def test_a_latent_run_resumes_and_will_not_resume_as_a_run_on_frames(tmp_path, encoded_dataset, small_previews, stand_in_scale):
    train.train(latent_args(tmp_path, encoded_dataset))
    train.train(latent_args(tmp_path, encoded_dataset, updates=9, resume=True))
    assert torch.load(tmp_path / "tiny" / "latest.pt", weights_only=True, map_location="cpu")["step"] == 9
    with pytest.raises(SystemExit, match="was trained on tiny_ae"):
        train.train(latent_args(tmp_path, encoded_dataset, updates=12, resume=True, latents=None))


def test_a_latent_run_refuses_rollout_images(tmp_path, encoded_dataset, small_previews, stand_in_scale):
    with pytest.raises(SystemExit, match="--rollout-every 0"):
        train.train(latent_args(tmp_path, encoded_dataset, rollout_every=1000))


def test_a_latent_run_without_the_latent_scale_says_what_is_missing(tmp_path, encoded_dataset, small_previews, monkeypatch):
    monkeypatch.setitem(sys.modules, "wm.latent", None)  # makes the import fail, as if the file were not there
    monkeypatch.delattr(wm, "latent", raising=False)
    with pytest.raises(SystemExit, match="wm/latent.py"):
        train.train(latent_args(tmp_path, encoded_dataset))


def test_a_run_on_frames_records_that_it_has_no_latents(tmp_path, short_dataset, small_previews):
    train.train(tiny_args(tmp_path, short_dataset))
    checkpoint = torch.load(tmp_path / "tiny" / "latest.pt", weights_only=True, map_location="cpu")
    assert checkpoint["latents"] is None
    assert checkpoint["unet_settings"]["in_channels"] == 15 and checkpoint["unet_settings"]["out_channels"] == 3
