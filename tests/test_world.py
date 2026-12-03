"""One loader must run both kinds of world model, frames in and frames out, with either kind of feedback."""

import argparse
import sys

import pytest
import torch

from wm import latent, rollout, sampler, train, world
from wm.dataset import WindowDataset, to_model_range, to_uint8
from wm.train_autoencoder import load_autoencoder
from wm.unet import UNet

BATCH, STEPS = 2, 3


def frames_and_actions(seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    frames = to_model_range(torch.randint(0, 256, (BATCH, 4, 3, 64, 64), generator=g, dtype=torch.uint8))
    return frames, torch.randint(0, 4, (BATCH, STEPS + 3), generator=g)


def frame_unet() -> UNet:
    torch.manual_seed(0)
    return UNet(15, 3, 64, 256).eval()


@pytest.fixture
def latent_model(encoded_dataset):
    """A model of latents built from the small test autoencoder and an untrained 20-in, 4-out U-Net."""
    _, autoencoder_path, info = encoded_dataset
    autoencoder, _ = load_autoencoder(autoencoder_path)
    torch.manual_seed(0)
    unet = UNet(20, 4, 64, 256).eval()
    return lambda feedback=None: world.WorldModel(unet, autoencoder, info["spread"], feedback)


# ---- a model of frames behaves exactly as before ----


def test_a_frame_model_rolls_out_exactly_as_the_rollout_loop_does():
    unet = frame_unet()
    frames, actions = frames_and_actions()
    torch.manual_seed(3)
    direct = rollout.rollout(unet, frames, actions)
    torch.manual_seed(3)
    through = world.WorldModel(unet).rollout(frames, actions)
    assert torch.equal(direct, through)
    assert world.WorldModel(unet).feedback == "tidied" and world.WorldModel(unet).suffix == ""


def test_a_frame_model_with_straight_feedback_skips_the_8_bit_step():
    unet = frame_unet()
    frames, actions = frames_and_actions()
    model = world.WorldModel(unet, feedback="straight")
    torch.manual_seed(3)
    direct = rollout.rollout(unet, frames, actions, tidy=rollout.nothing)
    torch.manual_seed(3)
    assert torch.equal(direct, model.rollout(frames, actions))
    assert model.suffix == "_straight"


def test_the_plain_functions_accept_a_bare_unet_or_a_world_model():
    unet = frame_unet()
    frames, actions = frames_and_actions()
    torch.manual_seed(4)
    bare = world.sample(unet, frames, actions[:, :4])
    torch.manual_seed(4)
    wrapped = world.sample(world.WorldModel(unet), frames, actions[:, :4])
    torch.manual_seed(4)
    assert torch.equal(bare, wrapped) and torch.equal(bare, sampler.sample(unet, frames, actions[:, :4]))
    torch.manual_seed(5)
    bare = world.rollout(unet, frames, actions)
    torch.manual_seed(5)
    assert torch.equal(bare, world.rollout(world.WorldModel(unet), frames, actions))


def test_an_unknown_feedback_is_refused():
    with pytest.raises(ValueError, match="feedback"):
        world.WorldModel(frame_unet(), feedback="sideways")


# ---- a model of latents ----


def test_a_latent_model_takes_frames_and_returns_frames(latent_model):
    model = latent_model()
    frames, actions = frames_and_actions()
    assert model.latent and model.feedback == "straight" and model.suffix == ""
    assert model.sample(frames, actions[:, :4]).shape == (BATCH, 3, 64, 64)
    assert model.rollout(frames, actions).shape == (BATCH, STEPS, 3, 64, 64)


def test_frames_become_scaled_latents_and_come_back_through_the_decoder(latent_model):
    model = latent_model()
    frames, _ = frames_and_actions()
    values = model.to_model(frames)
    assert values.shape == (BATCH, 4, 4, 16, 16)
    with torch.no_grad():
        expected = latent.scale(model.autoencoder.encode(frames[:, 0]), model.spread)
        assert torch.allclose(values[:, 0], expected, atol=1e-6)
        back = model.to_frames(values)
        assert back.shape == frames.shape
        assert torch.allclose(back[:, 0], model.autoencoder.decode(latent.unscale(values[:, 0], model.spread)), atol=1e-5)


def test_tidied_feedback_for_latents_is_decode_round_encode(latent_model):
    model = latent_model("tidied")
    assert model.suffix == "_tidied"
    g = torch.Generator().manual_seed(6)
    latents = torch.randn(BATCH, 4, 16, 16, generator=g) * 0.5
    with torch.no_grad():
        frame = model.autoencoder.decode(latent.unscale(latents, model.spread))
        rounded = to_model_range(to_uint8(frame))
        expected = latent.scale(model.autoencoder.encode(rounded), model.spread)
    assert torch.allclose(model.tidy(latents), expected, atol=1e-6)
    assert not torch.allclose(model.tidy(latents), latents, atol=1e-3)  # it really changes the latent
    assert latent_model("straight").tidy is rollout.nothing


def test_the_two_feedbacks_give_different_latent_rollouts(latent_model):
    frames, actions = frames_and_actions()
    torch.manual_seed(7)
    straight = latent_model("straight").rollout(frames, actions)
    torch.manual_seed(7)
    tidied = latent_model("tidied").rollout(frames, actions)
    assert straight.shape == tidied.shape
    assert not torch.allclose(straight[:, -1], tidied[:, -1], atol=1e-4)


@pytest.mark.parametrize("feedback", ["straight", "tidied"])
def test_stepping_one_frame_at_a_time_matches_a_rollout(latent_model, feedback):
    model = latent_model(feedback)
    frames, actions = frames_and_actions()
    torch.manual_seed(8)
    whole = model.rollout(frames, actions)
    torch.manual_seed(8)
    window = model.start(frames)
    for i in range(STEPS):
        frame, window = model.step(window, actions[:, i : i + 4])
        assert torch.allclose(frame, whole[:, i], atol=1e-5)


# ---- loading checkpoints ----


def tiny_args(tmp_path, data, **changes) -> argparse.Namespace:
    args = dict(
        run="tiny", updates=2, resume=False, data=str(data), checkpoints=str(tmp_path), batch_size=2, lr=1e-4,
        weight_decay=1e-2, grad_clip=1.0, warmup=100, average_decay=0.9999, amp=False, workers=0, in_memory=False,
        log_every=2, preview_every=1000, rollout_every=0, checkpoint_every=2, keep_every=2, seed=0, latents=None,
    )
    args.update(changes)
    return argparse.Namespace(**args)


@pytest.fixture
def small_previews(monkeypatch):
    monkeypatch.setattr(train, "PREVIEW_FRAMES", 2)


def test_loading_a_checkpoint_of_frames_gives_a_frame_model(tmp_path, short_dataset, small_previews):
    train.train(tiny_args(tmp_path, short_dataset))
    model, checkpoint = world.load_world_model(tmp_path / "tiny" / "latest.pt")
    assert not model.latent and model.autoencoder is None and checkpoint["step"] == 2
    frames, actions = frames_and_actions()
    assert model.rollout(frames, actions).shape == (BATCH, STEPS, 3, 64, 64)


def test_loading_a_checkpoint_of_latents_brings_its_autoencoder_and_spread(tmp_path, encoded_dataset, small_previews):
    data, _, info = encoded_dataset
    train.train(tiny_args(tmp_path, data, latents="tiny_ae"))
    model, checkpoint = world.load_world_model(tmp_path / "tiny" / "latest.pt", feedback="tidied")
    assert model.latent and model.spread == info["spread"] and model.feedback == "tidied"
    assert not any(p.requires_grad for p in model.autoencoder.parameters()) and not model.autoencoder.training
    assert checkpoint["latents"]["name"] == "tiny_ae"
    frames, actions = frames_and_actions()
    assert model.rollout(frames, actions).shape == (BATCH, STEPS, 3, 64, 64)
    # Real frames from the dataset go in as they are stored: nothing in the caller knows about latents.
    item = WindowDataset(data, context=4, in_memory=False)[0]
    assert model.sample(item["frames"][None, :4], item["actions"][None]).shape == (1, 3, 64, 64)


# ---- timing one frame ----


def test_timing_returns_one_positive_time_per_frame(latent_model):
    from wm.checks.time_frames import time_frames

    frames, actions = frames_and_actions()
    times = time_frames(latent_model("tidied"), frames[:1], actions[:1, :4], steps=3, warmup=1)
    assert times.shape == (3,) and (times > 0).all()
    assert time_frames(world.WorldModel(frame_unet()), frames[:1], actions[:1, :4], steps=2, warmup=0).shape == (2,)


# ---- the playable demo on a model of latents ----


def test_a_game_inside_a_latent_model_keeps_latents_and_shows_frames(latent_model):
    import numpy as np

    from wm.play import AutoPlayer, Game, play_without_window

    start = np.random.default_rng(0).integers(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
    game = Game(latent_model(), start, "cpu")
    assert np.array_equal(game.reset(), start[-1])  # the opening screen is shown as it is, not decoded
    assert game.window.shape == (1, 4, 4, 16, 16)  # the history is latents
    frame = game.step(1)
    assert frame.shape == (64, 64, 3) and frame.dtype == np.uint8
    assert game.window.shape == (1, 4, 4, 16, 16) and game.steps == 1
    shown = play_without_window(Game(latent_model("tidied"), start, "cpu"), AutoPlayer(), steps=3)
    assert len(shown) == 4 and all(image.shape == (64, 64, 3) for image in shown)
