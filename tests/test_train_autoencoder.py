"""The autoencoder's training loop must save a run that can be reloaded and resumed, and its ball check must count correctly."""

import argparse
import csv

import numpy as np
import pytest
import torch

from wm import train_autoencoder
from wm.checks.ball import detect_ball
from wm.dataset import WindowDataset
from wm.train_autoencoder import FramesWithBall, ball_check, ball_mask, build_autoencoder, load_autoencoder, pick_check_frames, rebuild

SETTINGS = {"in_channels": 3, "out_channels": 4, "hidden_channels": 16}


def tiny_args(tmp_path, data, **changes) -> argparse.Namespace:
    args = dict(
        run="tiny", updates=6, resume=False, data=str(data), check_data=None, checkpoints=str(tmp_path),
        latent_channels=4, hidden_channels=16, batch_size=2, lr=3e-4, weight_decay=0.0, grad_clip=1.0, warmup=100, workers=0,
        in_memory=False, log_every=2, preview_every=3, check_every=6, checkpoint_every=3, keep_every=3, seed=0,
    )
    args.update(changes)
    return argparse.Namespace(**args)


@pytest.fixture
def small_check(monkeypatch):
    """Shrink the ball check so a training run of a few updates takes seconds."""
    monkeypatch.setattr(train_autoencoder, "CHECK_FRAMES", 40)
    monkeypatch.setattr(train_autoencoder, "PREVIEW_FRAMES", 4)


def rows_of(path) -> list[dict]:
    with path.open() as file:
        return list(csv.DictReader(file))


# ---- a run ----


def test_a_run_writes_checkpoints_log_previews_and_the_ball_check(tmp_path, short_dataset, small_check):
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    run_dir = tmp_path / "tiny"
    for name in ("latest.pt", "step_0000003.pt", "step_0000006.pt", "preview_0000000.png", "preview_0000003.png", "preview_0000006.png"):
        assert (run_dir / name).exists(), name
    assert [row["step"] for row in rows_of(run_dir / "log.csv")] == ["2", "4", "6"]
    checks = rows_of(run_dir / "ball_check.csv")
    assert [row["step"] for row in checks] == ["6"]
    assert set(checks[0]) == {"step", *train_autoencoder.CHECK_COLUMNS}


def test_a_saved_run_loads_in_safe_mode_and_encodes_the_same(tmp_path, short_dataset, small_check):
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    first, checkpoint = load_autoencoder(tmp_path / "tiny" / "latest.pt")
    second, _ = load_autoencoder(tmp_path / "tiny" / "step_0000006.pt")
    assert checkpoint["step"] == 6
    assert checkpoint["autoencoder_settings"] == SETTINGS
    assert not first.training
    frames = torch.rand(2, 3, 64, 64) * 2 - 1
    latents = first.encode(frames)
    assert latents.shape == (2, 4, 16, 16)
    assert torch.equal(latents, second.encode(frames))


def test_training_changes_the_weights(tmp_path, short_dataset, small_check):
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    early = torch.load(tmp_path / "tiny" / "step_0000003.pt", weights_only=True)["autoencoder"]
    late = torch.load(tmp_path / "tiny" / "step_0000006.pt", weights_only=True)["autoencoder"]
    assert all(not torch.equal(early[name], late[name]) for name in early)


def test_resume_carries_on_from_the_saved_update(tmp_path, short_dataset, small_check):
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    train_autoencoder.train(tiny_args(tmp_path, short_dataset, updates=9, resume=True))
    _, checkpoint = load_autoencoder(tmp_path / "tiny" / "latest.pt")
    assert checkpoint["step"] == 9
    assert [row["step"] for row in rows_of(tmp_path / "tiny" / "log.csv")] == ["2", "4", "6", "8", "9"]


def test_an_existing_run_is_not_overwritten_without_resume(tmp_path, short_dataset, small_check):
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    with pytest.raises(SystemExit, match="already exists"):
        train_autoencoder.train(tiny_args(tmp_path, short_dataset))


def test_resume_refuses_a_different_size(tmp_path, short_dataset, small_check):
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    with pytest.raises(SystemExit, match="was trained with"):
        train_autoencoder.train(tiny_args(tmp_path, short_dataset, updates=9, resume=True, hidden_channels=32))


def test_every_update_clips_the_gradient_to_the_cap(tmp_path, short_dataset, small_check, monkeypatch):
    # An untrained model's gradient is about 1 long, so a cap of 0.001 must shorten every one of them.
    real_clip = torch.nn.utils.clip_grad_norm_
    seen = []

    def recording_clip(parameters, max_norm):
        parameters = list(parameters)
        before = real_clip(parameters, max_norm)
        after = torch.sqrt(sum((p.grad**2).sum() for p in parameters))
        seen.append((max_norm, before.item(), after.item()))
        return before

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)
    train_autoencoder.train(tiny_args(tmp_path, short_dataset, grad_clip=0.001))
    assert len(seen) == 6  # one per update
    for cap, before, after in seen:
        assert cap == 0.001
        assert before > 0.001
        assert after == pytest.approx(0.001, rel=1e-3)


# ---- the pieces of the ball check ----


def test_check_frames_are_the_same_every_time_and_match_their_ball_positions(natural_dataset):
    frames, ball_xy = pick_check_frames(natural_dataset, count=50)
    again, ball_xy_again = pick_check_frames(natural_dataset, count=50)
    assert frames.shape == (50, 64, 64, 3) and frames.dtype == np.uint8
    assert ball_xy.shape == (50, 2)
    assert np.array_equal(frames, again) and np.array_equal(ball_xy, ball_xy_again)


def test_rebuild_returns_frames_like_its_input_and_one_latent_each():
    torch.manual_seed(0)
    autoencoder = build_autoencoder(SETTINGS)
    frames = np.random.default_rng(0).integers(0, 256, size=(5, 64, 64, 3), dtype=np.uint8)
    rebuilt, latents = rebuild(autoencoder, frames, "cpu", batch_size=2)
    assert rebuilt.shape == frames.shape and rebuilt.dtype == np.uint8
    assert latents.shape == (5, 4, 16, 16)
    assert autoencoder.training  # left in the mode it was found in


def test_a_perfect_rebuild_scores_exactly_what_the_real_frames_score(natural_dataset):
    frames, ball_xy = pick_check_frames(natural_dataset, count=300)
    result = ball_check(frames, frames.copy(), ball_xy)
    assert result["frames_with_ball"] + result["frames_without_ball"] == 300
    assert result["frames_with_ball"] > 50 and result["frames_without_ball"] > 5
    assert result["rmse"] == 0
    assert result["rebuilt_found"] == result["real_found"] > 0.8
    assert result["rebuilt_invented"] == result["real_invented"] < 0.1


def test_a_black_rebuild_keeps_no_ball_and_invents_none(natural_dataset):
    frames, ball_xy = pick_check_frames(natural_dataset, count=300)
    result = ball_check(frames, np.zeros_like(frames), ball_xy)
    assert result["rebuilt_found"] == 0
    assert result["rebuilt_invented"] == 0
    assert result["real_found"] > 0.8  # the reference does not depend on the rebuilt frames
    assert result["rmse"] > 0


def test_a_rebuild_with_the_ball_moved_far_away_does_not_count_as_found(natural_dataset):
    # Flip every frame left to right: a ball is still there, but not where the emulator says it is.
    frames, ball_xy = pick_check_frames(natural_dataset, count=300)
    centred = np.abs(ball_xy[:, 0] + 1 - 80) < 20  # balls near the middle column stay near themselves when flipped
    keep = ~centred
    result = ball_check(frames[keep], frames[keep, :, ::-1], ball_xy[keep])
    assert result["rebuilt_found"] < 0.1 < result["real_found"]


# ---- the ball mask handed to the loss ----


def test_ball_mask_marks_the_pixels_the_ball_covers():
    # A ball with its corner at raw (80, 105) spans raw columns 80-81 and rows 105-108:
    # small column 32 (80 / 2.5 = 32.0 to 32.8) and small rows 32 and 33 (105 / 3.28 = 32.0 to 33.2).
    mask = ball_mask(np.array([[80, 105], [-1, -1]], dtype=np.int16))
    assert mask.shape == (2, 64, 64) and mask.dtype == np.float32
    assert set(np.unique(mask)) == {0.0, 1.0}
    assert [tuple(rc) for rc in np.argwhere(mask[0])] == [(32, 32), (33, 32)]
    assert mask[1].sum() == 0  # no ball in play


def test_ball_mask_is_small_and_empty_off_the_screen():
    positions = np.array([[x, y] for x in range(8, 150, 7) for y in range(40, 200, 9)], dtype=np.int16)
    sizes = ball_mask(positions).sum(axis=(1, 2))
    assert sizes.min() >= 2 and sizes.max() <= 6
    assert ball_mask(np.array([[80, 230]], dtype=np.int16)).sum() == 0  # below the bottom edge


def test_ball_mask_lands_on_the_ball_in_real_frames(natural_dataset):
    frames, ball_xy = pick_check_frames(natural_dataset, count=400)
    masks = ball_mask(ball_xy)
    checked = 0
    for frame, mask in zip(frames, masks):
        found = detect_ball(frame)
        if found is None or mask.sum() == 0:
            continue
        row, col = int(round(found[0])), int(round(found[1]))
        assert mask[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2].any(), "the detector's ball is not next to the mask"
        checked += 1
    assert checked > 100


def test_dataset_items_carry_the_frame_and_its_own_mask(natural_dataset):
    with_ball = FramesWithBall(natural_dataset, in_memory=False)
    plain = WindowDataset(natural_dataset, context=0, in_memory=False)
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    assert len(with_ball) == len(plain)
    in_play = np.nonzero(ball_xy[:, 1] >= 0)[0]
    for index in (0, int(in_play[0]), int(in_play[len(in_play) // 2]), len(plain) - 1):
        item = with_ball[index]
        assert torch.equal(item["frames"], plain[index]["frames"])
        assert item["ball"].shape == (1, 64, 64)
        assert np.array_equal(item["ball"].numpy(), ball_mask(ball_xy[index : index + 1]))


def test_a_loss_with_a_third_argument_is_given_the_mask(tmp_path, short_dataset, small_check, monkeypatch):
    seen = []

    def loss_with_ball(autoencoder, frames, ball):
        seen.append((tuple(frames.shape), tuple(ball.shape), set(ball.unique().tolist())))
        return ((frames - autoencoder.decode(autoencoder.encode(frames))) ** 2).mean()

    monkeypatch.setattr(train_autoencoder, "autoencoder_loss", loss_with_ball)
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    assert len(seen) == 6
    for frames_shape, ball_shape, values in seen:
        assert frames_shape == (2, 3, 64, 64)
        assert ball_shape == (2, 1, 64, 64)
        assert values <= {0.0, 1.0}


def test_a_loss_with_two_arguments_is_called_as_before(tmp_path, short_dataset, small_check, monkeypatch):
    calls = []

    def plain_loss(autoencoder, frames):
        calls.append(tuple(frames.shape))
        return ((frames - autoencoder.decode(autoencoder.encode(frames))) ** 2).mean()

    monkeypatch.setattr(train_autoencoder, "autoencoder_loss", plain_loss)
    train_autoencoder.train(tiny_args(tmp_path, short_dataset))
    assert calls == [(2, 3, 64, 64)] * 6
