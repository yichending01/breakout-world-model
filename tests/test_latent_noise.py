"""The latent noise test must size its noise to the model's own error, know which cells are round the ball, and decode the right latents."""

import numpy as np
import pytest
import torch

from wm.checks import latent_noise
from wm.checks.ball_survival import recorded_centres
from wm.checks.latent_noise import ball_cells, noise_like, split_squares, version_name, window_rms
from wm.checks.one_step_ball import eligible_starts, summarize
from wm.dataset import CONTEXT, WindowDataset

NAN = np.nan


# ---- the size of the error and of the noise ----


def test_the_size_of_an_error_is_its_root_mean_square_window_by_window():
    error = torch.zeros(2, 4, 16, 16)
    error[0] = 0.5
    error[1, 0] = 2.0  # one channel of four at 2: mean square 1
    assert window_rms(error).tolist() == pytest.approx([0.5, 1.0])


def test_noise_is_as_large_as_each_windows_own_error():
    error = torch.zeros(3, 4, 16, 16)
    error[0], error[1] = 0.01, 0.2  # window 2 has no error at all
    noise = noise_like(error, 1.0, torch.Generator().manual_seed(0))
    assert noise.shape == error.shape
    assert window_rms(noise)[:2].tolist() == pytest.approx([0.01, 0.2], rel=0.1)  # 1,024 random numbers each
    assert (noise[2] == 0).all()
    assert abs(float(noise[1].mean())) < 0.03  # it has no direction, unlike the constant error it is sized to


def test_the_scale_multiplies_the_noise_and_the_seed_fixes_it():
    error = torch.full((2, 4, 16, 16), 0.1)
    once = noise_like(error, 1.0, torch.Generator().manual_seed(3))
    again = noise_like(error, 1.0, torch.Generator().manual_seed(3))
    double = noise_like(error, 2.0, torch.Generator().manual_seed(3))
    torch.testing.assert_close(once, again)
    torch.testing.assert_close(double, 2 * once)
    assert not torch.equal(once, noise_like(error, 1.0, torch.Generator().manual_seed(4)))


# ---- which cells are round the ball ----


def test_the_cells_round_the_ball_are_a_block_of_nine_on_a_16_grid():
    mask = ball_cells(np.array([[10.0, 30.0]]), grid=16)  # row 10, col 30 in pixels: cell (2, 7)
    assert mask.shape == (1, 16, 16) and mask.sum() == 9
    assert mask[0, 1:4, 6:9].all()


def test_a_ball_in_a_corner_has_fewer_cells_round_it_and_none_outside_the_grid():
    mask = ball_cells(np.array([[0.5, 63.5]]), grid=16)  # cell (0, 15)
    assert mask.sum() == 4 and mask[0, 0:2, 14:16].all()


def test_a_window_without_a_ball_has_no_cells_round_it():
    mask = ball_cells(np.array([[NAN, NAN], [32.0, 32.0]]), grid=16)
    assert mask[0].sum() == 0 and mask[1].sum() == 9


def test_error_is_split_into_round_the_ball_and_elsewhere():
    error = torch.zeros(1, 4, 16, 16)
    near = torch.from_numpy(ball_cells(np.array([[10.0, 30.0]]), grid=16))
    error[0, :, 2, 7] = 3.0  # the ball's own cell, in all 4 channels
    error[0, 0, 15, 0] = 2.0  # one number far away
    near_sum, near_count, far_sum, far_count = split_squares(error, near)
    assert (near_sum, near_count) == (4 * 9.0, 9 * 4)
    assert (far_sum, far_count) == (4.0, (256 - 9) * 4)


# ---- run ----


class Plain:
    """A stand-in model whose 'latent' is the frame itself, so decoding changes nothing."""

    unet = object()

    def to_model(self, frames):
        return frames

    def to_frames(self, values):
        return values


def test_each_version_is_decoded_from_the_right_latent(natural_dataset, monkeypatch):
    dataset = WindowDataset(natural_dataset, context=CONTEXT, in_memory=True)
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    starts = eligible_starts(dataset.episode_ids, ball_xy)[:120]
    centres, _ = recorded_centres(ball_xy[starts + CONTEXT])
    calls = []

    def newest_past_frame(unet, past, actions):  # in place of the sampler: "predicts" that nothing moves
        calls.append(past.shape)
        assert unet is Plain.unet and actions.shape[1:] == (CONTEXT,)
        return past[:, -1]

    monkeypatch.setattr(latent_noise.sampler, "sample", newest_past_frame)
    found, sizes = latent_noise.run(Plain(), dataset, starts, centres, (0.0, 1.0), seed=0, batch_size=50, device="cpu")

    assert list(found) == ["real", "rebuilt", "predicted", "noise x0", "noise x1"]
    assert all(positions.shape == (120, 2) for positions in found.values())
    assert len(calls) == 3 and calls[0] == (50, CONTEXT, 3, 64, 64)  # 120 windows in batches of 50

    # The true latent decoded is the real frame here, and noise of size 0 leaves it alone.
    np.testing.assert_array_equal(found["rebuilt"], found["real"])
    np.testing.assert_array_equal(found["noise x0"], found["real"])
    # "predicted" is the frame before, so its ball is where the emulator says the ball was one step earlier.
    previous, _ = recorded_centres(ball_xy[starts + CONTEXT - 1])
    assert summarize(found["predicted"], previous)["within_1px"] > 0.8
    assert summarize(found["predicted"], found["real"])["median_distance"] > 1.0  # the ball moves more than a pixel a step

    # The error is the difference between two frames: almost all of it is where the ball is.
    assert sizes["error_rms_per_window"].shape == (120,)
    assert sizes["error_rms_near_ball"] > 3 * sizes["error_rms_elsewhere"]
    assert sizes["error_rms"] == pytest.approx(np.sqrt(np.mean(sizes["error_rms_per_window"] ** 2)))
    assert 0 < sizes["latent_spread"] < 1


def test_the_same_seed_gives_the_same_noise_and_another_seed_does_not(natural_dataset, monkeypatch):
    dataset = WindowDataset(natural_dataset, context=CONTEXT, in_memory=True)
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    starts = eligible_starts(dataset.episode_ids, ball_xy)[:40]
    centres, _ = recorded_centres(ball_xy[starts + CONTEXT])
    monkeypatch.setattr(latent_noise.sampler, "sample", lambda unet, past, actions: past[:, -1] + 0.2)
    runs = [latent_noise.run(Plain(), dataset, starts, centres, (1.0,), seed=seed, batch_size=20, device="cpu")[0] for seed in (0, 0, 1)]
    np.testing.assert_array_equal(runs[0]["noise x1"], runs[1]["noise x1"])
    assert not np.array_equal(runs[0]["noise x1"], runs[2]["noise x1"], equal_nan=True)


def test_noise_columns_are_named_by_their_scale():
    assert [version_name(scale) for scale in (0.5, 1.0, 2.0)] == ["noise x0.5", "noise x1", "noise x2"]
