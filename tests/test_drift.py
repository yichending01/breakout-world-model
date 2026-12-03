"""The drift curve must measure error the way its definition says, and turn the curves into the right horizon."""

import math

import numpy as np
import pytest
import torch

from wm import rollout
from wm.checks import drift
from wm.dataset import WindowDataset
from wm.checks.drift import THRESHOLD, first_crossings, frame_errors, horizon, pick_clips, summarize, unrelated_partner


def stack(value: int, batch: int = 2, steps: int = 3) -> torch.Tensor:
    return torch.full((batch, steps, 3, 64, 64), value, dtype=torch.uint8)


# ---- frame_errors ----


def test_a_constant_difference_of_d_levels_has_rmse_d_and_absolute_error_d():
    errors = frame_errors(stack(30), stack(20))
    assert errors["rmse"].shape == (2, 3)
    assert errors["rmse"] == pytest.approx(10.0)
    assert errors["mae"] == pytest.approx(10.0)
    assert errors["psnr"] == pytest.approx(20 * math.log10(255 / 10))


def test_rmse_weighs_one_big_error_more_than_many_small_ones():
    # The same total absolute error, spread thin (haze) or packed into a few pixels (a misplaced paddle).
    real = stack(0, batch=1, steps=1)
    haze, packed = real.clone(), real.clone()
    haze[..., :, :] = 2
    packed[0, 0, :, 0, :] = 128  # one row of 64 pixels, all channels: 64 x 128 = 4096 x 2
    spread, tight = frame_errors(haze, real), frame_errors(packed, real)
    assert spread["mae"] == pytest.approx(tight["mae"])
    assert tight["rmse"][0, 0] > 7 * spread["rmse"][0, 0]


def test_errors_do_not_wrap_around_below_zero():
    # uint8 arithmetic would turn 20 - 30 into 246.
    assert frame_errors(stack(20), stack(30))["rmse"] == pytest.approx(10.0)


def test_identical_frames_have_zero_error_and_capped_psnr():
    errors = frame_errors(stack(77), stack(77))
    assert errors["rmse"] == pytest.approx(0.0)
    assert errors["psnr"] == pytest.approx(drift.MAX_PSNR)


def test_each_clip_and_step_is_scored_on_its_own():
    frames, real = stack(0, batch=2, steps=250), stack(0, batch=2, steps=250)
    frames[1, 180] = 6
    rmse = frame_errors(frames, real)["rmse"]
    assert rmse[1, 180] == pytest.approx(6.0)
    assert rmse.sum() == pytest.approx(6.0)


# ---- first_crossings and horizon ----


def test_first_crossing_is_the_first_step_strictly_above_the_threshold_counted_from_one():
    curves = np.array([
        [1.0, 5.0, 10.0, 10.5, 3.0, 12.0],  # 10.0 is not above 10; step 4 is
        [11.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # a spike at step 1 counts
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],  # never
    ])
    crossings = first_crossings(curves)
    assert crossings[:2].tolist() == [4.0, 1.0]
    assert math.isinf(crossings[2])


def test_horizon_is_the_median_clip():
    result = horizon(np.array([50.0, 100.0, 120.0, 300.0, np.inf]))
    assert result["horizon_steps"] == 120
    assert result["horizon_seconds"] == 8.0
    assert result["clips_that_crossed"] == 4 and result["clips"] == 5
    assert result["quarter_of_clips_by_step"] == 100


def test_one_early_spike_does_not_move_the_horizon():
    steady = np.array([100.0, 110.0, 120.0, 130.0, 140.0])
    with_spike = steady.copy()
    with_spike[4] = 2.0
    assert horizon(with_spike)["horizon_steps"] == 110
    assert abs(horizon(with_spike)["horizon_steps"] - horizon(steady)["horizon_steps"]) <= 10


def test_horizon_is_none_when_most_clips_never_cross():
    result = horizon(np.array([40.0, np.inf, np.inf, np.inf]))
    assert result["horizon_steps"] is None and result["horizon_seconds"] is None
    assert result["clips_that_crossed"] == 1


# ---- pick_clips ----


def skilled_flags(path) -> np.ndarray:
    return np.load(path / "skilled_episode.npy")


def test_half_the_clips_are_from_skilled_episodes_and_half_from_mixed(natural_dataset):
    dataset, flags = WindowDataset(natural_dataset, context=4), skilled_flags(natural_dataset)
    assert flags.any() and not flags.all(), "the fixture needs both kinds of episode"
    picks, skilled = pick_clips(dataset, flags, steps=40, count=20, seed=0)
    assert skilled.sum() == 10
    assert skilled.tolist() == flags[picks].tolist()
    assert len(set(picks.tolist())) == 20


def test_clips_stay_inside_one_episode(natural_dataset):
    dataset, flags = WindowDataset(natural_dataset, context=4), skilled_flags(natural_dataset)
    picks, _ = pick_clips(dataset, flags, steps=40, count=20, seed=0)
    for start in picks:
        assert len(set(dataset.episode_ids[start : start + 44])) == 1


def test_clips_are_shuffled_so_a_batch_holds_both_kinds(natural_dataset):
    dataset, flags = WindowDataset(natural_dataset, context=4), skilled_flags(natural_dataset)
    _, skilled = pick_clips(dataset, flags, steps=40, count=20, seed=0)
    assert skilled[:10].any() and not skilled[:10].all()


def test_same_seed_same_clips(natural_dataset):
    dataset, flags = WindowDataset(natural_dataset, context=4), skilled_flags(natural_dataset)
    first, _ = pick_clips(dataset, flags, 40, 20, seed=1)
    again, _ = pick_clips(dataset, flags, 40, 20, seed=1)
    other, _ = pick_clips(dataset, flags, 40, 20, seed=2)
    assert first.tolist() == again.tolist() and first.tolist() != other.tolist()


def test_asking_for_clips_no_episode_can_hold_is_an_error(natural_dataset):
    dataset, flags = WindowDataset(natural_dataset, context=4), skilled_flags(natural_dataset)
    with pytest.raises(ValueError):
        pick_clips(dataset, flags, steps=5000, count=4, seed=0)


def test_unrelated_partner_is_another_clip_from_another_episode():
    episodes = np.array([3, 3, 3, 7, 7, 9])
    partner = unrelated_partner(episodes)
    assert all(episodes[partner[k]] != episodes[k] for k in range(6))
    with pytest.raises(ValueError):
        unrelated_partner(np.array([4, 4, 4]))


# ---- the whole test, with stand-in rollouts ----


def run_with(fake_rollout, monkeypatch, dataset_path, steps=40, count=8):
    monkeypatch.setattr(rollout, "rollout", fake_rollout)
    dataset = WindowDataset(dataset_path, context=4)
    return drift.run(None, dataset, skilled_flags(dataset_path), steps, count, seed=0, batch_size=4, device="cpu")


def test_a_model_that_repeats_the_start_frame_scores_exactly_as_that_reference(monkeypatch, natural_dataset):
    def frozen(unet, frames, actions):
        return frames[:, -1:].expand(-1, actions.shape[1] - 3, -1, -1, -1)

    results, skilled = run_with(frozen, monkeypatch, natural_dataset)
    assert results["model"]["rmse"].shape == (8, 40) and skilled.sum() == 4
    assert np.array_equal(results["model"]["rmse"], results["start_frame"]["rmse"])
    summary = summarize(results, skilled)
    assert summary["first_step_no_better_than_repeated_start_frame"] == 1


def test_the_real_game_itself_would_score_zero_drift(monkeypatch, natural_dataset):
    # Replay the recorded frames as if the model had produced them: the rollout is given the
    # start frames, so find them in the dataset and return what came next.
    dataset = WindowDataset(natural_dataset, context=4)
    stored = torch.from_numpy(np.asarray(dataset.frames))

    def perfect(unet, frames, actions):
        out = []
        for clip in frames:
            first = ((clip[0] + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0)
            last = ((clip[3] + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0)
            start = next(i for i in range(len(stored) - 44) if torch.equal(stored[i], first) and torch.equal(stored[i + 3], last)
                         and len(set(dataset.episode_ids[i : i + 44])) == 1
                         and np.array_equal(dataset.actions[i : i + 43], actions[len(out)].numpy()))
            out.append(stored[start + 4 : start + 44].permute(0, 3, 1, 2).float() / 127.5 - 1)
        return torch.stack(out)

    results, skilled = run_with(perfect, monkeypatch, natural_dataset)
    assert results["model"]["rmse"].max() == 0.0
    summary = summarize(results, skilled)
    assert summary["all"]["horizon_steps"] is None and summary["all"]["clips_that_crossed"] == 0
    assert summary["first_step_no_better_than_repeated_start_frame"] is None or results["start_frame"]["rmse"].min() == 0.0


def test_unrelated_frames_are_further_from_the_truth_than_the_repeated_start_frame_early_on(monkeypatch, natural_dataset):
    def frozen(unet, frames, actions):
        return frames[:, -1:].expand(-1, actions.shape[1] - 3, -1, -1, -1)

    results, _ = run_with(frozen, monkeypatch, natural_dataset)
    assert np.median(results["unrelated"]["rmse"][:, 0]) > np.median(results["start_frame"]["rmse"][:, 0])


def test_csv_and_chart_are_written(monkeypatch, natural_dataset, tmp_path):
    def frozen(unet, frames, actions):
        return frames[:, -1:].expand(-1, actions.shape[1] - 3, -1, -1, -1)

    results, skilled = run_with(frozen, monkeypatch, natural_dataset)
    summary = summarize(results, skilled)
    drift.write_csv(tmp_path / "d.csv", results, skilled)
    drift.draw_chart(tmp_path / "d.png", results, summary, "test")
    rows = (tmp_path / "d.csv").read_text().splitlines()
    assert len(rows) == 41 and rows[0].startswith("step,seconds,rmse_median")
    assert (tmp_path / "d.png").stat().st_size > 5000


def test_the_threshold_is_ten():
    assert THRESHOLD == 10.0
