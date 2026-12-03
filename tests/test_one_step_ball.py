"""The one-step ball test must pick only windows with a ball throughout, and measure distances correctly."""

import numpy as np
import pytest
import torch

from wm.checks import one_step_ball
from wm.checks.ball_survival import recorded_centres
from wm.dataset import WindowDataset
from wm.checks.one_step_ball import VERSIONS, eligible_starts, pick_windows, summarize
from wm.train import CONTEXT

NAN = np.nan


# ---- eligible_starts ----


def test_a_window_needs_a_ball_in_all_five_frames():
    episode_ids = np.zeros(12, dtype=np.int64)
    ball_xy = np.full((12, 2), 50)
    ball_xy[6] = -1  # no ball in frame 6: every window that contains it is out
    assert eligible_starts(episode_ids, ball_xy).tolist() == [0, 1, 7]


def test_a_window_does_not_cross_an_episode_boundary():
    episode_ids = np.array([0] * 6 + [1] * 6)
    ball_xy = np.full((12, 2), 50)
    assert eligible_starts(episode_ids, ball_xy).tolist() == [0, 1, 6, 7]


def test_eligible_windows_in_a_real_dataset_have_a_ball_throughout(natural_dataset):
    episode_ids = np.load(natural_dataset / "episode_ids.npy")
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    starts = eligible_starts(episode_ids, ball_xy)
    assert len(starts) > 1000
    for offset in range(CONTEXT + 1):
        assert (ball_xy[starts + offset, 1] >= 0).all()
        assert (episode_ids[starts + offset] == episode_ids[starts]).all()


# ---- pick_windows ----


def test_half_the_windows_are_skilled_and_none_repeats():
    starts = np.arange(100)
    skilled = np.arange(100) < 30
    picks = pick_windows(starts, skilled, 40, seed=0)
    assert len(picks) == 40 and len(set(picks.tolist())) == 40
    assert skilled[picks].sum() == 20


def test_the_same_seed_picks_the_same_windows():
    starts, skilled = np.arange(100), np.arange(100) % 2 == 0
    assert pick_windows(starts, skilled, 20, seed=5).tolist() == pick_windows(starts, skilled, 20, seed=5).tolist()
    assert pick_windows(starts, skilled, 20, seed=5).tolist() != pick_windows(starts, skilled, 20, seed=6).tolist()


def test_asking_for_more_skilled_windows_than_exist_is_an_error():
    with pytest.raises(ValueError, match="skilled"):
        pick_windows(np.arange(100), np.arange(100) < 3, 20, seed=0)


# ---- summarize ----


def test_shares_and_distances_on_known_positions():
    centres = np.array([[30.0, 10.0]] * 5)
    positions = np.array([[30.0, 10.0], [30.0, 10.6], [32.0, 10.0], [40.0, 40.0], [NAN, NAN]])  # 0, 0.6, 2, far, none
    result = summarize(positions, centres)
    assert result["windows"] == 5
    assert result["within_3px"] == pytest.approx(3 / 5)
    assert result["within_1px"] == pytest.approx(2 / 5)
    assert result["elsewhere"] == pytest.approx(1 / 5)
    assert result["nothing_found"] == pytest.approx(1 / 5)
    assert result["median_distance"] == pytest.approx(0.6)  # of 0, 0.6 and 2: the far one is not counted
    assert result["mean_distance"] == pytest.approx((0 + 0.6 + 2) / 3)


def test_the_four_shares_cover_every_window():
    rng = np.random.default_rng(0)
    centres = rng.uniform(10, 50, size=(200, 2))
    positions = centres + rng.normal(0, 2, size=(200, 2))
    positions[::7] = NAN
    result = summarize(positions, centres)
    assert result["within_3px"] + result["elsewhere"] + result["nothing_found"] == pytest.approx(1.0)
    assert result["within_1px"] <= result["within_3px"]


def test_windows_without_a_reference_are_left_out():
    centres = np.array([[30.0, 10.0], [NAN, NAN], [20.0, 20.0]])
    positions = np.array([[30.0, 10.0], [5.0, 5.0], [20.0, 20.0]])
    result = summarize(positions, centres)
    assert result["windows"] == 2 and result["within_1px"] == 1.0


def test_nothing_near_gives_nan_distances_not_an_error():
    result = summarize(np.full((3, 2), NAN), np.array([[30.0, 10.0]] * 3))
    assert result["nothing_found"] == 1.0 and np.isnan(result["median_distance"])


# ---- run ----


class Echo:
    """A stand-in model whose 'next frame' is one of the past frames, and whose autoencoder changes nothing."""

    latent = False

    def __init__(self, which: int):
        self.which = which
        self.calls = 0

    def sample(self, past_frames, actions):
        self.calls += 1
        assert past_frames.shape[1:] == (CONTEXT, 3, 64, 64) and actions.shape[1:] == (CONTEXT,)
        return past_frames[:, self.which]

    def to_model(self, frames):
        return frames

    def to_frames(self, values):
        return values


def test_each_version_is_measured_on_the_right_frame(natural_dataset):
    dataset = WindowDataset(natural_dataset, context=CONTEXT, in_memory=True)
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    starts = eligible_starts(dataset.episode_ids, ball_xy)[:120]
    newest, oldest = Echo(CONTEXT - 1), Echo(0)
    found = one_step_ball.run(newest, oldest, dataset, starts, seed=0, batch_size=50, device="cpu")
    assert set(found) == set(VERSIONS) and all(found[name].shape == (120, 2) for name in VERSIONS)
    assert newest.calls == 3 and oldest.calls == 3  # 120 windows in batches of 50

    # "rebuilt" went through a do-nothing autoencoder, so it is the real frame.
    np.testing.assert_array_equal(found["rebuilt"], found["real"])
    # The real next frame's ball is where the emulator says it is at index start + CONTEXT ...
    target, _ = recorded_centres(ball_xy[starts + CONTEXT])
    assert summarize(found["real"], target)["within_1px"] > 0.8
    # ... and each stand-in's ball is where the emulator says it was in the past frame it returned.
    previous, _ = recorded_centres(ball_xy[starts + CONTEXT - 1])
    first, _ = recorded_centres(ball_xy[starts])
    assert summarize(found["pixel"], previous)["within_1px"] > 0.8
    assert summarize(found["latent"], first)["within_1px"] > 0.8
    # Against the target, a frame that is one step old is a worse answer than the real frame.
    assert summarize(found["pixel"], target)["within_1px"] < summarize(found["real"], target)["within_1px"]


def test_the_static_is_the_same_for_the_same_seed(natural_dataset):
    class Noisy(Echo):
        def sample(self, past_frames, actions):
            return torch.randn(past_frames.shape[0], 3, 64, 64)

    dataset = WindowDataset(natural_dataset, context=CONTEXT, in_memory=True)
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    starts = eligible_starts(dataset.episode_ids, ball_xy)[:8]
    seen = []

    class Recording(Noisy):
        def sample(self, past_frames, actions):
            frame = super().sample(past_frames, actions)
            seen.append(frame)
            return frame

    one_step_ball.run(Recording(0), Recording(0), dataset, starts, seed=4, batch_size=8, device="cpu")
    one_step_ball.run(Recording(0), Recording(0), dataset, starts, seed=4, batch_size=8, device="cpu")
    assert torch.equal(seen[0], seen[1])  # the two models start from the same static
    assert torch.equal(seen[0], seen[2])  # and a second run repeats the first
