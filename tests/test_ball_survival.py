"""Ball survival must sort frames into the right state, and count only steps where the real game has a ball."""

import numpy as np
import pytest
import torch

from wm import rollout
from wm.checks import ball_survival
from wm.checks.ball_survival import HORIZONS, ball_positions, ball_states, every_step, moving_like_a_ball, recorded_centres, summarize
from wm.dataset import WindowDataset

NAN = np.nan


def track(points) -> np.ndarray:
    """One clip's detections, (1, T, 2): each point is (row, col) or None."""
    return np.array([[(NAN, NAN) if p is None else p for p in points]], dtype=float)


# ---- recorded_centres ----


def test_recorded_positions_become_64_pixel_centres_and_minus_one_means_no_ball():
    centres, has_ball = recorded_centres(np.array([[75, 125], [-1, -1]]))
    assert has_ball.tolist() == [True, False]
    # The raw ball is 2 wide and 4 tall with its top-left at (75, 125): centre (76, 127) on a 160 x 210 screen.
    assert centres[0] == pytest.approx([127 * 64 / 210 - 0.5, 76 * 64 / 160 - 0.5])
    assert np.isnan(centres[1]).all()


def test_recorded_centres_match_where_the_detector_finds_the_real_ball(natural_dataset):
    frames = np.load(natural_dataset / "frames.npy")[200:500]
    centres, has_ball = recorded_centres(np.load(natural_dataset / "ball_xy.npy")[200:500])
    found = ball_positions(frames[None])[0]
    both = has_ball & ~np.isnan(found[:, 0])
    assert both.sum() > 150
    assert np.median(np.linalg.norm(found[both] - centres[both], axis=-1)) < 1.0


# ---- moving_like_a_ball ----


def test_a_steady_ball_is_moving():
    assert moving_like_a_ball(track([(30, 10), (33, 12), (36, 14), (39, 16)])).tolist() == [[True] * 4]


def test_a_stuck_dot_is_not_moving():
    assert not moving_like_a_ball(track([(30, 10)] * 6)).any()


def test_speckle_that_jumps_about_is_not_moving():
    assert not moving_like_a_ball(track([(12, 5), (50, 40), (20, 55), (45, 8), (15, 30)])).any()


def test_two_detections_in_a_row_are_not_enough():
    assert not moving_like_a_ball(track([None, (30, 10), (33, 12), None, None])).any()


def test_a_gap_splits_a_track_and_each_part_is_judged_alone():
    points = [(30, 10), (33, 12), (36, 14), None, (42, 18), (45, 20), None]
    assert moving_like_a_ball(track(points)).tolist() == [[True, True, True, False, False, False, False]]


def test_a_bounce_is_still_a_ball():
    # Direction flips at the wall; the step size stays in range.
    assert moving_like_a_ball(track([(30, 6), (33, 4), (36, 6), (39, 8)])).all()


# ---- ball_states ----


def test_every_frame_gets_exactly_one_state():
    rng = np.random.default_rng(0)
    positions = rng.uniform(10, 60, (6, 40, 2))
    positions[rng.random((6, 40)) < 0.3] = NAN
    centres = rng.uniform(10, 60, (6, 40, 2))
    states = ball_states(positions, centres)
    assert (sum(states[name].astype(int) for name in states) == 1).all()


def test_states_on_a_made_up_clip():
    real = track([(30, 10), (33, 12), (36, 14), (39, 16), (42, 18), (45, 20), (48, 22), (51, 24)])
    model = track([
        (30, 10),  # on the real ball
        (34, 13),  # 1.4 px off: still on track
        (20, 40),  # elsewhere, part of a moving run
        (23, 42),
        (26, 44),
        None,  # nothing
        (15, 50),  # a lone hit far from everything
        None,
    ])
    states = ball_states(model, real)
    assert states["on_track"][0].tolist() == [True, True, False, False, False, False, False, False]
    assert states["elsewhere"][0].tolist() == [False, False, True, True, True, False, False, False]
    assert states["stray"][0].tolist() == [False, False, False, False, False, False, True, False]
    assert states["no_ball"][0].tolist() == [False, False, False, False, False, True, False, True]


def test_three_pixels_is_on_track_and_just_over_is_not():
    real = track([(30.0, 10.0)] * 2)
    assert ball_states(track([(33.0, 10.0), (33.1, 10.0)]), real)["on_track"][0].tolist() == [True, False]


def test_a_stuck_dot_on_the_real_balls_spot_is_on_track_but_elsewhere_it_is_stray():
    stuck = track([(40, 40)] * 5)
    assert ball_states(stuck, stuck.copy())["on_track"].all()
    assert ball_states(stuck, track([(20, 20)] * 5))["stray"].all()


# ---- summarize ----


def test_only_clips_where_the_real_game_has_a_ball_at_that_step_are_counted():
    steps = 15
    real_centres = np.full((4, steps, 2), 30.0)
    has_ball = np.ones((4, steps), dtype=bool)
    has_ball[3] = False  # the real game has no ball in clip 3
    real_centres[3] = NAN
    model = np.full((4, steps, 2), NAN)
    model[0] = 30.0  # on track
    model[3] = 30.0  # would look like a hit, but must not be counted
    summary = summarize(model, real_centres.copy(), real_centres, has_ball, horizons=(15,))["15"]
    assert summary["clips_counted"] == 3
    assert summary["on_track"] == pytest.approx(1 / 3)
    assert summary["no_ball"] == pytest.approx(2 / 3)
    assert summary["seconds"] == 1.0


def test_the_four_shares_add_up_to_one():
    rng = np.random.default_rng(1)
    model = rng.uniform(10, 60, (50, 75, 2))
    model[rng.random((50, 75)) < 0.4] = NAN
    centres = rng.uniform(10, 60, (50, 75, 2))
    summary = summarize(model, centres.copy(), centres, np.ones((50, 75), dtype=bool))
    for step in HORIZONS:
        entry = summary[str(step)]
        assert sum(entry[name] for name in ball_survival.STATES) == pytest.approx(1.0)
        assert entry["real_game_ball_found"] == 1.0


def test_the_real_frames_are_put_in_the_same_four_states_and_their_shares_add_up_to_one():
    # 4 clips with a real ball. The detector finds it in clip 0, misses it in clip 1, and in clips 2 and 3
    # fires 20 pixels away: on a dot that travels like a ball in clip 2, on one that stays put in clip 3.
    steps = 15
    centres = np.zeros((4, steps, 2))
    centres[..., 0], centres[..., 1] = 30.0, 10.0 + 2.0 * np.arange(steps)
    real = centres.copy()
    real[1] = NAN
    real[2, :, 0] += 20.0
    real[3] = (50.0, 50.0)
    entry = summarize(np.full((4, steps, 2), NAN), real, centres, np.ones((4, steps), dtype=bool), horizons=(15,))["15"]
    assert [entry[name] for name in ball_survival.REAL_STATES.values()] == [0.25, 0.25, 0.25, 0.25]
    assert list(ball_survival.REAL_STATES) == list(ball_survival.STATES)
    # Scored as if a model had produced them, the same frames get the same shares.
    as_model = summarize(real, real, centres, np.ones((4, steps), dtype=bool), horizons=(15,))["15"]
    assert all(as_model[name] == entry[saved_as] for name, saved_as in ball_survival.REAL_STATES.items())


# ---- the whole test, with stand-in rollouts ----


def run_with(fake_rollout, monkeypatch, path, count=8):
    monkeypatch.setattr(rollout, "rollout", fake_rollout)
    dataset = WindowDataset(path, context=4)
    skilled = np.load(path / "skilled_episode.npy")
    ball_xy = np.load(path / "ball_xy.npy")
    return ball_survival.run(None, dataset, skilled, ball_xy, count, seed=0, batch_size=4, device="cpu")


def test_black_frames_score_no_ball_everywhere(monkeypatch, natural_dataset):
    def black(unet, frames, actions):
        return -torch.ones(len(frames), actions.shape[1] - 3, 3, 64, 64)

    model, real, centres, has_ball = run_with(black, monkeypatch, natural_dataset)
    summary = summarize(model, real, centres, has_ball)
    for step in HORIZONS:
        assert summary[str(step)]["no_ball"] == 1.0


def test_the_real_frames_score_as_the_real_game_does(monkeypatch, natural_dataset):
    # Score the real frames as if the model had produced them: "on track" must equal the reference.
    def black(unet, frames, actions):
        return -torch.ones(len(frames), actions.shape[1] - 3, 3, 64, 64)

    _, real, centres, has_ball = run_with(black, monkeypatch, natural_dataset, count=16)
    summary = summarize(real, real, centres, has_ball)
    assert real.shape == (16, 75, 2)
    for step in HORIZONS:
        entry = summary[str(step)]
        assert entry["on_track"] == entry["real_game_ball_found"]
        assert entry["elsewhere"] == 0.0
    found = ~np.isnan(real[..., 0])
    assert found[has_ball].mean() > 0.85  # the detector sees most real balls
    assert not found[~has_ball].any()  # and never one that is not there


# ---- every_step ----


def test_every_step_agrees_with_the_three_horizons_and_covers_all_steps():
    rng = np.random.default_rng(0)
    clips, steps = 40, max(HORIZONS)
    centres = rng.uniform(15, 50, size=(clips, steps, 2))
    has_ball = rng.random((clips, steps)) > 0.1
    centres[~has_ball] = NAN
    model = centres + rng.normal(0, 2.5, size=centres.shape)
    model[rng.random((clips, steps)) < 0.2] = NAN
    real = np.where(has_ball[..., None], centres, NAN)

    series = every_step(model, real, centres, has_ball)
    at_horizons = summarize(model, real, centres, has_ball)
    assert series["step"] == list(range(1, steps + 1))
    for name in ("on_track", "elsewhere", "stray", "no_ball", "real_game_ball_found", "real_game_elsewhere", "real_game_stray", "real_game_no_ball", "clips_counted"):
        assert len(series[name]) == steps
        for horizon in HORIZONS:
            assert series[name][horizon - 1] == at_horizons[str(horizon)][name]
    for t in range(steps):
        assert series["on_track"][t] + series["elsewhere"][t] + series["stray"][t] + series["no_ball"][t] == pytest.approx(1.0)
