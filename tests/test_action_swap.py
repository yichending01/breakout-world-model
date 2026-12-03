"""The action-swap test must score a model that follows actions as passing and one that ignores them as failing."""

import numpy as np
import pytest
import torch

from wm import sampler
from wm.checks import action_swap
from wm.checks.action_swap import MIN_GAP, WALL_MARGIN, paddle_centres, pick_windows, summarize, swap
from wm.dataset import WindowDataset, to_model_range
from wm.env import LEFT, RIGHT
from wm.checks.paddle import find_paddle, room_to_move

PADDLE_COLOUR = torch.tensor([200, 72, 72], dtype=torch.uint8)


def frames_with_paddles(lefts: list[int]) -> torch.Tensor:
    """(B, 3, 64, 64) frames in [-1, 1], black with a 7-wide paddle starting at each given column."""
    frames = torch.zeros(len(lefts), 64, 64, 3, dtype=torch.uint8)
    for k, left in enumerate(lefts):
        frames[k, 58, left : left + 7] = PADDLE_COLOUR
    return to_model_range(frames.permute(0, 3, 1, 2))


def window(lefts: list[int]):
    """Past frames (B, 4, 3, 64, 64) whose newest frame has the paddle at `lefts`, and no-op history."""
    newest = frames_with_paddles(lefts)
    past = torch.stack([newest, newest, newest, newest], dim=1)
    return past, torch.zeros(len(lefts), 4, dtype=torch.long)


class FollowingSampler:
    """Stands in for sampler.sample: moves the paddle `step` columns the way the newest action says."""

    def __init__(self, step: int):
        self.step = step
        self.static: list[float] = []
        self.newest_actions: list[list[int]] = []
        self.history: list[torch.Tensor] = []

    def __call__(self, unet, past_frames, actions, rounds=sampler.ROUNDS):
        self.static.append(torch.randn(1).item())  # what the real sampler would start from
        self.newest_actions.append(actions[:, -1].tolist())
        self.history.append(actions[:, :-1].clone())
        lefts = []
        for frame, action in zip(past_frames[:, -1], actions[:, -1].tolist()):
            centre = paddle_centres(frame[None])[0]
            move = {LEFT: -self.step, RIGHT: self.step}.get(action, 0)
            lefts.append(int(round(centre - 3)) + move)
        return frames_with_paddles(lefts)


# ---- swap ----


def test_swap_runs_left_then_right_from_the_same_static(monkeypatch):
    fake = FollowingSampler(5)
    monkeypatch.setattr(sampler, "sample", fake)
    past, actions = window([20, 30])
    swap(None, past, actions, seed=7)
    assert fake.newest_actions == [[LEFT, LEFT], [RIGHT, RIGHT]]
    assert fake.static[0] == fake.static[1]


def test_swap_changes_only_the_newest_action_and_not_the_callers_tensor(monkeypatch):
    fake = FollowingSampler(5)
    monkeypatch.setattr(sampler, "sample", fake)
    past = window([20, 30])[0]
    actions = torch.tensor([[1, 2, 3, 0], [3, 3, 2, 1]])
    before = actions.clone()
    swap(None, past, actions, seed=7)
    assert torch.equal(actions, before)
    for history in fake.history:
        assert torch.equal(history, before[:, :3])


# ---- summarize ----


def scores(step: int, monkeypatch, lefts=(15, 25, 35, 45)) -> dict:
    monkeypatch.setattr(sampler, "sample", FollowingSampler(step))
    past, actions = window(list(lefts))
    left_frames, right_frames = swap(None, past, actions, seed=0)
    return summarize(paddle_centres(past[:, -1]), paddle_centres(left_frames), paddle_centres(right_frames))


def test_a_model_that_moves_like_the_real_game_passes(monkeypatch):
    summary = scores(5, monkeypatch)
    assert summary["mean_gap"] == pytest.approx(10.0)
    assert summary["mean_move_after_left"] == pytest.approx(-5.0)
    assert summary["mean_move_after_right"] == pytest.approx(5.0)
    assert summary["passed_fraction"] == 1.0 and summary["test_passes"]


def test_a_model_that_ignores_the_action_fails(monkeypatch):
    summary = scores(0, monkeypatch)
    assert summary["mean_gap"] == pytest.approx(0.0)
    assert summary["passed_fraction"] == 0.0 and not summary["test_passes"]


def test_a_weak_response_fails_and_half_the_real_response_passes(monkeypatch):
    assert scores(2, monkeypatch)["passed_fraction"] == 0.0  # gap 4, under MIN_GAP
    assert scores(3, monkeypatch)["passed_fraction"] == 1.0  # gap 6


def test_a_model_that_moves_the_wrong_way_fails(monkeypatch):
    summary = scores(-5, monkeypatch)
    assert summary["mean_gap"] == pytest.approx(-10.0)
    assert summary["wrong_way_fraction"] == 1.0 and not summary["test_passes"]


def test_a_missing_paddle_counts_as_a_failed_window():
    before = np.array([20.0, 20.0, 20.0, 20.0])
    after_left = np.array([15.0, np.nan, 15.0, 15.0])
    after_right = np.array([25.0, 25.0, np.nan, 25.0])
    summary = summarize(before, after_left, after_right)
    assert summary["paddle_found_fraction"] == 0.5
    assert summary["passed_fraction"] == 0.5
    assert summary["mean_gap"] == pytest.approx(10.0)  # averaged over the windows where it was found


def test_the_bar_is_90_percent_of_windows():
    before = np.full(10, 30.0)
    nine_pass = summarize(before, np.full(10, 25.0), np.array([35.0] * 9 + [25.0]))
    eight_pass = summarize(before, np.full(10, 25.0), np.array([35.0] * 8 + [25.0] * 2))
    assert nine_pass["test_passes"] and not eight_pass["test_passes"]


def test_the_gap_bar_is_inclusive():
    summary = summarize(np.array([30.0]), np.array([27.5]), np.array([27.5 + MIN_GAP]))
    assert summary["passed_fraction"] == 1.0


# ---- pick_windows ----


def test_picked_windows_have_the_paddle_clear_of_both_walls(natural_dataset):
    dataset = WindowDataset(natural_dataset, context=4)
    picks = pick_windows(dataset, 50, seed=0)
    assert len(set(picks.tolist())) == 50
    for index in picks:
        newest = np.asarray(dataset.frames[int(dataset.starts[index]) + 3])
        assert room_to_move(find_paddle(newest)) >= WALL_MARGIN


def test_picked_windows_match_what_the_dataset_item_holds(natural_dataset):
    # The frame checked for the wall margin must be the newest past frame the model is given.
    dataset = WindowDataset(natural_dataset, context=4)
    index = int(pick_windows(dataset, 1, seed=3)[0])
    newest = dataset[index]["frames"][3]
    assert room_to_move(find_paddle(np.asarray(dataset.frames[int(dataset.starts[index]) + 3]))) >= WALL_MARGIN
    assert paddle_centres(newest[None])[0] == pytest.approx(find_paddle(np.asarray(dataset.frames[int(dataset.starts[index]) + 3])).centre)


def test_same_seed_same_windows(natural_dataset):
    dataset = WindowDataset(natural_dataset, context=4)
    assert pick_windows(dataset, 20, seed=1).tolist() == pick_windows(dataset, 20, seed=1).tolist()
    assert pick_windows(dataset, 20, seed=1).tolist() != pick_windows(dataset, 20, seed=2).tolist()


def test_asking_for_more_windows_than_exist_is_an_error(natural_dataset):
    with pytest.raises(ValueError):
        pick_windows(WindowDataset(natural_dataset, context=4), 10**6, seed=0)


# ---- the whole test, with a stand-in sampler ----


def test_run_scores_a_following_model_as_passing_on_real_windows(monkeypatch, natural_dataset):
    monkeypatch.setattr(sampler, "sample", FollowingSampler(5))
    dataset = WindowDataset(natural_dataset, context=4)
    summary, examples = action_swap.run(None, dataset, windows=40, seed=0, rounds=3, batch_size=16, device="cpu")
    assert summary["windows"] == 40
    assert summary["mean_gap"] == pytest.approx(10.0, abs=0.5)
    assert summary["test_passes"]
    assert [tuple(e.shape) for e in examples] == [(8, 3, 64, 64)] * 3
