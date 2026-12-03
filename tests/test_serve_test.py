"""The serve test must tell apart a model that serves on FIRE, one that never serves, and one that invents balls."""

import numpy as np
import pytest
import torch

from wm import sampler
from wm.checks import serve_test
from wm.dataset import WindowDataset, to_model_range
from wm.env import FIRE, LEFT, NOOP
from wm.checks.serve_test import HOLD, ball_found, hold, pick_windows, summarize

# One pixel at 180: a total brightness of 180, inside the 140 to 195 a real ball measures.
BALL = torch.tensor([180, 65, 65], dtype=torch.uint8)


def frames_with_balls(present: list[bool]) -> torch.Tensor:
    """(B, 3, 64, 64) frames in [-1, 1]: black, with a one-pixel ball in mid-field where `present`."""
    frames = torch.zeros(len(present), 64, 64, 3, dtype=torch.uint8)
    for k, wanted in enumerate(present):
        if wanted:
            frames[k, 37, 30] = BALL
    return to_model_range(frames.permute(0, 3, 1, 2))


class ServingSampler:
    """Stands in for sampler.sample: draws a ball whenever the newest action is in `serves_on`."""

    def __init__(self, serves_on: set[int]):
        self.serves_on = serves_on
        self.static: list[float] = []
        self.actions: list[torch.Tensor] = []

    def __call__(self, unet, past_frames, actions, rounds=sampler.ROUNDS):
        self.static.append(torch.randn(1).item())
        self.actions.append(actions.clone())
        return frames_with_balls([int(a) in self.serves_on for a in actions[:, -1]])


def empty_window(batch: int = 3):
    return frames_with_balls([False] * batch)[:, None].repeat(1, 4, 1, 1, 1), torch.tensor([[LEFT, NOOP, LEFT, FIRE]] * batch)


# ---- ball_found ----


def test_ball_found_sees_the_made_up_ball_and_not_an_empty_frame():
    frames = torch.stack([frames_with_balls([True, False]), frames_with_balls([False, False])], dim=1)
    assert ball_found(frames).tolist() == [[True, False], [False, False]]


# ---- hold ----


def test_hold_keeps_the_real_history_and_then_holds_the_action(monkeypatch):
    fake = ServingSampler({FIRE})
    monkeypatch.setattr(sampler, "sample", fake)
    past, actions = empty_window()
    out = hold(None, past, actions, NOOP, seed=0)
    assert out.shape == (3, HOLD, 3, 64, 64)
    assert len(fake.actions) == HOLD
    assert fake.actions[0][0].tolist() == [LEFT, NOOP, LEFT, NOOP]  # 3 real actions, then the held one: the recorded FIRE is replaced
    assert fake.actions[3][0].tolist() == [NOOP, NOOP, NOOP, NOOP]
    assert actions[0].tolist() == [LEFT, NOOP, LEFT, FIRE]  # the caller's tensor is untouched


def test_fire_and_noop_runs_start_from_the_same_static(monkeypatch):
    fake = ServingSampler({FIRE})
    monkeypatch.setattr(sampler, "sample", fake)
    past, actions = empty_window()
    hold(None, past, actions, FIRE, seed=5)
    hold(None, past, actions, NOOP, seed=5)
    assert fake.static[:HOLD] == fake.static[HOLD:]


# ---- summarize, with stand-in models ----


def scores(serves_on: set[int], monkeypatch) -> dict:
    monkeypatch.setattr(sampler, "sample", ServingSampler(serves_on))
    past, actions = empty_window(batch=4)
    return summarize(ball_found(hold(None, past, actions, FIRE, 0)), ball_found(hold(None, past, actions, NOOP, 0)))


def test_a_model_like_the_real_game_serves_on_fire_and_invents_nothing(monkeypatch):
    summary = scores({FIRE}, monkeypatch)
    assert summary["served"] == 1.0 and summary["invented"] == 0.0


def test_a_model_that_never_serves(monkeypatch):
    summary = scores(set(), monkeypatch)
    assert summary["served"] == 0.0 and summary["invented"] == 0.0 and summary["ball_within_hold_of_fire"] == 0.0


def test_a_model_that_invents_balls(monkeypatch):
    summary = scores({FIRE, NOOP}, monkeypatch)
    assert summary["served"] == 1.0 and summary["invented"] == 1.0


def test_served_is_the_first_step_only_and_invented_is_any_step():
    after_fire = np.zeros((4, HOLD), dtype=bool)
    after_fire[0, 0] = True  # served at once
    after_fire[1, 4] = True  # a ball five steps late does not count as served
    after_noop = np.zeros((4, HOLD), dtype=bool)
    after_noop[2, HOLD - 1] = True  # a ball on the last step of doing nothing counts as invented
    summary = summarize(after_fire, after_noop)
    assert summary["served"] == 0.25
    assert summary["ball_within_hold_of_fire"] == 0.5
    assert summary["invented"] == 0.25
    assert summary["ball_on_first_step_of_noop"] == 0.0


# ---- pick_windows ----


def test_picked_windows_have_no_ball_in_any_of_their_four_frames(natural_dataset):
    dataset = WindowDataset(natural_dataset, context=4)
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    picks = pick_windows(dataset, ball_xy, 5, seed=0)
    assert len(set(picks.tolist())) == 5
    for index in picks:
        start = int(dataset.starts[index])
        assert (ball_xy[start : start + 4, 1] < 0).all()
        assert ball_found(dataset[int(index)]["frames"][None, :4]).sum() == 0  # and the frames agree


def test_same_seed_same_windows_and_too_many_is_an_error(natural_dataset):
    dataset = WindowDataset(natural_dataset, context=4)
    ball_xy = np.load(natural_dataset / "ball_xy.npy")
    assert pick_windows(dataset, ball_xy, 5, seed=1).tolist() == pick_windows(dataset, ball_xy, 5, seed=1).tolist()
    with pytest.raises(ValueError):
        pick_windows(dataset, ball_xy, 10**6, seed=0)


def test_run_on_real_windows_with_a_model_that_serves(monkeypatch, natural_dataset):
    monkeypatch.setattr(sampler, "sample", ServingSampler({FIRE}))
    dataset = WindowDataset(natural_dataset, context=4)
    summary, examples = serve_test.run(None, dataset, np.load(natural_dataset / "ball_xy.npy"), windows=6, seed=0, batch_size=4, device="cpu")
    assert summary["windows"] == 6 and summary["served"] == 1.0 and summary["invented"] == 0.0
    assert [tuple(e.shape) for e in examples] == [(4, 3, 64, 64)] * 3
