"""Training windows must never span two episodes, and must return the stored data unchanged."""

import numpy as np
import pytest
import torch

from wm.dataset import WindowDataset, to_model_range, to_uint8, valid_window_starts


def test_valid_starts_on_a_hand_made_example():
    #                       0  1  2  3  4  5  6  7  8  9 10 11 12
    episode_ids = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    # Windows of 5: starts 0-2 fit in episode 0, 3-6 cross the boundary, 7-8 fit in episode 1.
    assert valid_window_starts(episode_ids, 5).tolist() == [0, 1, 2, 7, 8]


def test_each_boundary_removes_window_minus_one_starts():
    episode_ids = np.repeat(np.arange(10), 50)
    starts = valid_window_starts(episode_ids, 5)
    assert len(starts) == 10 * (50 - 4)


def test_episode_shorter_than_window_gives_no_starts():
    episode_ids = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    assert valid_window_starts(episode_ids, 5).tolist() == [3]
    assert valid_window_starts(np.array([0, 0]), 5).tolist() == []


def test_window_of_one_keeps_every_frame():
    episode_ids = np.array([0, 0, 1, 1, 2])
    assert valid_window_starts(episode_ids, 1).tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("fixture", ["short_dataset", "natural_dataset"])
def test_no_window_crosses_an_episode_on_real_data(fixture, request):
    dataset = WindowDataset(request.getfixturevalue(fixture), context=4)
    assert len(dataset) > 0
    for start in dataset.starts:
        assert len(set(dataset.episode_ids[start : start + 5])) == 1
    # Nothing valid was thrown away either.
    crossing = len(dataset.episode_ids) - 4 - len(dataset)
    boundaries = dataset.episode_ids[-1] - dataset.episode_ids[0]
    assert crossing == 4 * boundaries


def test_item_matches_stored_arrays(short_dataset):
    dataset = WindowDataset(short_dataset, context=4)
    item = dataset[17]
    start = int(dataset.starts[17])

    assert item["frames"].shape == (5, 3, 64, 64) and item["frames"].dtype == torch.float32
    assert item["actions"].shape == (4,) and item["actions"].dtype == torch.int64
    assert item["frames"].min() >= -1.0 and item["frames"].max() <= 1.0

    stored = torch.from_numpy(dataset.frames[start : start + 5]).permute(0, 3, 1, 2)
    assert torch.equal(to_uint8(item["frames"]), stored)
    assert item["actions"].tolist() == dataset.actions[start : start + 4].tolist()


def test_context_zero_gives_single_frames(short_dataset):
    dataset = WindowDataset(short_dataset, context=0)
    assert len(dataset) == 1000
    item = dataset[0]
    assert item["frames"].shape == (1, 3, 64, 64) and item["actions"].shape == (0,)


def test_memory_mapped_loading_gives_the_same_items(short_dataset):
    in_memory = WindowDataset(short_dataset, context=4, in_memory=True)[5]
    mapped = WindowDataset(short_dataset, context=4, in_memory=False)[5]
    assert torch.equal(in_memory["frames"], mapped["frames"])


def test_pixel_range_round_trip():
    values = torch.arange(256, dtype=torch.uint8)
    scaled = to_model_range(values)
    assert scaled.min() == -1.0 and scaled.max() == 1.0
    assert torch.equal(to_uint8(scaled), values)
    assert to_uint8(torch.tensor([-5.0, 5.0])).tolist() == [0, 255]
