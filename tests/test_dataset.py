"""Training windows must never span two episodes, and must return the stored data unchanged."""

import numpy as np
import pytest
import torch

from wm.dataset import LatentWindowDataset, WindowDataset, latent_paths, rollout_clips, to_model_range, to_uint8, valid_window_starts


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


# ---- rollout_clips ----


def test_rollout_clips_have_the_shapes_the_rollout_loop_takes(short_dataset):
    frames, actions = rollout_clips(WindowDataset(short_dataset, context=4), steps=10, count=3)
    assert frames.shape == (3, 14, 3, 64, 64) and frames.dtype == torch.float32
    assert actions.shape == (3, 13) and actions.dtype == torch.int64
    assert frames.min() >= -1.0 and frames.max() <= 1.0


def test_a_clip_is_a_run_of_training_windows(short_dataset):
    # Window k of a clip (5 frames, 4 actions) must be exactly what the training set holds there,
    # so a rollout is given its actions in the same alignment the model was trained on.
    dataset = WindowDataset(short_dataset, context=4)
    frames, actions = rollout_clips(dataset, steps=10, count=2)
    stored = np.load(short_dataset / "frames.npy")
    for clip in range(2):
        first = to_uint8(frames[clip, 0]).permute(1, 2, 0).numpy()
        start = next(i for i in dataset.starts if np.array_equal(stored[i], first) and
                     np.array_equal(dataset.actions[i : i + 13], actions[clip].numpy()))
        index = int(np.nonzero(dataset.starts == start)[0][0])
        for k in range(10):
            item = dataset[index + k]
            assert torch.equal(item["frames"], frames[clip, k : k + 5])
            assert torch.equal(item["actions"], actions[clip, k : k + 4])


def test_rollout_clips_stay_inside_one_episode(short_dataset):
    # Episodes here are 100 steps long, so a 60-frame clip only fits in a few places.
    dataset = WindowDataset(short_dataset, context=4)
    frames, _ = rollout_clips(dataset, steps=56, count=8)
    stored = np.load(short_dataset / "frames.npy")
    for clip in frames:
        first = to_uint8(clip[0]).permute(1, 2, 0).numpy()
        last = to_uint8(clip[-1]).permute(1, 2, 0).numpy()
        matches = [i for i in range(len(stored) - 59) if np.array_equal(stored[i], first) and np.array_equal(stored[i + 59], last)]
        assert any(dataset.episode_ids[i] == dataset.episode_ids[i + 59] for i in matches)


def test_rollout_clips_are_the_same_every_call_and_change_with_a_seed(short_dataset):
    dataset = WindowDataset(short_dataset, context=4)
    first, _ = rollout_clips(dataset, steps=10, count=4)
    again, _ = rollout_clips(dataset, steps=10, count=4)
    seeded, _ = rollout_clips(dataset, steps=10, count=4, seed=1)
    assert torch.equal(first, again)
    assert not torch.equal(first, seeded)


def test_rollout_clips_refuse_a_length_no_episode_can_hold(short_dataset):
    with pytest.raises(ValueError):
        rollout_clips(WindowDataset(short_dataset, context=4), steps=200, count=1)


# ---- windows of latents ----


def test_latent_windows_are_the_same_windows_as_the_frames(encoded_dataset):
    data, _, _ = encoded_dataset
    latents = LatentWindowDataset(data, "tiny_ae", context=4, in_memory=False)
    frames = WindowDataset(data, context=4, in_memory=False)
    stored = np.load(latent_paths(data, "tiny_ae")[0], mmap_mode="r")
    assert len(latents) == len(frames) and np.array_equal(latents.starts, frames.starts)
    for index in (0, len(latents) // 2, len(latents) - 1):
        item, start = latents[index], int(latents.starts[index])
        assert item["frames"].shape == (5, 4, 16, 16) and item["frames"].dtype == torch.float32
        assert np.array_equal(item["frames"].numpy(), np.array(stored[start : start + 5]))
        assert torch.equal(item["actions"], frames[index]["actions"])


def test_latent_windows_go_through_the_scale_they_are_given(encoded_dataset):
    data, _, _ = encoded_dataset
    plain = LatentWindowDataset(data, "tiny_ae", in_memory=False)
    scaled = LatentWindowDataset(data, "tiny_ae", in_memory=False, scale=lambda latents: latents * 3 + 1)
    assert torch.allclose(scaled[5]["frames"], plain[5]["frames"] * 3 + 1)
    assert plain.info["name"] == "tiny_ae" and plain.info["spread"] > 0


def test_missing_latents_say_how_to_make_them(short_dataset):
    with pytest.raises(FileNotFoundError, match="wm.data.encode_dataset"):
        LatentWindowDataset(short_dataset, "never_made")
