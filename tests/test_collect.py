"""The stored data must match what the emulator actually did."""

import json

import numpy as np

from tests.conftest import SEED, SHORT_EPISODE_FRAMES
from wm.env import NUM_ACTIONS, make_env, resize_frame


def load(path):
    return (
        np.load(path / "frames.npy"),
        np.load(path / "actions.npy"),
        np.load(path / "episode_ids.npy"),
    )


def replay_and_compare(path, max_frames_per_episode):
    """Feed the stored actions to a fresh emulator and compare every frame.

    This is the "action off by one" check: frames[i + 1] must be exactly what
    the emulator shows after taking actions[i] at frames[i].
    """
    frames, actions, episode_ids = load(path)
    env = make_env(max_frames_per_episode)
    raw, _ = env.reset(seed=SEED)
    boundaries, ended = 0, False
    for i in range(len(frames)):
        assert np.array_equal(frames[i], resize_frame(raw)), f"frame {i} differs from the emulator"
        if i + 1 == len(frames):
            break
        if episode_ids[i + 1] != episode_ids[i]:
            # frames[i] is the last frame of its episode: the emulator must have ended there.
            assert ended, f"episode id changes after frame {i} but the emulator had not ended"
            raw, _ = env.reset()
            boundaries, ended = boundaries + 1, False
        else:
            assert not ended, f"emulator ended at frame {i} but the episode id did not change"
            raw, _, terminated, truncated, _ = env.step(int(actions[i]))
            ended = terminated or truncated
    env.close()
    return boundaries


def test_actions_line_up_with_frames_across_truncations(short_dataset):
    assert replay_and_compare(short_dataset, SHORT_EPISODE_FRAMES) >= 5


def test_actions_line_up_with_frames_across_game_overs(natural_dataset):
    assert replay_and_compare(natural_dataset, None) >= 2


def test_truncated_episodes_get_their_own_id(short_dataset):
    _, _, episode_ids = load(short_dataset)
    lengths = np.bincount(episode_ids)
    # 100 steps -> 101 frames per episode (the reset frame plus one per step).
    assert set(lengths[:-1]) == {SHORT_EPISODE_FRAMES // 4 + 1}
    assert np.all(np.diff(episode_ids) >= 0) and np.all(np.diff(episode_ids) <= 1)


def test_array_shapes_types_and_meta(short_dataset):
    frames, actions, episode_ids = load(short_dataset)
    ball_xy = np.load(short_dataset / "ball_xy.npy")
    assert frames.shape == (1000, 64, 64, 3) and frames.dtype == np.uint8
    assert actions.shape == (1000,) and actions.max() < NUM_ACTIONS
    assert episode_ids.shape == (1000,) and ball_xy.shape == (1000, 2)
    meta = json.loads((short_dataset / "meta.json").read_text())
    assert meta["repeat_action_probability"] == 0
    assert meta["num_episodes"] == episode_ids[-1] + 1


def test_bricks_cleared_counts_up_within_an_episode_and_resets(natural_dataset):
    _, _, episode_ids = load(natural_dataset)
    bricks = np.load(natural_dataset / "bricks_cleared.npy")
    same_episode = np.diff(episode_ids) == 0
    steps = np.diff(bricks)
    assert np.all((steps[same_episode] == 0) | (steps[same_episode] == 1))
    assert np.all(bricks[1:][~same_episode] == 0) and bricks[0] == 0
    assert bricks.max() > 10


def test_skilled_flag_is_constant_within_an_episode(natural_dataset):
    _, _, episode_ids = load(natural_dataset)
    skilled = np.load(natural_dataset / "skilled_episode.npy")
    assert skilled.shape == episode_ids.shape and skilled.dtype == bool
    for episode in np.unique(episode_ids):
        assert len(set(skilled[episode_ids == episode])) == 1


def test_frames_are_not_all_the_same(natural_dataset):
    frames, actions, _ = load(natural_dataset)
    assert len(np.unique(frames[::50].reshape(len(frames[::50]), -1), axis=0)) > 50
    # Every action is used, and no single action dominates.
    shares = np.bincount(actions, minlength=NUM_ACTIONS) / len(actions)
    assert shares.min() > 0.05 and shares.max() < 0.7
