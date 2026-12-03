"""Ball detector against emulator ground truth, the policy's behaviour, and the frame grid."""

import cv2
import numpy as np
import pytest

from wm.checks.ball import detect_ball
from wm.env import FIRE, NUM_ACTIONS, ball_position, make_env, raw_to_small, resize_frame
from wm.tools.frame_grid import make_grid
from wm.data.policy import MixedPolicy


def load_ball_data(path):
    return np.load(path / "frames.npy"), np.load(path / "ball_xy.npy")


def test_resize_gives_64x64_rgb():
    env = make_env()
    raw, _ = env.reset(seed=0)
    env.close()
    small = resize_frame(raw)
    assert raw.shape == (210, 160, 3)
    assert small.shape == (64, 64, 3) and small.dtype == np.uint8


def test_detector_finds_the_ball_in_the_open_field(natural_dataset):
    """Between the bricks and the paddle the ball sits on black and should nearly always be found."""
    frames, ball_xy = load_ball_data(natural_dataset)
    open_field = np.nonzero((ball_xy[:, 1] >= 96) & (ball_xy[:, 1] < 184))[0]
    assert len(open_field) > 1000

    found = 0
    for i in open_field:
        detected = detect_ball(frames[i])
        if detected is None:
            continue
        # Ball centre on the raw screen is 1 px right and 2 px below its top-left corner.
        row, col = raw_to_small(ball_xy[i, 0] + 1, ball_xy[i, 1] + 2)
        assert abs(detected[0] - row) <= 1.0 and abs(detected[1] - col) <= 1.0, f"frame {i}: wrong place"
        found += 1
    assert found / len(open_field) > 0.99


def test_detector_finds_the_ball_next_to_a_side_wall(natural_dataset):
    frames, ball_xy = load_ball_data(natural_dataset)
    in_open_rows = (ball_xy[:, 1] >= 96) & (ball_xy[:, 1] < 184)
    x = ball_xy[:, 0]
    # The play area is raw x 8..151. For a few frames per bounce the ball is drawn
    # entirely inside the wall (x = 6 or 152) and cannot be seen; those are left out.
    at_wall = np.nonzero(in_open_rows & (((x >= 7) & (x < 12)) | ((x >= 146) & (x <= 151))))[0]
    assert len(at_wall) > 50
    assert all(detect_ball(frames[i]) is not None for i in at_wall)


def test_detector_ignores_bricks_paddle_and_walls():
    """A frame with a full wall of bricks and a paddle but no ball must give nothing."""
    env = make_env()
    raw, _ = env.reset(seed=0)
    for action in (2, 2, 3, 0, 3, 3, 0, 2):  # move the paddle around without serving
        assert ball_position(env) is None
        assert detect_ball(resize_frame(raw)) is None
        raw, _, _, _, _ = env.step(action)
    env.close()


def test_detector_reports_nothing_when_no_ball_is_in_play(natural_dataset):
    frames, ball_xy = load_ball_data(natural_dataset)
    no_ball = np.nonzero(ball_xy[:, 1] < 0)[0]
    assert len(no_ball) > 20
    assert all(detect_ball(frames[i]) is None for i in no_ball)


def blur(frame, rng):
    return cv2.GaussianBlur(frame, (0, 0), 0.8)


def add_noise(frame, rng):
    return np.clip(frame + rng.normal(0, 6, frame.shape), 0, 255).astype(np.uint8)


def shift_sideways(pixels):
    def shift(frame, rng):
        matrix = np.float32([[1, 0, pixels], [0, 1, 0]])
        return cv2.warpAffine(frame, matrix, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return shift


def thicken_walls(frame, rng):
    frame = frame.copy()
    frame[:, 3], frame[:, 60] = frame[:, 2], frame[:, 61]
    return frame


# name: (change to the frame, how far the ball moves sideways, share of balls that must still be found)
DEGRADATIONS = {
    "blur": (blur, 0.0, 0.88),
    "noise": (add_noise, 0.0, 0.97),
    "half_pixel_shift": (shift_sideways(0.5), 0.5, 0.95),
    "two_pixel_shift": (shift_sideways(2), 2.0, 0.98),
    "thicker_walls": (thicken_walls, 0.0, 0.95),
}


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_detector_copes_with_imperfect_frames(natural_dataset, name):
    """Generated frames are not pixel-exact. The ball must still be found, and nothing else mistaken for it."""
    degrade, moved, required = DEGRADATIONS[name]
    frames, ball_xy = load_ball_data(natural_dataset)
    x, y = ball_xy[:, 0], ball_xy[:, 1]
    open_field = np.nonzero((y >= 96) & (y < 184) & (x >= 8) & (x <= 150))[0][:1500]
    rng = np.random.default_rng(0)

    found = wrong = 0
    for i in open_field:
        detected = detect_ball(degrade(frames[i], rng))
        if detected is None:
            continue
        row, col = raw_to_small(ball_xy[i, 0] + 1, ball_xy[i, 1] + 2)
        if abs(detected[0] - row) <= 1.5 and abs(detected[1] - col - moved) <= 1.5:
            found += 1
        else:
            wrong += 1
    assert found / len(open_field) > required
    assert wrong / len(open_field) < 0.01


@pytest.mark.parametrize("name", ["blur", "noise", "half_pixel_shift"])
def test_detector_stays_quiet_on_imperfect_frames_without_a_ball(natural_dataset, name):
    degrade = DEGRADATIONS[name][0]
    frames, ball_xy = load_ball_data(natural_dataset)
    no_ball = np.nonzero(ball_xy[:, 1] < 0)[0]
    rng = np.random.default_rng(0)
    false_alarms = sum(detect_ball(degrade(frames[i], rng)) is not None for i in no_ball)
    assert false_alarms / len(no_ball) < 0.02


def test_detector_rejects_wrong_input():
    with pytest.raises(ValueError):
        detect_ball(np.zeros((210, 160, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        detect_ball(np.zeros((64, 64, 3), dtype=np.float32))


def run_policy(policy, steps):
    env = make_env()
    raw, _ = env.reset(seed=0)
    policy.reset()
    log = []
    for _ in range(steps):
        had_ball = ball_position(env) is not None
        action = policy.act(env, raw)
        log.append((action, policy.last_action_was_random, had_ball))
        raw, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raw, _ = env.reset()
            policy.reset()
    env.close()
    return log


def test_tracker_serves_when_there_is_no_ball():
    log = run_policy(MixedPolicy(np.random.default_rng(0), random_fraction=0.0), 600)
    no_ball_actions = [action for action, _, had_ball in log if not had_ball]
    assert len(no_ball_actions) > 0
    assert all(action == FIRE for action in no_ball_actions)


def test_about_half_of_steps_are_random_in_mixed_episodes():
    log = run_policy(MixedPolicy(np.random.default_rng(0), skilled_episode_fraction=0.0), 8000)
    random_share = np.mean([was_random for _, was_random, _ in log])
    assert 0.4 < random_share < 0.6
    assert {action for action, _, _ in log} == set(range(NUM_ACTIONS))


def test_skilled_episodes_are_mostly_tracking_but_not_entirely():
    log = run_policy(MixedPolicy(np.random.default_rng(0), skilled_episode_fraction=1.0), 8000)
    random_share = np.mean([was_random for _, was_random, _ in log])
    assert 0.03 < random_share < 0.25


def test_default_policy_plays_both_kinds_of_episode():
    policy = MixedPolicy(np.random.default_rng(0))
    kinds = []
    for _ in range(200):
        policy.reset()
        kinds.append(policy.episode_is_skilled)
    assert 0.15 < np.mean(kinds) < 0.35


def test_same_seed_gives_same_actions():
    first = run_policy(MixedPolicy(np.random.default_rng(7)), 500)
    second = run_policy(MixedPolicy(np.random.default_rng(7)), 500)
    assert first == second


def test_grid_layout():
    frames = np.zeros((10, 64, 64, 3), dtype=np.uint8)
    frames[3] = 255
    grid = make_grid(frames, cols=4, scale=2, pad=2)
    # 3 rows of 4 cells, each 64 * 2 px plus 2 px padding, plus the outer border.
    assert grid.shape == (3 * 130 + 2, 4 * 130 + 2, 3)
    # Frame 3 is the last cell of the first row.
    assert np.all(grid[2:130, 392:520] == 255)
    assert np.all(grid[2:130, 2:130] == 0)
