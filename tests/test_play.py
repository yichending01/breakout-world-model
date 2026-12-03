"""The playable demo must keep the right window of frames and actions, and map keys to the right action."""

import os

import numpy as np
import pytest
import torch

from wm import play, sampler
from wm.checks.ball import detect_ball
from wm.dataset import to_model_range
from wm.env import FIRE, LEFT, NOOP, RIGHT
from wm.play import AutoPlayer, Game, action_from_keys, opening_frames, play_without_window


class RecordingSampler:
    """Stands in for sampler.sample: records what it is given and returns a flat frame that counts the calls."""

    def __init__(self):
        self.frames: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []

    def __call__(self, unet, past_frames, actions, rounds=sampler.ROUNDS):
        self.frames.append(past_frames.clone())
        self.actions.append(actions.clone())
        level = 10 * len(self.frames)  # 10, 20, 30, ... on the 0-255 scale
        return to_model_range(torch.full((1, 3, 64, 64), level, dtype=torch.uint8))


@pytest.fixture(scope="module")
def start() -> np.ndarray:
    return opening_frames()


@pytest.fixture
def recorder(monkeypatch) -> RecordingSampler:
    fake = RecordingSampler()
    monkeypatch.setattr(sampler, "sample", fake)
    return fake


# ---- keys ----


@pytest.mark.parametrize(
    "left, right, fire, expected",
    [
        (False, False, False, NOOP),
        (True, False, False, LEFT),
        (False, True, False, RIGHT),
        (True, True, False, NOOP),  # both directions cancel
        (False, False, True, FIRE),
        (True, False, True, FIRE),  # fire wins, so a serve is never swallowed by a held arrow
    ],
)
def test_keys_become_one_of_the_four_actions(left, right, fire, expected):
    assert action_from_keys(left, right, fire) == expected


# ---- the opening screen ----


def test_opening_frames_are_four_real_frames_with_no_ball(start):
    assert start.shape == (4, 64, 64, 3) and start.dtype == np.uint8
    assert all(detect_ball(frame) is None for frame in start)
    assert start.any()  # walls, bricks and score are there


# ---- the game state ----


def test_a_new_game_shows_the_newest_start_frame(start, recorder):
    game = Game(None, start, "cpu")
    assert np.array_equal(game.image(), start[-1])
    assert game.steps == 0 and len(recorder.frames) == 0


def test_the_first_step_gives_the_model_the_start_frames_and_a_history_of_doing_nothing(start, recorder):
    game = Game(None, start, "cpu")
    game.step(RIGHT)
    assert recorder.frames[0].shape == (1, 4, 3, 64, 64)
    assert torch.equal(recorder.frames[0][0], to_model_range(torch.from_numpy(start).permute(0, 3, 1, 2)))
    assert recorder.actions[0].tolist() == [[NOOP, NOOP, NOOP, RIGHT]]  # the newest action is the key just pressed


def test_actions_slide_through_the_window_newest_last(start, recorder):
    game = Game(None, start, "cpu")
    for action in (RIGHT, RIGHT, FIRE, LEFT, NOOP):
        game.step(action)
    assert [a.tolist()[0] for a in recorder.actions] == [
        [NOOP, NOOP, NOOP, RIGHT],
        [NOOP, NOOP, RIGHT, RIGHT],
        [NOOP, RIGHT, RIGHT, FIRE],
        [RIGHT, RIGHT, FIRE, LEFT],
        [RIGHT, FIRE, LEFT, NOOP],
    ]


def test_generated_frames_are_shown_and_fed_back(start, recorder):
    game = Game(None, start, "cpu")
    first = game.step(NOOP)
    second = game.step(NOOP)
    assert first.shape == (64, 64, 3) and first.dtype == np.uint8
    assert (first == 10).all() and (second == 20).all()
    # On the third step the window is start frames 2 and 3, then the two generated frames.
    game.step(NOOP)
    window = recorder.frames[2][0]
    assert torch.equal(window[:2], to_model_range(torch.from_numpy(start[2:]).permute(0, 3, 1, 2)))
    assert torch.equal(window[2], to_model_range(torch.full((3, 64, 64), 10, dtype=torch.uint8)))
    assert torch.equal(window[3], to_model_range(torch.full((3, 64, 64), 20, dtype=torch.uint8)))
    assert game.steps == 3


def test_reset_goes_back_to_the_opening_screen_and_forgets_the_actions(start, recorder):
    game = Game(None, start, "cpu")
    for action in (LEFT, FIRE, LEFT):
        game.step(action)
    frame = game.reset()
    assert np.array_equal(frame, start[-1]) and game.steps == 0
    game.step(RIGHT)
    assert recorder.actions[-1].tolist() == [[NOOP, NOOP, NOOP, RIGHT]]
    assert torch.equal(recorder.frames[-1][0], to_model_range(torch.from_numpy(start).permute(0, 3, 1, 2)))


# ---- the window, without a screen ----


def test_the_window_loop_plays_the_asked_number_of_steps(start, recorder, monkeypatch):
    monkeypatch.setitem(os.environ, "SDL_VIDEODRIVER", "dummy")  # no real window
    shown = play.run(Game(None, start, "cpu"), steps_per_second=1000, scale=2, max_steps=4)
    assert len(shown) == 5  # the opening frame, then one per step
    assert np.array_equal(shown[0], start[-1])
    assert [int(frame[0, 0, 0]) for frame in shown[1:]] == [10, 20, 30, 40]
    assert all(a.tolist()[0][-1] == NOOP for a in recorder.actions)  # no keys held


# ---- the scripted player ----

BALL = (180, 65, 65)
PADDLE = (164, 59, 59)


def frame_with(ball: tuple[int, int] | None, paddle_left: int) -> np.ndarray:
    """A black frame with a 7-wide paddle starting at `paddle_left` and a one-pixel ball at (row, col)."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[58, paddle_left : paddle_left + 7] = PADDLE
    if ball is not None:
        frame[ball] = BALL
    return frame


def test_auto_player_fires_only_after_three_frames_with_no_ball():
    player = AutoPlayer()
    empty = frame_with(None, 30)
    assert [player.act(empty) for _ in range(4)] == [NOOP, NOOP, FIRE, FIRE]


def test_auto_player_moves_towards_a_rising_ball_and_rests_when_under_it():
    player = AutoPlayer()
    assert player.act(frame_with((40, 50), 20)) == RIGHT  # paddle centre 23, ball at 50
    player.reset()
    assert player.act(frame_with((40, 8), 30)) == LEFT
    player.reset()
    assert player.act(frame_with((40, 34), 30)) == NOOP  # paddle centre 33: within the deadband


def test_auto_player_aims_where_a_falling_ball_will_land():
    # The ball is at column 20 moving 3 down and 3 right a step; it reaches the paddle row 6 steps later at column 38.
    player = AutoPlayer()
    player.act(frame_with((36, 17), 17))
    assert player.act(frame_with((39, 20), 17)) == RIGHT  # the paddle, centred on 20, is under the ball now but not where it will land


def test_auto_player_folds_the_path_at_a_wall():
    # Heading for column 66, past the right wall at 60: it comes back to 54.
    player = AutoPlayer()
    assert player._landing_column((39.0, 48.0), (36.0, 45.0)) == pytest.approx(54.0)
    assert player._landing_column((39.0, 48.0), None) == 48.0
    assert player._landing_column((36.0, 48.0), (39.0, 45.0)) == 48.0  # rising: just follow it


def test_auto_player_starts_counting_again_after_a_reset():
    player = AutoPlayer()
    for _ in range(3):
        player.act(frame_with(None, 30))
    player.reset()
    assert player.act(frame_with(None, 30)) == NOOP


def test_playing_without_a_window_returns_the_opening_frame_and_one_frame_per_step(start, recorder):
    shown = play_without_window(Game(None, start, "cpu"), AutoPlayer(), steps=4)
    assert len(shown) == 5 and np.array_equal(shown[0], start[-1])
    # The opening screen and the stand-in's flat frames have no ball, so the player waits two frames and then fires.
    assert [a.tolist()[0][-1] for a in recorder.actions] == [NOOP, NOOP, FIRE, FIRE]


def test_the_window_loop_can_be_driven_by_the_scripted_player(start, recorder, monkeypatch):
    monkeypatch.setitem(os.environ, "SDL_VIDEODRIVER", "dummy")
    play.run(Game(None, start, "cpu"), steps_per_second=1000, scale=2, max_steps=3, player=AutoPlayer())
    assert [a.tolist()[0][-1] for a in recorder.actions] == [NOOP, NOOP, FIRE]
