"""Data-collection policy: stretches of paddle-tracks-ball mixed with stretches of random actions.

A random policy loses the ball quickly and never clears bricks; a pure tracker
ties every paddle move to the ball, so a model could learn to ignore actions.
This policy alternates between the two in segments.

Plain random segments still lose the ball too often to reach broken-brick
states, so most random segments are "rescued": when the ball is about to land,
the tracker takes over until it has bounced. The rest are left alone, so the
data also contains misses caused by random play.

Even so, mixed episodes rarely clear more than 40 of the 108 bricks. So a
share of episodes are "skilled": mostly tracking, with a few random segments
that are always rescued. Those reach boards the mixed episodes never do, and
still put some random actions on them.
"""

import gymnasium as gym
import numpy as np

from wm.env import (
    BALL_HEIGHT,
    BALL_WIDTH,
    FIRE,
    LEFT,
    NOOP,
    NUM_ACTIONS,
    PADDLE_TOP,
    RIGHT,
    WALL_LEFT,
    WALL_RIGHT,
    ball_position,
    paddle_center,
)


class MixedPolicy:
    def __init__(
        self,
        rng: np.random.Generator,
        random_fraction: float = 0.65,  # share of segments; about half of all steps end up random
        segment_steps: tuple[int, int] = (8, 64),
        deadband: float = 8.0,
        max_aim_offset: float = 3.0,
        rescue_fraction: float = 0.85,
        rescue_steps: float = 7.0,
        skilled_episode_fraction: float = 0.25,  # about a third of frames, as skilled episodes run longer
        skilled_random_fraction: float = 0.15,
    ):
        self.rng = rng
        self.random_fraction = random_fraction
        self.segment_steps = segment_steps
        self.deadband = deadband
        self.max_aim_offset = max_aim_offset
        self.rescue_fraction = rescue_fraction
        self.rescue_steps = rescue_steps
        self.skilled_episode_fraction = skilled_episode_fraction
        self.skilled_random_fraction = skilled_random_fraction
        self.reset()

    def reset(self) -> None:
        """Call at the start of every episode. Also picks the kind of episode."""
        self.episode_is_skilled = self.rng.random() < self.skilled_episode_fraction
        self._steps_left = 0
        self.mode = "track"
        self._aim_offset = 0.0
        self._rescue = False
        self.last_action_was_random = False
        self._ball: tuple[int, int] | None = None
        self._previous_ball: tuple[int, int] | None = None

    def _new_segment(self) -> None:
        low, high = self.segment_steps
        self._steps_left = int(self.rng.integers(low, high + 1))
        random_fraction = self.skilled_random_fraction if self.episode_is_skilled else self.random_fraction
        rescue_fraction = 1.0 if self.episode_is_skilled else self.rescue_fraction
        self.mode = "random" if self.rng.random() < random_fraction else "track"
        # Aim slightly off-centre so rallies do not repeat the same bounce angle.
        self._aim_offset = float(self.rng.uniform(-self.max_aim_offset, self.max_aim_offset))
        self._rescue = self.rng.random() < rescue_fraction

    def act(self, env: gym.Env, raw_frame: np.ndarray) -> int:
        """Choose the action for the current state. raw_frame is the 210x160 frame."""
        if self._steps_left == 0:
            self._new_segment()
        self._steps_left -= 1
        # Tracked on every step, in both modes, so the velocity is always current.
        self._previous_ball, self._ball = self._ball, ball_position(env)

        self.last_action_was_random = self.mode == "random" and not (self._rescue and self._landing_soon())
        if self.last_action_was_random:
            return int(self.rng.integers(NUM_ACTIONS))
        return self._track(env, raw_frame)

    def _steps_to_paddle(self) -> float | None:
        """Steps until the ball reaches the paddle row, or None if it is not falling."""
        if self._ball is None or self._previous_ball is None:
            return None
        vy = self._ball[1] - self._previous_ball[1]
        if vy <= 0:
            return None
        return max((PADDLE_TOP - (self._ball[1] + BALL_HEIGHT)) / vy, 0)

    def _landing_soon(self) -> bool:
        steps = self._steps_to_paddle()
        return steps is not None and steps <= self.rescue_steps

    def _track(self, env: gym.Env, raw_frame: np.ndarray) -> int:
        if self._ball is None:
            return FIRE  # no ball in play: serve
        paddle = paddle_center(raw_frame)
        if paddle is None:
            return NOOP
        target = self._landing_x() + self._aim_offset
        if target > paddle + self.deadband:
            return RIGHT
        if target < paddle - self.deadband:
            return LEFT
        return NOOP

    def _landing_x(self) -> float:
        """Where the ball's centre will be when it reaches the paddle row.

        While the ball is falling, extend its current per-step velocity down to
        the paddle and fold the path at the side walls. Otherwise follow it.
        The paddle moves in coarse jumps, so it has to start early.
        """
        x = self._ball[0] + BALL_WIDTH / 2
        steps = self._steps_to_paddle()
        if steps is None:
            return x
        vx = self._ball[0] - self._previous_ball[0]
        span = WALL_RIGHT - WALL_LEFT
        folded = (x + vx * steps - WALL_LEFT) % (2 * span)
        return WALL_LEFT + (folded if folded <= span else 2 * span - folded)
