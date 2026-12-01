"""The rollout loop must feed the model its own frames, with each action lined up to the frame it produces.

Shapes: start frames (B, 4, 3, 64, 64), actions (B, N + 3), output (B, N, 3, 64, 64).
The first 3 actions are history (they produced start frames 1 to 3). The action at
position i + 3 is the one that produces generated frame i.
"""

import pytest
import torch

from wm import rollout, sampler
from wm.dataset import to_model_range, to_uint8
from wm.unet import UNet

BATCH = 2
STEPS = 5


def start_frames(batch: int = BATCH, seed: int = 1) -> torch.Tensor:
    """Four frames per sample that look like dataset frames: in [-1, 1] and on the 256 pixel levels."""
    g = torch.Generator().manual_seed(seed)
    return to_model_range(torch.randint(0, 256, (batch, 4, 3, 64, 64), generator=g, dtype=torch.uint8))


def action_sequence(batch: int = BATCH, steps: int = STEPS, seed: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 4, (batch, steps + 3), generator=g)


def small_unet() -> UNet:
    torch.manual_seed(0)
    return UNet(15, 3, 64, 256)


# One flat value per step: all different after clamping, none on a pixel level, two outside [-1, 1].
RAW_VALUES = [-0.8983, 1.4017, -0.2983, -1.7, 0.3017]


def raw_frame(step: int, batch: int = BATCH) -> torch.Tensor:
    """What the stand-in sampler returns at `step`."""
    return torch.full((batch, 3, 64, 64), RAW_VALUES[step])


class RecordingSampler:
    """Stands in for sampler.sample: records the window it is given and returns raw_frame(step)."""

    def __init__(self):
        self.frames: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []

    def __call__(self, unet, past_frames, actions, rounds=sampler.ROUNDS):
        step = len(self.frames)
        self.frames.append(past_frames.clone())
        self.actions.append(actions.clone())
        return raw_frame(step, past_frames.shape[0])


@pytest.fixture
def recorded(monkeypatch):
    """Run one rollout with the stand-in sampler. Returns (recorder, start frames, actions, output)."""
    recorder = RecordingSampler()
    monkeypatch.setattr(sampler, "sample", recorder)
    frames, actions = start_frames(), action_sequence()
    output = rollout.rollout(None, frames, actions)
    return recorder, frames, actions, output


def fed_back(step: int) -> torch.Tensor:
    """raw_frame(step) after the clamp to [-1, 1] and the snap to 8-bit pixel levels."""
    return to_model_range(to_uint8(raw_frame(step)))


# ---- shapes and counts ----


@pytest.mark.parametrize("steps", [1, 5])
def test_n_plus_3_actions_give_n_frames(monkeypatch, steps):
    recorder = RecordingSampler()
    monkeypatch.setattr(sampler, "sample", recorder)
    output = rollout.rollout(None, start_frames(), action_sequence(steps=steps))
    assert len(recorder.frames) == steps
    assert output.shape == (BATCH, steps, 3, 64, 64)


def test_the_step_count_comes_from_the_actions_not_the_batch(monkeypatch):
    # len(actions) is the batch size. A batch of 8 with 5 + 3 actions must still give 5 steps.
    recorder = RecordingSampler()
    monkeypatch.setattr(sampler, "sample", recorder)
    output = rollout.rollout(None, start_frames(batch=8), action_sequence(batch=8))
    assert output.shape == (8, STEPS, 3, 64, 64)


def test_every_step_gets_a_window_of_4_frames_and_4_actions(recorded):
    recorder, _, _, _ = recorded
    for frames, actions in zip(recorder.frames, recorder.actions):
        assert frames.shape == (BATCH, 4, 3, 64, 64)
        assert actions.shape == (BATCH, 4)


# ---- action alignment ----


def test_step_i_uses_actions_i_to_i_plus_3(recorded):
    recorder, _, actions, _ = recorded
    for i, seen in enumerate(recorder.actions):
        assert torch.equal(seen, actions[:, i : i + 4])


def test_the_newest_action_in_each_window_is_the_one_for_the_frame_being_made(recorded):
    # Position 3 of the window is what the U-Net treats as "the action that produces the next frame".
    recorder, _, actions, _ = recorded
    for i, seen in enumerate(recorder.actions):
        assert torch.equal(seen[:, 3], actions[:, i + 3])


# ---- the frame window ----


def test_the_first_step_sees_the_four_start_frames(recorded):
    recorder, frames, _, _ = recorded
    assert torch.equal(recorder.frames[0], frames)


def test_generated_frames_are_fed_back_and_the_oldest_frame_drops_out(recorded):
    # Step i must see frames i to i + 3 of the sequence [4 start frames, generated 0, generated 1, ...].
    recorder, frames, _, _ = recorded
    sequence = [frames[:, k] for k in range(4)] + [fed_back(step) for step in range(STEPS)]
    for i, window in enumerate(recorder.frames):
        for position in range(4):
            assert torch.equal(window[:, position], sequence[i + position]), f"step {i}, position {position}"


def test_by_step_4_the_window_holds_only_generated_frames(recorded):
    recorder, frames, _, _ = recorded
    window = recorder.frames[4]
    for k in range(4):
        assert not torch.equal(window[:, k], frames[:, k])
    assert torch.equal(window[:, 0], fed_back(0))


# ---- clamp and 8-bit ----


def test_fed_back_frames_are_clamped_and_on_the_pixel_levels(recorded):
    # Real context frames are always inside [-1, 1] and on the 256 levels; generated context should be too.
    recorder, _, _, _ = recorded
    generated = recorder.frames[-1]  # the last window holds only generated frames
    assert generated.min() >= -1.0 and generated.max() <= 1.0
    assert torch.equal(generated, to_model_range(to_uint8(generated)))
    assert fed_back(1).max() == 1.0 and fed_back(3).min() == -1.0  # the stand-in really does overshoot both ways


def test_the_output_is_exactly_what_was_fed_back(recorded):
    # What you see in a GIF is what the model conditioned on.
    _, _, _, output = recorded
    for step in range(STEPS):
        assert torch.equal(output[:, step], fed_back(step))


# ---- the caller's tensors ----


def test_rollout_leaves_the_start_frames_and_actions_alone(recorded):
    _, frames, actions, _ = recorded
    assert torch.equal(frames, start_frames())
    assert torch.equal(actions, action_sequence())


# ---- step: one frame at a time ----


def test_step_returns_the_next_frame_and_the_window_that_follows(monkeypatch):
    monkeypatch.setattr(sampler, "sample", RecordingSampler())
    frames = start_frames()
    next_frame, window = rollout.step(None, frames, action_sequence()[:, :4])
    assert next_frame.shape == (BATCH, 3, 64, 64)
    assert window.shape == (BATCH, 4, 3, 64, 64)
    assert torch.equal(window[:, :3], frames[:, 1:])  # the oldest frame is dropped, the rest move up
    assert torch.equal(window[:, 3], next_frame)  # and the new frame is the newest


def test_step_gives_the_sampler_exactly_the_window_and_actions_it_was_given(monkeypatch):
    recorder = RecordingSampler()
    monkeypatch.setattr(sampler, "sample", recorder)
    frames, actions = start_frames(), action_sequence()[:, 2:6]
    rollout.step(None, frames, actions)
    assert len(recorder.frames) == 1
    assert torch.equal(recorder.frames[0], frames) and torch.equal(recorder.actions[0], actions)


def test_step_returns_a_frame_that_is_clamped_and_on_the_pixel_levels(monkeypatch):
    recorder = RecordingSampler()
    recorder.frames.append(start_frames())  # skip to the stand-in's step 1, which overshoots to 1.4
    recorder.actions.append(action_sequence()[:, :4])
    monkeypatch.setattr(sampler, "sample", recorder)
    next_frame, _ = rollout.step(None, start_frames(), action_sequence()[:, :4])
    assert torch.equal(next_frame, fed_back(1))
    assert next_frame.max() == 1.0


def test_step_leaves_the_callers_window_alone(monkeypatch):
    monkeypatch.setattr(sampler, "sample", RecordingSampler())
    frames = start_frames()
    rollout.step(None, frames, action_sequence()[:, :4])
    assert torch.equal(frames, start_frames())


def test_a_rollout_is_the_same_as_calling_step_in_a_loop(unet):
    # What the playable demo does: keep the window and the last 4 actions, and call step once per frame.
    actions = action_sequence(batch=1, steps=3)
    torch.manual_seed(1)
    whole = rollout.rollout(unet, start_frames(batch=1), actions)
    torch.manual_seed(1)
    window, by_hand = start_frames(batch=1), []
    for i in range(3):
        frame, window = rollout.step(unet, window, actions[:, i : i + 4])
        by_hand.append(frame)
    assert torch.equal(whole, torch.stack(by_hand, dim=1))


# ---- with the real sampler and U-Net ----


@pytest.fixture(scope="module")
def unet() -> UNet:
    return small_unet()


def run_real(unet: UNet, actions: torch.Tensor, seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    return rollout.rollout(unet, start_frames(batch=1), actions)


def test_real_rollout_returns_frames_without_gradients(unet):
    output = run_real(unet, action_sequence(batch=1, steps=3))
    assert output.shape == (1, 3, 3, 64, 64)
    assert not output.requires_grad
    assert output.min() >= -1.0 and output.max() <= 1.0


def test_same_seed_same_rollout(unet):
    actions = action_sequence(batch=1, steps=3)
    assert torch.equal(run_real(unet, actions), run_real(unet, actions))


def test_an_action_changes_the_frame_it_produces_and_nothing_earlier(unet):
    # The alignment check end to end: with the same static, changing the last action changes
    # only the last frame, and changing the first new action (position 3) changes frame 0.
    actions = action_sequence(batch=1, steps=3)
    base = run_real(unet, actions)

    last_changed = actions.clone()
    last_changed[0, -1] = (last_changed[0, -1] + 1) % 4
    other = run_real(unet, last_changed)
    assert torch.equal(other[:, :-1], base[:, :-1])
    assert not torch.equal(other[:, -1], base[:, -1])

    first_changed = actions.clone()
    first_changed[0, 3] = (first_changed[0, 3] + 1) % 4
    assert not torch.equal(run_real(unet, first_changed)[:, 0], base[:, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rollout_runs_on_the_gpu():
    output = rollout.rollout(small_unet().cuda(), start_frames().cuda(), action_sequence().cuda())
    assert output.device.type == "cuda" and output.shape == (BATCH, STEPS, 3, 64, 64)


# ---- tidy: what is done to a generated frame before it becomes history ----


def test_step_with_no_tidying_feeds_back_exactly_what_the_sampler_made(monkeypatch):
    recorder = RecordingSampler()
    recorder.frames.append(start_frames())  # skip to the stand-in's step 1, which overshoots to 1.4
    recorder.actions.append(action_sequence()[:, :4])
    monkeypatch.setattr(sampler, "sample", recorder)
    next_frame, window = rollout.step(None, start_frames(), action_sequence()[:, :4], tidy=rollout.nothing)
    assert torch.equal(next_frame, raw_frame(1))  # not clamped, not rounded
    assert torch.equal(window[:, 3], raw_frame(1))


def test_step_uses_whatever_tidying_it_is_given(monkeypatch):
    monkeypatch.setattr(sampler, "sample", RecordingSampler())
    seen = []

    def halve(frame):
        seen.append(frame.clone())
        return frame / 2

    next_frame, window = rollout.step(None, start_frames(), action_sequence()[:, :4], tidy=halve)
    assert len(seen) == 1 and torch.equal(seen[0], raw_frame(0))  # called once, with the sampler's frame
    assert torch.equal(next_frame, raw_frame(0) / 2)  # its result is what comes back
    assert torch.equal(window[:, 3], raw_frame(0) / 2)  # and what becomes history


def test_rollout_passes_the_tidying_on_to_every_step(monkeypatch):
    recorder = RecordingSampler()
    monkeypatch.setattr(sampler, "sample", recorder)
    output = rollout.rollout(None, start_frames(), action_sequence(), tidy=rollout.nothing)
    for step in range(STEPS):
        assert torch.equal(output[:, step], raw_frame(step))  # nothing was clamped or rounded
    # Step 1 overshot to 1.4; with no tidying that is what the next step saw as its newest frame.
    assert torch.equal(recorder.frames[2][:, 3], raw_frame(1))


def test_rollout_still_rounds_to_8_bit_when_no_tidying_is_named(monkeypatch):
    monkeypatch.setattr(sampler, "sample", RecordingSampler())
    output = rollout.rollout(None, start_frames(), action_sequence())
    for step in range(STEPS):
        assert torch.equal(output[:, step], fed_back(step))


def test_a_latent_rollout_keeps_the_latent_shape_and_is_not_clamped():
    # Stage 2: 4 past latents of 16×16×4, a U-Net of 20 channels in and 4 out, and no tidying.
    torch.manual_seed(0)
    unet = UNet(20, 4, 64, 256)
    g = torch.Generator().manual_seed(5)
    history = torch.randn(BATCH, 4, 4, 16, 16, generator=g) * 0.5
    output = rollout.rollout(unet, history, action_sequence(), tidy=rollout.nothing)
    assert output.shape == (BATCH, STEPS, 4, 16, 16)
    # The 8-bit round trip would leave every value on one of 256 levels; untouched latents are not.
    assert not torch.equal(output, to_model_range(to_uint8(output)))
