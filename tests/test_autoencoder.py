"""The autoencoder must turn a 64×64×3 frame into a 16×16×4 latent and back, and train every weight."""

import inspect

import pytest
import torch
from torch import nn

from wm.autoencoder import Autoencoder, autoencoder_loss

FRAME_CHANNELS = 3
FRAME_SIZE = 64
LATENT_CHANNELS = 4  # settled in the plan: 64×64×3 to 16×16×4
LATENT_SIZE = 16
HIDDEN_CHANNELS = 64  # the working width; any value should pass these tests


def make_autoencoder() -> Autoencoder:
    """The one place these tests build the model. If the constructor's arguments change, change them here."""
    torch.manual_seed(0)
    return Autoencoder(FRAME_CHANNELS, LATENT_CHANNELS, HIDDEN_CHANNELS)


def random_frames(batch: int = 2, seed: int = 1) -> torch.Tensor:
    """Frames in the model's range, [-1, 1]."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, FRAME_CHANNELS, FRAME_SIZE, FRAME_SIZE, generator=g) * 2 - 1


def random_latents(batch: int = 2, seed: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE, generator=g)


def test_it_is_a_module_with_weights():
    # Without nn.Module there is nothing to hand an optimizer, move to the GPU or save.
    autoencoder = make_autoencoder()
    assert isinstance(autoencoder, nn.Module)
    assert sum(p.numel() for p in autoencoder.parameters()) > 0


def test_encode_gives_a_16_by_16_latent_with_4_channels():
    latents = make_autoencoder().encode(random_frames())
    assert latents.shape == (2, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)


def test_decode_gives_a_64_by_64_frame():
    frames = make_autoencoder().decode(random_latents())
    assert frames.shape == (2, FRAME_CHANNELS, FRAME_SIZE, FRAME_SIZE)


def test_round_trip_keeps_the_frame_shape():
    autoencoder = make_autoencoder()
    frames = random_frames()
    assert autoencoder.decode(autoencoder.encode(frames)).shape == frames.shape


def test_reconstruction_error_reaches_every_weight():
    autoencoder = make_autoencoder()
    frames = random_frames()
    rebuilt = autoencoder.decode(autoencoder.encode(frames))
    ((rebuilt - frames) ** 2).mean().backward()
    for name, weight in autoencoder.named_parameters():
        assert weight.grad is not None, f"{name} got no gradient"
        assert weight.grad.abs().sum() > 0, f"{name} got a gradient of zero"


def test_saved_weights_give_the_same_latents():
    # What a checkpoint relies on: a second model loaded with the first one's weights encodes identically.
    first = make_autoencoder()
    torch.manual_seed(5)
    second = Autoencoder(FRAME_CHANNELS, LATENT_CHANNELS, HIDDEN_CHANNELS)
    second.load_state_dict(first.state_dict())
    frames = random_frames()
    assert torch.equal(first.encode(frames), second.encode(frames))


# ---- reconstruction loss ----


# The loss may take a third argument: a ball mask, (B, 1, 64, 64), 1 on the pixels the ball covers.
TAKES_BALL = len(inspect.signature(autoencoder_loss).parameters) >= 3
needs_ball = pytest.mark.skipif(not TAKES_BALL, reason="autoencoder_loss does not take a ball mask yet")


def no_ball(frames: torch.Tensor) -> torch.Tensor:
    return torch.zeros(frames.shape[0], 1, FRAME_SIZE, FRAME_SIZE)


def reconstruction_loss(autoencoder: Autoencoder, frames: torch.Tensor, ball: torch.Tensor | None = None) -> torch.Tensor:
    """The one place these tests call the loss. If the way it is called changes, change it here.

    With no mask given, a loss that takes one gets an empty mask: no ball in any frame.
    """
    if not TAKES_BALL:
        return autoencoder_loss(autoencoder, frames)
    return autoencoder_loss(autoencoder, frames, no_ball(frames) if ball is None else ball)


class OffBy(Autoencoder):
    """A stand-in whose rebuilt frame is the input plus a fixed offset, so the size of the error is known."""

    def __init__(self, offset: float):
        super().__init__(FRAME_CHANNELS, LATENT_CHANNELS, HIDDEN_CHANNELS)
        self.offset = offset

    def encode(self, x):
        return x

    def decode(self, x):
        return x + self.offset


def test_loss_is_one_number():
    loss = reconstruction_loss(make_autoencoder(), random_frames())
    assert loss.shape == ()


def test_loss_is_zero_for_a_perfect_rebuild():
    assert reconstruction_loss(OffBy(0.0), random_frames()).item() == 0


def test_loss_grows_with_the_error_whichever_way_it_points():
    frames = random_frames()
    small = reconstruction_loss(OffBy(0.1), frames).item()
    large = reconstruction_loss(OffBy(0.5), frames).item()
    assert 0 < small < large
    # Too bright and too dark by the same amount are equally wrong: signed errors must not cancel.
    assert reconstruction_loss(OffBy(-0.5), frames).item() == large


def test_loss_reaches_every_weight():
    autoencoder = make_autoencoder()
    reconstruction_loss(autoencoder, random_frames()).backward()
    for name, weight in autoencoder.named_parameters():
        assert weight.grad is not None, f"{name} got no gradient"
        assert weight.grad.abs().sum() > 0, f"{name} got a gradient of zero"


def test_a_few_updates_lower_the_loss_and_keep_frames_in_range():
    autoencoder = make_autoencoder()
    frames = random_frames()
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=1e-3)
    first = reconstruction_loss(autoencoder, frames).item()
    for _ in range(30):
        loss = reconstruction_loss(autoencoder, frames)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert 0 <= loss.item() < first
    # A loss that rewards overshooting sends the rebuilt frames far outside [-1, 1].
    assert autoencoder.decode(autoencoder.encode(frames)).abs().max() < 3


# ---- reconstruction loss with the ball weighted (these run once the loss takes a ball mask) ----


class WrongAt(Autoencoder):
    """A stand-in whose rebuilt frame is wrong by 0.5 exactly where `where` is 1, and perfect elsewhere."""

    def __init__(self, where: torch.Tensor):
        super().__init__(FRAME_CHANNELS, LATENT_CHANNELS, HIDDEN_CHANNELS)
        self.where = where  # (B, 1, 64, 64)

    def encode(self, x):
        return x

    def decode(self, x):
        return x + 0.5 * self.where


def spot(batch: int, frame: int, row: int, col: int) -> torch.Tensor:
    """A (batch, 1, 64, 64) map that is 1 on a 2x1 patch of one frame, the size of a small ball, and 0 elsewhere."""
    marks = torch.zeros(batch, 1, FRAME_SIZE, FRAME_SIZE)
    marks[frame, 0, row : row + 2, col] = 1.0
    return marks


@needs_ball
def test_with_no_ball_the_loss_is_the_plain_mean_squared_error():
    frames = random_frames()
    assert reconstruction_loss(OffBy(0.5), frames, no_ball(frames)).item() == pytest.approx(0.25)


@needs_ball
def test_the_same_mistake_costs_more_on_the_ball_than_off_it():
    frames = random_frames()
    ball = spot(2, frame=0, row=40, col=20)
    elsewhere = spot(2, frame=0, row=10, col=50)
    on_the_ball = reconstruction_loss(WrongAt(ball), frames, ball).item()
    off_the_ball = reconstruction_loss(WrongAt(elsewhere), frames, ball).item()
    assert on_the_ball > off_the_ball > 0


@needs_ball
def test_a_mistake_off_the_ball_costs_what_it_did_without_a_ball():
    frames = random_frames()
    elsewhere = spot(2, frame=0, row=10, col=50)
    with_ball = reconstruction_loss(WrongAt(elsewhere), frames, spot(2, frame=0, row=40, col=20)).item()
    without = reconstruction_loss(WrongAt(elsewhere), frames, no_ball(frames)).item()
    # Equal if the loss divides by the number of values; a little smaller if it divides by the total weight.
    assert 0 < with_ball <= without * (1 + 1e-6)


@needs_ball
def test_the_ball_weight_covers_all_three_colours():
    frames = random_frames()
    ball = spot(2, frame=0, row=40, col=20)

    class WrongInOneColour(WrongAt):
        def __init__(self, where, colour):
            super().__init__(where)
            self.colour = colour

        def decode(self, x):
            out = x.clone()
            out[:, self.colour : self.colour + 1] += 0.5 * self.where
            return out

    costs = [reconstruction_loss(WrongInOneColour(ball, colour), frames, ball).item() for colour in range(3)]
    plain = reconstruction_loss(WrongInOneColour(ball, 0), frames, no_ball(frames)).item()
    assert costs[0] == pytest.approx(costs[1]) == pytest.approx(costs[2])
    assert costs[0] > plain


@needs_ball
def test_each_frame_uses_its_own_ball():
    # Frame 0 has a ball at (40, 20); frame 1 has none. A mistake at (40, 20) in frame 1 is not on any ball.
    frames = random_frames()
    ball = spot(2, frame=0, row=40, col=20)
    in_frame_0 = reconstruction_loss(WrongAt(spot(2, frame=0, row=40, col=20)), frames, ball).item()
    in_frame_1 = reconstruction_loss(WrongAt(spot(2, frame=1, row=40, col=20)), frames, ball).item()
    assert in_frame_0 > in_frame_1 > 0
