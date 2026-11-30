"""The autoencoder must turn a 64×64×3 frame into a 16×16×4 latent and back, and train every weight."""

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


def reconstruction_loss(autoencoder: Autoencoder, frames: torch.Tensor) -> torch.Tensor:
    """The one place these tests call the loss. If the way it is called changes, change it here."""
    return autoencoder_loss(autoencoder, frames)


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
