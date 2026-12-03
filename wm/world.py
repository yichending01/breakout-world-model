"""One way to load and run a trained world model, whether it works on frames or on latents.

    model, checkpoint = load_world_model("checkpoints/latent_v1/latest.pt", device)
    frames = model.rollout(start_frames, actions)          # frames in, frames out, for both kinds
    frame = model.sample(past_frames, actions)

Every check (action swap, serve test, ball survival, drift, the GIF) hands the model 64×64×3
frames in [-1, 1] and gets frames back. For a model of frames that is wm.sampler and
wm.rollout called directly. For a model of latents, this module does the conversions around
the same two calls:

    frames  ->  autoencoder.encode  ->  wm.latent.scale  ->  [ sampler / rollout on latents ]
            ->  wm.latent.unscale  ->  autoencoder.decode  ->  frames

Feedback: what is done to a generated frame before it becomes history for the next one.

                        tidied                                    straight
    model of frames     rounded to 8-bit (rollout.rounding_8_bit)  fed back untouched (rollout.nothing)
    model of latents    decoded, rounded to 8-bit, encoded again   fed back untouched

"Tidied" puts the history back onto something that came from a real 8-bit frame, which is
what the model saw in training. The default is what each kind normally does: tidied for a
model of frames, straight for a model of latents. Checks run with a non-default feedback
add it to the names of the files they write (see suffix).

The functions sample() and rollout() at the bottom take either a WorldModel or a bare U-Net
of frames, so code and tests written for the frame model keep working.
"""

from pathlib import Path

import torch

from wm import rollout as rollout_loop
from wm import sampler
from wm.train import load_checkpoint

FEEDBACKS = ("tidied", "straight")
CHUNK = 256  # frames or latents put through the autoencoder at once


class WorldModel:
    """A U-Net with everything needed to run it on frames. autoencoder and spread are None for a model of frames."""

    def __init__(self, unet, autoencoder=None, spread: float | None = None, feedback: str | None = None):
        self.unet = unet
        self.autoencoder = autoencoder
        self.spread = spread
        self.latent = autoencoder is not None
        self.default_feedback = "straight" if self.latent else "tidied"
        self.feedback = feedback or self.default_feedback
        if self.feedback not in FEEDBACKS:
            raise ValueError(f"feedback must be one of {FEEDBACKS}, got {feedback!r}")
        if self.latent:
            from wm import latent  # the latent scale: scale(latents, spread) and unscale(latents, spread)

            self._scale, self._unscale = latent.scale, latent.unscale

    # ---- frames <-> what the U-Net works on ----

    @torch.no_grad()
    def to_model(self, frames: torch.Tensor) -> torch.Tensor:
        """Frames (..., 3, 64, 64) in [-1, 1] -> what the U-Net works on: the same frames, or scaled latents (..., 4, 16, 16)."""
        if not self.latent:
            return frames
        flat = frames.reshape(-1, *frames.shape[-3:])
        latents = torch.cat([self.autoencoder.encode(chunk) for chunk in flat.split(CHUNK)])
        return self._scale(latents, self.spread).reshape(*frames.shape[:-3], *latents.shape[-3:])

    @torch.no_grad()
    def to_frames(self, values: torch.Tensor) -> torch.Tensor:
        """What the U-Net works on -> frames (..., 3, 64, 64). Decoded frames are not clamped; to_uint8 does that."""
        if not self.latent:
            return values
        flat = self._unscale(values.reshape(-1, *values.shape[-3:]).float(), self.spread)
        frames = torch.cat([self.autoencoder.decode(chunk) for chunk in flat.split(CHUNK)])
        return frames.reshape(*values.shape[:-3], *frames.shape[-3:])

    # ---- feedback ----

    def round_trip(self, latents: torch.Tensor) -> torch.Tensor:
        """Tidying for latents: decode to a frame, round it to 8-bit, and encode it again."""
        return self.to_model(rollout_loop.rounding_8_bit(self.to_frames(latents)))

    @property
    def tidy(self):
        """The function handed to wm.rollout as `tidy`."""
        if self.feedback == "straight":
            return rollout_loop.nothing
        return self.round_trip if self.latent else rollout_loop.rounding_8_bit

    @property
    def suffix(self) -> str:
        """Added to output file names when the feedback is not this kind of model's default."""
        return "" if self.feedback == self.default_feedback else f"_{self.feedback}"

    # ---- running it ----

    @torch.no_grad()
    def sample(self, past_frames: torch.Tensor, actions: torch.Tensor, rounds: int = sampler.ROUNDS) -> torch.Tensor:
        """The next frame (B, 3, 64, 64) after 4 past frames (B, 4, 3, 64, 64). No feedback is involved in one frame."""
        return self.to_frames(sampler.sample(self.unet, self.to_model(past_frames), actions, rounds))

    @torch.no_grad()
    def rollout(self, frames: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Generated frames (B, N, 3, 64, 64) from 4 start frames (B, 4, 3, 64, 64) and actions (B, N + 3)."""
        return self.to_frames(rollout_loop.rollout(self.unet, self.to_model(frames), actions, self.tidy))

    @torch.no_grad()
    def start(self, frames: torch.Tensor) -> torch.Tensor:
        """Turn 4 start frames into the window that step() carries along (frames, or latents)."""
        return self.to_model(frames)

    @torch.no_grad()
    def step(self, window: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One generated frame (B, 3, 64, 64) and the window to pass to the next call."""
        value, window = rollout_loop.step(self.unet, window, actions, self.tidy)
        return self.to_frames(value), window


def load_world_model(path: str | Path, device: str = "cpu", weights: str = "average", feedback: str | None = None) -> tuple[WorldModel, dict]:
    """Load a checkpoint made by wm.train, of frames or of latents. Returns the model and the checkpoint dict.

    A model of latents also loads its autoencoder, frozen and in eval mode: from inside the file
    if it is one made by wm.tools.export_weights, and otherwise from the path the checkpoint names.
    """
    unet, checkpoint = load_checkpoint(path, device, weights)
    info = checkpoint.get("latents")
    if not info:
        return WorldModel(unet, feedback=feedback), checkpoint
    from wm.train_autoencoder import build_autoencoder, load_autoencoder  # here, not at the top: the checks import this module and that one imports them

    if "autoencoder" in checkpoint:
        autoencoder = build_autoencoder(checkpoint["autoencoder_settings"]).to(device)
        autoencoder.load_state_dict(checkpoint["autoencoder"])
        autoencoder.eval()
    else:
        autoencoder, _ = load_autoencoder(info["autoencoder"], device)
    return WorldModel(unet, autoencoder.requires_grad_(False), info["spread"], feedback), checkpoint


def sample(model, past_frames: torch.Tensor, actions: torch.Tensor, rounds: int = sampler.ROUNDS) -> torch.Tensor:
    """model.sample for a WorldModel; wm.sampler.sample for a bare U-Net of frames."""
    if isinstance(model, WorldModel):
        return model.sample(past_frames, actions, rounds)
    return sampler.sample(model, past_frames, actions, rounds)


def rollout(model, frames: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """model.rollout for a WorldModel; wm.rollout.rollout for a bare U-Net of frames."""
    if isinstance(model, WorldModel):
        return model.rollout(frames, actions)
    return rollout_loop.rollout(model, frames, actions)
