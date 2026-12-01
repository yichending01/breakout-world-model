import torch

from wm import sampler
from wm import dataset


def rounding_8_bit(frame):
    return dataset.to_model_range(dataset.to_uint8(frame))


def nothing(frame):
    return frame


def step(unet, frames, actions, tidy=rounding_8_bit):
    next_frame = sampler.sample(unet, frames, actions)
    next_frame = tidy(next_frame)
    frames = torch.concat([frames[:, 1:, :, :, :], next_frame[:, None, :, :, :]], dim=1)
    return next_frame, frames


def rollout(unet, frames, actions, tidy=rounding_8_bit):
    output = []
    for i in range(actions.shape[1] - 3):
        next_frame, frames = step(unet, frames, actions[:, i:i+4], tidy)
        output.append(next_frame)
    return torch.stack(output, dim=1)