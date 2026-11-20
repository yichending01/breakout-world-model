import torch

from wm import sampler
from wm import dataset


def step(unet, frames, actions):
    next_frame = sampler.sample(unet, frames, actions)
    next_frame = dataset.to_model_range(dataset.to_uint8(next_frame))
    frames = torch.concat([frames[:, 1:, :, :, :], next_frame[:, None, :, :, :]], dim=1)
    return next_frame, frames


def rollout(unet, frames, actions):
    output = []
    for i in range(actions.shape[1] - 3):
        next_frame, frames = step(unet, frames, actions[:, i:i+4])
        output.append(next_frame)
    return torch.stack(output, dim=1)