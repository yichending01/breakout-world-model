import torch

from wm import sampler
from wm import dataset


def rollout(unet, frames, actions):
    output = []
    for i in range(actions.shape[1] - 3):
        next_frame = sampler.sample(unet, frames, actions[:, i:i+4])
        next_frame = dataset.to_model_range(dataset.to_uint8(next_frame))
        output.append(next_frame)
        frames = torch.concat([frames[:, 1:, :, :, :], next_frame[:, None, :, :, :]], dim=1)
    return torch.stack(output, dim=1)