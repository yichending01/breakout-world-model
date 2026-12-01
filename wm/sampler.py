"""EDM Euler sampler: noise level constructor and sample function."""

import torch

from wm import edm

SAMPLER_SIGMA_MAX = 5
SAMPLER_SIGMA_MIN = 0.002
RHO = 7
ROUNDS = 3


def noise_levels(rounds=ROUNDS):
    levels = []
    for i in range(rounds):
        levels.append((SAMPLER_SIGMA_MAX ** (1 / RHO) + (i / (rounds - 1)) * (SAMPLER_SIGMA_MIN ** (1 / RHO) - SAMPLER_SIGMA_MAX ** (1 / RHO))) ** RHO)
    levels.append(0)
    return levels


@torch.no_grad()
def sample(unet, past_frames, actions, rounds=ROUNDS):
    levels = noise_levels(rounds)
    noisy = torch.randn(past_frames.shape[0], past_frames.shape[2], past_frames.shape[3], past_frames.shape[4], device=past_frames.device) * levels[0]
    for i in range(rounds):
        sigma = torch.full((past_frames.shape[0],), levels[i], device=past_frames.device)
        denoised = edm.denoise(unet, noisy, sigma, past_frames, actions)
        keep = levels[i + 1] / levels[i]
        noisy = keep * noisy + (1 - keep) * denoised
    return noisy