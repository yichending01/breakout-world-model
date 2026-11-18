"""EDM diffusion (Karras et al. 2022): noise levels, preconditioning, the denoiser call and the training loss."""

import torch


P_MEAN = -0.4
P_STD = 1.2
SIGMA_MIN = 0.002
SIGMA_MAX = 20
SIGMA_DATA = 0.5


def sample_sigma(batch_size, device):
    log_sigma = torch.randn(batch_size, device=device) * P_STD + P_MEAN
    sigma = log_sigma.exp().clamp(SIGMA_MIN, SIGMA_MAX)
    return sigma


def add_noise(frames, sigma):
    static = torch.randn_like(frames)
    noisy = frames + static * sigma[:, None, None, None]
    return noisy


def coefficients(sigma):
    denom = sigma ** 2 + SIGMA_DATA ** 2
    c_in = 1 / denom.sqrt()
    c_skip = SIGMA_DATA ** 2 / denom
    c_out = sigma * SIGMA_DATA / denom.sqrt()
    c_noise = sigma.log() / 4
    c_in = c_in[:, None, None, None]
    c_skip = c_skip[:, None, None, None]
    c_out = c_out[:, None, None, None]
    return c_in, c_skip, c_out, c_noise


def denoise(unet, noisy, sigma, past_frames, actions):
    c_in, c_skip, c_out, c_noise = coefficients(sigma)
    past_frames = past_frames.flatten(start_dim=1, end_dim=2)
    scaled = torch.concat([noisy * c_in, past_frames / SIGMA_DATA], dim=1)
    unet_out = unet(scaled, c_noise, actions)
    denoised = c_skip * noisy + c_out * unet_out
    return denoised


def edm_loss(unet, frames, past_frames, actions):
    batch_size = frames.shape[0]
    sigma = sample_sigma(batch_size, frames.device)
    noisy = add_noise(frames, sigma)
    c_in, c_skip, c_out, c_noise = coefficients(sigma)
    past_frames = past_frames.flatten(start_dim=1, end_dim=2)
    scaled = torch.concat([noisy * c_in, past_frames / SIGMA_DATA], dim=1)
    unet_out = unet(scaled, c_noise, actions)
    target = (frames - c_skip * noisy) / c_out
    loss = ((unet_out - target) ** 2).mean()
    return loss
