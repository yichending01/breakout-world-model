"""U-Net denoiser: noisy image and noise-level number in, image out."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, v_size):
        super().__init__()
        self.norm1 = nn.GroupNorm(in_channels // 32, in_channels, affine=False)
        self.scale_shift1 = nn.Linear(v_size, in_channels * 2)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(out_channels // 32, out_channels, affine=False)
        self.scale_shift2 = nn.Linear(v_size, out_channels * 2)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, v):
        h = self._residual_half(x, v, self.norm1, self.scale_shift1, self.conv1)
        h = self._residual_half(h, v, self.norm2, self.scale_shift2, self.conv2)
        x = self.shortcut(x)
        return x + h

    def _residual_half(self, x, v, norm, linear, conv):
        h = norm(x)
        scale_shift = linear(v)
        scale, shift = scale_shift.chunk(2, dim=1)
        scale = scale[:, :, None, None]
        shift = shift[:, :, None, None]
        h = h * (1 + scale) + shift
        h = F.silu(h)
        h = conv(h)
        return h
