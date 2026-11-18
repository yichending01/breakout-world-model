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


class NoiseEmbedding(nn.Module):
    def __init__(self, v_size):
        super().__init__()
        self.register_buffer("freqs", torch.randn(v_size // 2))

    def forward(self, c_noise):
        c_noise = c_noise[:, None]
        angles = c_noise * self.freqs * 2 * math.pi
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        waves = torch.cat([cos, sin], dim=1)
        return waves


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels, v_size):
        super().__init__()
        self.noise_embedding = NoiseEmbedding(v_size)
        self.action_embedding = nn.Embedding(4, v_size // 4)
        self.mlp = nn.Sequential(nn.Linear(v_size, v_size), nn.SiLU(), nn.Linear(v_size, v_size))
        self.first_conv = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.down_blocks = nn.ModuleList([
            nn.ModuleList([ResidualBlock(hidden_channels, hidden_channels, v_size) for _ in range(2)]) for _ in range(4)
        ])
        self.down_convs = nn.ModuleList([nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, stride=2) for _ in range(3)])
        self.middle_blocks = nn.ModuleList([ResidualBlock(hidden_channels, hidden_channels, v_size) for _ in range(2)])
        self.up_blocks = nn.ModuleList([
            nn.ModuleList([ResidualBlock(hidden_channels * 2, hidden_channels, v_size), ResidualBlock(hidden_channels, hidden_channels, v_size)]) for _ in range(4)
        ])
        self.up_convs = nn.ModuleList([nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1) for _ in range(3)])
        self.last_conv = nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x, c_noise, actions):
        waves = self.noise_embedding(c_noise)
        a = self.action_embedding(actions).flatten(start_dim=1)
        v = self.mlp(waves + a)

        x = self.first_conv(x)
        skips = []

        for level, level_blocks in enumerate(self.down_blocks):
            for block in level_blocks:
                x = block(x, v)
            skips.append(x)
            if level < len(self.down_convs):
                x = self.down_convs[level](x)

        for block in self.middle_blocks:
            x = block(x, v)

        for level, level_blocks in enumerate(self.up_blocks):
            x = torch.cat([x, skips.pop()], dim=1)
            for block in level_blocks:
                x = block(x, v)
            if level < len(self.up_convs):
                x = F.interpolate(x, scale_factor=2, mode="nearest")
                x = self.up_convs[level](x)

        x = self.last_conv(x)

        return x
