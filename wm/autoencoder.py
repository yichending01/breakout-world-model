import torch.nn as nn
import torch.nn.functional as F

BALL_WEIGHT = 20


class Autoencoder(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels):
        super().__init__()
        self.encconv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.encconv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, stride=2)
        self.encconv3 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, stride=2)
        self.encconv4 = nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1)
        self.decconv1 = nn.Conv2d(out_channels, hidden_channels, kernel_size=3, padding=1)
        self.decconv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.decconv3 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.decconv4 = nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1)

    def encode(self, x):
        x = self.encconv1(x)
        x = F.silu(x)
        x = self.encconv2(x)
        x = F.silu(x)
        x = self.encconv3(x)
        x = F.silu(x)
        x = self.encconv4(x)
        return x

    def decode(self, x):
        x = self.decconv1(x)
        x = F.silu(x)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.decconv2(x)
        x = F.silu(x)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.decconv3(x)
        x = F.silu(x)
        x = self.decconv4(x)
        return x


def autoencoder_loss(ae, frames, ball_mask):
    latents = ae.encode(frames)
    decoded = ae.decode(latents)
    return (((frames - decoded) ** 2) * (ball_mask * BALL_WEIGHT + 1 - ball_mask)).mean()