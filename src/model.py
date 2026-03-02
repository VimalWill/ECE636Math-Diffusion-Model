import math
import torch
from torch import nn


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal positional embedding for timestep t."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1)
    )
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)


class ConvBlock(nn.Module):
    """Conv2d + condition injection (additive bias) + ReLU."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.conv(x) + self.cond_proj(cond).view(cond.shape[0], -1, 1, 1)
        return self.act(x)


class DiffusionModel(nn.Module):
    """
    Small UNet denoiser: ε_θ(x_t, t, y).

    Inputs:
        x  : (B, 1, 28, 28)  noisy image
        t  : (B,)             integer timestep in [0, T)
        y  : (B,)             digit label 0-9, or 10 for null (unconditional)
    Output:
        ε̂  : (B, 1, 28, 28)  predicted noise
    """

    def __init__(self, num_classes: int = 10, cond_dim: int = 128):
        super().__init__()
        self.cond_dim = cond_dim

        # --- conditioning ---
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.ReLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        # 10 digit classes + 1 null label (index 10)
        self.label_emb = nn.Embedding(num_classes + 1, cond_dim)

        ch = [32, 64, 128]

        # --- encoder ---
        self.enc1 = ConvBlock(1, ch[0], cond_dim)                          # 28x28
        self.down1 = nn.Conv2d(ch[0], ch[0], 3, stride=2, padding=1)      # 14x14
        self.enc2 = ConvBlock(ch[0], ch[1], cond_dim)                      # 14x14
        self.down2 = nn.Conv2d(ch[1], ch[1], 3, stride=2, padding=1)      # 7x7
        self.enc3 = ConvBlock(ch[1], ch[2], cond_dim)                      # 7x7

        # --- decoder ---
        self.up2 = nn.ConvTranspose2d(ch[2], ch[1], 2, stride=2)          # 14x14
        self.dec2 = ConvBlock(ch[1] * 2, ch[1], cond_dim)                 # 14x14 (with skip)
        self.up1 = nn.ConvTranspose2d(ch[1], ch[0], 2, stride=2)          # 28x28
        self.dec1 = ConvBlock(ch[0] * 2, ch[0], cond_dim)                 # 28x28 (with skip)

        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Build condition vector: time embedding + label embedding
        t_emb = sinusoidal_embedding(t, self.cond_dim)
        cond = self.time_mlp(t_emb) + self.label_emb(y)  # (B, cond_dim)

        # Encoder
        e1 = self.enc1(x, cond)                          # (B, 32, 28, 28)
        e2 = self.enc2(self.down1(e1), cond)              # (B, 64, 14, 14)
        e3 = self.enc3(self.down2(e2), cond)              # (B, 128, 7, 7)

        # Decoder with skip connections
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1), cond)   # (B, 64, 14, 14)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), cond)   # (B, 32, 28, 28)

        return self.out(d1)                               # (B, 1, 28, 28)
