"""Fixed: how images are normalized and how random views of them are drawn."""

import functools
import math

import torch
import torch.nn.functional as F

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
LUMA = (0.299, 0.587, 0.114)


@functools.lru_cache
def per_channel(values, device):
    """Cached, because copying even three numbers to the GPU makes the CPU wait for it."""
    return torch.tensor(values, device=device).view(1, 3, 1, 1)


def normalize(x):
    """uint8 images to normalized floats. This is all the preprocessing the probe uses."""
    return (x.float() / 255 - per_channel(MEAN, x.device)) / per_channel(STD, x.device)


def random_view(x, size, scale):
    """
    One random view per image: resized crop, flip, color jitter, grayscale.
    x: uint8 (B, 3, 32, 32). size: output resolution. scale: (min, max) crop area.
    """
    B, device = x.size(0), x.device
    x = x.float() / 255

    # Resized crop and horizontal flip in one affine resampling step.
    area = torch.empty(B, device=device).uniform_(*scale)
    log_ratio = torch.empty(B, device=device).uniform_(math.log(3 / 4), math.log(4 / 3))
    w = (area * log_ratio.exp()).sqrt().clamp(max=1)
    h = (area / log_ratio.exp()).sqrt().clamp(max=1)
    cx = (torch.rand(B, device=device) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=device) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(B, device=device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 2] = w * flip, cx
    theta[:, 1, 1], theta[:, 1, 2] = h, cy
    grid = F.affine_grid(theta, (B, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # Brightness, contrast, saturation (p=0.8) and grayscale (p=0.2).
    def factor(strength):
        f = torch.empty(B, 1, 1, 1, device=device).uniform_(1 - strength, 1 + strength)
        return torch.where(jitter, f, torch.ones_like(f))

    jitter = torch.rand(B, 1, 1, 1, device=device) < 0.8
    luma = per_channel(LUMA, device)
    x = (x * factor(0.4)).clamp(0, 1)
    mean = (x * luma).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    x = (mean + (x - mean) * factor(0.4)).clamp(0, 1)
    gray = (x * luma).sum(1, keepdim=True)
    saturation = factor(0.2)
    saturation = torch.where(
        torch.rand(B, 1, 1, 1, device=device) < 0.2, torch.zeros_like(saturation), saturation
    )
    x = (gray + (x - gray) * saturation).clamp(0, 1)

    return (x - per_channel(MEAN, device)) / per_channel(STD, device)
