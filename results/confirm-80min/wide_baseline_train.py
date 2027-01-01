"""
Flexible part of the benchmark: model, objective, optimizer, training loop.

This is the only file the agent edits. The contract with the harness (benchmark/run.py):

    train(task) -> encoder

`encoder` is an nn.Module that maps normalized images (B, 3, 32, 32) to features (B, D)
with D <= 512. Everything else is free. See `Task` in benchmark/task.py for what `task` offers.

Baseline: LeJEPA (https://arxiv.org/abs/2511.08544) on a small ResNet. Views of the same
image are pulled towards their mean embedding, and SIGReg pushes the embeddings towards an
isotropic Gaussian, which prevents collapse without a teacher network or stop-gradient.

This version is the starting point for a Modal A10, train.py is the one for a CPU:

    uv run jepa-loop --tag gpu1 --modal --gpu A10 --max-usd 3 --experiments 0 --baseline experiment/train_a10.py

Why these settings: tools/gpu_bench.py on an A10, 2026-12-23, one seed and 300 s of training each.

    WIDTH  STEM_STRIDE  BATCH_SIZE  images/s  GPU busy  val_acc
       32            2         512     54989      100%   0.7423
       64            1         256     10006      100%   0.7870   (this file)
       64            1         512     10264      100%   0.7575

Only tried for 30 s: the settings of train.py (GPU 40% busy) and WIDTH=128 (4238 images/s).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Hyperparameters. Upper-case names can be overridden with `jepa-run --set NAME=VALUE`.
WIDTH = 64  # channels of the first stage, doubled in each of the next two
BLOCKS = 1  # residual blocks per stage
STEM_STRIDE = 1  # full resolution, 2 is about 4x cheaper
PROJ_HIDDEN = 512
PROJ_DIM = 64
BATCH_SIZE = 256  # images per step
GLOBAL_VIEWS = 2  # 32x32 crops per image
LOCAL_VIEWS = 0  # 16x16 crops per image
LAMBDA = 0.02  # weight of SIGReg against the invariance term
NUM_SLICES = 256  # random projections per SIGReg evaluation
LR = 2e-3
WEIGHT_DECAY = 5e-2
WARMUP = 0.05  # fraction of the time budget


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = None
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + (x if self.skip is None else self.skip(x)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, WIDTH, 3, STEM_STRIDE, 1, bias=False), nn.BatchNorm2d(WIDTH), nn.ReLU())
        layers, c_in = [], WIDTH
        for stage in range(3):
            c_out = WIDTH * 2**stage
            for i in range(BLOCKS):
                layers.append(Block(c_in, c_out, 2 if stage > 0 and i == 0 else 1))
                c_in = c_out
        self.layers = nn.Sequential(*layers)
        self.dim = c_in

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return self.layers(self.stem(x)).mean((2, 3))


def make_projector(dim):
    return nn.Sequential(
        nn.Linear(dim, PROJ_HIDDEN, bias=False),
        nn.BatchNorm1d(PROJ_HIDDEN),
        nn.ReLU(),
        nn.Linear(PROJ_HIDDEN, PROJ_HIDDEN, bias=False),
        nn.BatchNorm1d(PROJ_HIDDEN),
        nn.ReLU(),
        nn.Linear(PROJ_HIDDEN, PROJ_DIM),
    )


def sigreg(z, t_max=3.0, knots=17):
    """
    Distance of the embeddings z (V, B, D) from an isotropic Gaussian, per view.

    Each random 1D projection is compared with N(0, 1) through its characteristic
    function (Epps-Pulley test), integrated over t in [-t_max, t_max].
    """
    directions = F.normalize(torch.randn(z.size(-1), NUM_SLICES, device=z.device), dim=0)
    t = torch.linspace(0, t_max, knots, device=z.device)
    gauss = torch.exp(-0.5 * t**2)
    phase = (z @ directions).unsqueeze(-1) * t  # (V, B, slices, knots)
    gap = (phase.cos().mean(1) - gauss) ** 2 + phase.sin().mean(1) ** 2
    return 2 * z.size(1) * torch.trapezoid(gap * gauss, t, dim=-1).mean()


def lr_factor(progress):
    if progress < WARMUP:
        return progress / WARMUP
    return 0.5 * (1 + math.cos(math.pi * (progress - WARMUP) / (1 - WARMUP)))


def train(task):
    device = task.device
    encoder = Encoder().to(device, memory_format=torch.channels_last)
    projector = make_projector(encoder.dim).to(device)
    params = [*encoder.parameters(), *projector.parameters()]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": WEIGHT_DECAY},
            {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=LR,
        fused=device.type == "cuda",
    )

    while not task.done():
        for group in opt.param_groups:
            group["lr"] = LR * lr_factor(task.progress())

        views = task.views(BATCH_SIZE, GLOBAL_VIEWS, LOCAL_VIEWS)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            h = encoder(torch.cat(views[:GLOBAL_VIEWS]))
            if LOCAL_VIEWS:
                h = torch.cat([h, encoder(torch.cat(views[GLOBAL_VIEWS:]))])
            z = projector(h)
        z = z.float().view(len(views), BATCH_SIZE, -1)

        center = z[:GLOBAL_VIEWS].mean(0)
        invariance = (z - center).square().mean()
        loss = (1 - LAMBDA) * invariance + LAMBDA * sigreg(z)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        task.report(encoder, loss)

    return encoder


# Changed for this control by tools/confirm_winner.py
WIDTH = 128
