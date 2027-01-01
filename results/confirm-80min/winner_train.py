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

All rows have three stages with one block each, see BLOCKS for what this file has now.

    WIDTH  STEM_STRIDE  BATCH_SIZE  images/s  GPU busy  val_acc
       32            2         512     54989      100%   0.7423
       64            1         256     10006      100%   0.7870   (the baseline)
       64            1         512     10264      100%   0.7575

Only tried for 30 s: the settings of train.py (GPU 40% busy) and WIDTH=128 (4238 images/s).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Hyperparameters. Upper-case names can be overridden with `jepa-run --set NAME=VALUE`.
WIDTH = 64  # channels of the stem and the first stage, doubled in each later stage
# Residual blocks per stage. Each stage after the first halves the resolution, the last one gives 512 features at 4x4.
# A block at 32x32 is the most expensive one, so only the stem and the first conv of the next stage run there.
BLOCKS = (0, 1, 2, 2)
STEM_STRIDE = 1  # full resolution, 2 is about 4x cheaper
PROJ_HIDDEN = 512
PROJ_DIM = 64
BATCH_SIZE = 128  # images per step, times GLOBAL_VIEWS = 512 crops, the same step cost as 256 x 2
GLOBAL_VIEWS = 4  # 32x32 crops per image
# Global crops are downsampled to this size for training, the probe still uses 32x32. A crop of the average area 0.65
# shows objects 1.24x too large at 32x32 but 0.93x at 24x24, close to the probe's full images, at 56% of the conv cost.
TRAIN_SIZE = 24
LOCAL_VIEWS = 0  # 16x16 crops per image
# Weight of SIGReg against the invariance term. SIGReg scales with BATCH_SIZE, so LAMBDA x BATCH_SIZE is what counts:
# 1.28 here. Halving it from 5.12 to 2.56 helped, and the loss difference between the two implies a raw SIGReg value of
# about 0.8, no more than what 128 samples of a perfect Gaussian give (about 1.05), so there was no sign of collapse yet.
LAMBDA = 0.01
NUM_SLICES = 256  # random projections per SIGReg evaluation
LR = 2e-3  # AdamW: stem, norms, biases and the last projector layer
MUON_LR = 2e-2  # Muon: all other conv and linear weights. Its updates have singular values near 1, so not comparable to LR
MUON_MOMENTUM = 0.95
MUON_ITERS = 5  # Newton-Schulz iterations
WEIGHT_DECAY = 5e-2
WARMUP = 0.05  # fraction of the training time
# After training, the encoder's BatchNorm statistics are re-estimated on unaugmented 32x32 images, which is what the
# probe uses. Training sees jittered 24x24 crops, with other color statistics and more zero-padded border positions.
CALIBRATION = 0.01  # fraction of the time budget reserved for this, the learning rate reaches zero before it
CALIBRATION_BATCHES = 40
CALIBRATION_BATCH_SIZE = 500


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        # Downsampling blocks stride and widen in the second conv, so the first one still sees the full resolution.
        # With c_out = 2 * c_in this costs the same FLOPs as doing both in the first conv, with half the weights.
        self.conv1 = nn.Conv2d(c_in, c_in, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.conv2 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = None
        if stride != 1 or c_in != c_out:
            # Average pooling before the 1x1 conv (ResNet-D): with a stride it would ignore 3 of 4 positions and alias.
            pool = nn.AvgPool2d(stride) if stride != 1 else nn.Identity()
            self.skip = nn.Sequential(pool, nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        # GELU instead of ReLU, here, in the stem and in the projector: smooth, and units with negative input keep a gradient.
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + (x if self.skip is None else self.skip(x)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, WIDTH, 3, STEM_STRIDE, 1, bias=False), nn.BatchNorm2d(WIDTH), nn.GELU())
        layers, c_in = [], WIDTH
        for stage, blocks in enumerate(BLOCKS):
            c_out = WIDTH * 2**stage
            for i in range(blocks):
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
        nn.GELU(),
        nn.Linear(PROJ_HIDDEN, PROJ_HIDDEN, bias=False),
        nn.BatchNorm1d(PROJ_HIDDEN),
        nn.GELU(),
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


def orthogonalize(m):
    """Push all singular values of the matrix m towards 1 with Newton-Schulz iterations (Muon's coefficients)."""
    x = (m / (m.norm() + 1e-7)).bfloat16()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    for _ in range(MUON_ITERS):
        gram = x @ x.T
        gram_x = gram @ x
        x = 3.4445 * x - 4.7750 * gram_x + 2.0315 * (gram @ gram_x)
    return (x.T if tall else x).float()


class Muon:
    """
    SGD with Nesterov momentum whose updates are orthogonalized per weight matrix
    (https://kellerjordan.github.io/posts/muon/). Conv kernels count as (c_out, c_in * k * k) matrices.
    """

    def __init__(self, params, lr, weight_decay):
        self.param_groups = [{"params": params, "lr": lr, "weight_decay": weight_decay}]
        self.momentum = [torch.zeros_like(p.flatten(1)) for p in params]

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        for p, buf in zip(group["params"], self.momentum):
            grad = p.grad.flatten(1)
            buf.mul_(MUON_MOMENTUM).add_(grad)
            update = orthogonalize(grad + MUON_MOMENTUM * buf)
            scale = max(1, update.size(0) / update.size(1)) ** 0.5
            p.mul_(1 - group["lr"] * group["weight_decay"])
            p.add_(update.reshape(p.shape), alpha=-group["lr"] * scale)


def lr_factor(progress):
    if progress < WARMUP:
        return progress / WARMUP
    return 0.5 * (1 + math.cos(math.pi * (progress - WARMUP) / (1 - WARMUP)))


@torch.no_grad()
def calibrate_batchnorm(encoder, task):
    """Replace the running statistics of BatchNorm by their average over batches of unaugmented images."""
    norms = [m for m in encoder.modules() if isinstance(m, nn.BatchNorm2d)]
    encoder.train()
    for i in range(CALIBRATION_BATCHES):
        if task.done():
            break
        for m in norms:
            m.momentum = 1 / (i + 1)  # cumulative average, the first batch overwrites the old statistics
        encoder(task.images(CALIBRATION_BATCH_SIZE))  # no autocast, like the probe


def train(task):
    device = task.device
    encoder = Encoder().to(device, memory_format=torch.channels_last)
    projector = make_projector(encoder.dim).to(device)
    hidden = [p for p in encoder.layers.parameters() if p.ndim > 1]
    hidden += [p for p in projector[:-1].parameters() if p.ndim > 1]
    hidden_ids = {id(p) for p in hidden}
    params = [p for p in [*encoder.parameters(), *projector.parameters()] if id(p) not in hidden_ids]
    muon = Muon(hidden, MUON_LR, WEIGHT_DECAY)
    adamw = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": WEIGHT_DECAY},
            {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=LR,
        fused=device.type == "cuda",
    )

    while (progress := task.progress() / (1 - CALIBRATION)) < 1:
        factor = lr_factor(progress)
        for group in adamw.param_groups:
            group["lr"] = LR * factor
        muon.param_groups[0]["lr"] = MUON_LR * factor

        views = task.views(BATCH_SIZE, GLOBAL_VIEWS, LOCAL_VIEWS)
        x = torch.cat(views[:GLOBAL_VIEWS])
        if TRAIN_SIZE != x.size(-1):
            x = F.interpolate(x, size=(TRAIN_SIZE, TRAIN_SIZE), mode="bilinear", align_corners=False, antialias=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            h = encoder(x)
            if LOCAL_VIEWS:
                h = torch.cat([h, encoder(torch.cat(views[GLOBAL_VIEWS:]))])
            z = projector(h)
        z = z.float().view(len(views), BATCH_SIZE, -1)

        center = z[:GLOBAL_VIEWS].mean(0)
        invariance = (z - center).square().mean()
        loss = (1 - LAMBDA) * invariance + LAMBDA * sigreg(z)

        encoder.zero_grad(set_to_none=True)
        projector.zero_grad(set_to_none=True)
        loss.backward()
        adamw.step()
        muon.step()
        task.report(encoder, loss)

    calibrate_batchnorm(encoder, task)
    return encoder
