"""
Fixed part of the benchmark: data, preprocessing, views, time budget, evaluation.

The agent must not change this file. It only edits train.py.

    uv run prepare.py        # one-time download of CIFAR-10 (about 145 MB)
"""

import functools
import hashlib
import io
import math
import os
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

IMAGE_SIZE = 32
NUM_CLASSES = 10
NUM_VAL = 10_000          # last 10k of the CIFAR-10 training set, used to score experiments
MAX_FEATURE_DIM = 512     # the probe sees at most this many features per image
TIME_BUDGET = 300         # seconds of training per experiment
BUDGET_TOLERANCE = 1.05   # a run that trains longer than this times the budget is invalid

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
LUMA = (0.299, 0.587, 0.114)

REPORT_STEPS = 50         # fetch the losses from the GPU after this many steps
REPORT_SECONDS = 5        # or this many seconds
MAX_STEPS_AHEAD = 2       # steps the CPU may queue before the GPU has finished them

CACHE_DIR = Path(os.environ.get("JEPA_CACHE", Path.home() / ".cache" / "auto-research-jepa"))
REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
BASE_URL = f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{REVISION}/plain_text"
FILES = {
    "train": ("train-00000-of-00001.parquet", "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883"),
    "test": ("test-00000-of-00001.parquet", "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"),
}

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _download(split):
    name, sha256 = FILES[split]
    path = CACHE_DIR / name
    if not path.exists():
        print(f"downloading {name}")
        with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=120) as r:
            blob = r.read()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != sha256:
            raise RuntimeError(f"{name}: checksum mismatch, got {digest}")
        path.write_bytes(blob)
    return path


def prepare_data():
    """Download CIFAR-10 and store it as uint8 arrays: 40k train, 10k val, 10k test."""
    import pyarrow.parquet as pq
    from PIL import Image

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for split in FILES:
        table = pq.read_table(_download(split))
        images = [
            np.asarray(Image.open(io.BytesIO(row["bytes"])).convert("RGB"))
            for row in table["img"].to_pylist()
        ]
        arrays[split] = np.stack(images).transpose(0, 3, 1, 2), np.asarray(table["label"])
    x, y = arrays["train"]
    arrays["train"], arrays["val"] = (x[:-NUM_VAL], y[:-NUM_VAL]), (x[-NUM_VAL:], y[-NUM_VAL:])
    for split, (x, y) in arrays.items():
        np.savez(CACHE_DIR / f"{split}.npz", x=x, y=y)
        print(f"{split}: {x.shape[0]} images, class counts {np.bincount(y).tolist()}")


def load_split(split, device):
    path = CACHE_DIR / f"{split}.npz"
    if not path.exists():
        raise SystemExit("Data not found. Run `uv run prepare.py` first.")
    with np.load(path) as f:
        return torch.from_numpy(f["x"]).to(device), torch.from_numpy(f["y"]).to(device)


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


# ---------------------------------------------------------------------------
# What train.py gets to see
# ---------------------------------------------------------------------------


class Task:
    """
    Passed to train(task). Gives access to unlabeled training images and the clock.

        task.device       torch device to train on
        task.num_images   number of training images
        task.images(n)    n random images, normalized, no augmentation
        task.views(n, num_global, num_local)
                          two views of the same n images are at the same batch index:
                          list of num_global tensors (n, 3, 32, 32), crop area 0.3 to 1.0,
                          then num_local tensors (n, 3, 16, 16), crop area 0.05 to 0.3
        task.progress()   fraction of the time budget used, 0.0 to 1.0
        task.done()       True once the budget is used up
        task.report(encoder, loss)
                          call once per step with the loss as a tensor. The harness logs and may
                          probe (clock paused). Do not call loss.item() yourself: it makes
                          the GPU wait for the CPU.

    On a GPU the CPU may run up to two steps ahead, so that the GPU always has work queued.
    The clock is therefore exact to about two steps. The final time is measured exactly.
    """

    def __init__(self, images, device, budget, on_report=None):
        self.device = device
        self.num_images = images.size(0)
        self.steps = 0
        self._pending = []       # losses not fetched from the GPU yet
        self._last_flush = 0.0
        self._queued = deque()   # GPU markers at the end of the latest steps
        self._images = images
        self._budget = budget
        self._on_report = on_report
        self._order = torch.empty(0, dtype=torch.long, device=images.device)
        self._start = None
        self._paused = 0.0

    def _next(self, n):
        """Walk through the training set in random order, reshuffling every epoch."""
        while self._order.numel() < n:
            perm = torch.randperm(self.num_images, device=self._images.device)
            self._order = torch.cat([self._order, perm])
        idx, self._order = self._order[:n], self._order[n:]
        return self._images[idx]

    def images(self, n):
        return normalize(self._next(n))

    def views(self, n, num_global=2, num_local=0):
        x = self._next(n)
        views = [random_view(x, 32, (0.3, 1.0)) for _ in range(num_global)]
        return views + [random_view(x, 16, (0.05, 0.3)) for _ in range(num_local)]

    def start_clock(self):
        self._start = time.perf_counter()

    def elapsed(self, exact=False):
        if exact and self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - self._start - self._paused

    def progress(self):
        return min(1.0, self.elapsed() / self._budget)

    def done(self):
        return self.elapsed() >= self._budget

    def report(self, encoder, loss):
        self.steps += 1
        if self.device.type == "cuda":
            marker = torch.cuda.Event()
            marker.record()
            self._queued.append(marker)
            if len(self._queued) > MAX_STEPS_AHEAD:
                self._queued.popleft().synchronize()
        self._pending.append(loss.detach() if torch.is_tensor(loss) else torch.tensor(float(loss)))
        if self.steps % REPORT_STEPS == 0 or self.elapsed() - self._last_flush >= REPORT_SECONDS:
            self.flush(encoder)

    def flush(self, encoder):
        """Hand the losses since the last call to the harness. The clock is paused once the GPU is idle."""
        elapsed = self.elapsed(exact=True)
        begin = time.perf_counter()
        if self._pending and self._on_report:
            self._on_report(self, encoder, torch.stack(self._pending).tolist(), elapsed)
        self._pending, self._last_flush = [], elapsed
        self._paused += time.perf_counter() - begin


# ---------------------------------------------------------------------------
# Evaluation (fixed metric)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_features(encoder, x, batch_size=500):
    """Frozen features for uint8 images. The encoder must return (B, D), D <= 512."""
    out = []
    for i in range(0, x.size(0), batch_size):
        f = encoder(normalize(x[i : i + batch_size]))
        if f.ndim != 2 or f.size(1) > MAX_FEATURE_DIM:
            raise ValueError(f"features must be (B, D) with D <= {MAX_FEATURE_DIM}, got {tuple(f.shape)}")
        out.append(f.float())
    out = torch.cat(out)
    if not torch.isfinite(out).all():
        raise ValueError("features contain NaN or Inf")
    return out


def linear_probe(encoder, train, heldout):
    """
    Accuracy of a linear classifier on frozen features.

    Features are standardized with training statistics. The classifier is multinomial
    logistic regression with a fixed L2 penalty, solved with full-batch L-BFGS, so the
    probe has no learning rate, no schedule and no random seed.
    """
    was_training = encoder.training
    encoder.eval()
    try:
        ftr, fte = extract_features(encoder, train[0]), extract_features(encoder, heldout[0])
    finally:
        encoder.train(was_training)
    mu, sd = ftr.mean(0), ftr.std(0).clamp_min(1e-6)
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd

    W = torch.zeros(ftr.size(1), NUM_CLASSES, device=ftr.device, requires_grad=True)
    b = torch.zeros(NUM_CLASSES, device=ftr.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=100, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(ftr @ W + b, train[1]) + 5e-4 * W.square().sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        return ((fte @ W + b).argmax(1) == heldout[1]).float().mean().item()


if __name__ == "__main__":
    prepare_data()
    print(f"Done. Data is in {CACHE_DIR}")
