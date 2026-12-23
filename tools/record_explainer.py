"""
Record the training runs shown in docs/index.html.

    uv run tools/record_explainer.py --out docs/recording.js

Trains the baseline train.py twice, as it is and with LAMBDA=0 (no SIGReg). At fixed times it
stops the clock and stores where 480 validation images sit in feature space, their nearest
neighbours, the probe accuracy and the spread of the projector output.

Labels are used only for this display and for the probe, never for training. The 2D positions are
a linear discriminant projection fitted on the training images at each snapshot, rotated and
scaled to line up with the following snapshot.
"""

import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from auto_research_jepa.benchmark.data import load_split
from auto_research_jepa.benchmark.probe import extract_features, linear_probe
from auto_research_jepa.benchmark.run import load_train_module, warm_up
from auto_research_jepa.benchmark.task import TIME_BUDGET, Task
from auto_research_jepa.paths import EXPERIMENT

TIMES = [0, 3, 6, 10, 15, 20, 30, 40, 50, 65, 80, 100, 120, 150, 180, 210, 240, 270]  # and the end
PER_CLASS, COLUMNS, NEIGHBOURS = 48, 24, 5


class RecordingTask(Task):
    """Looks at every step, where the normal task reports only every few seconds."""

    def report(self, encoder, loss):
        self.steps += 1
        elapsed, begin = self.elapsed(), time.perf_counter()
        self._on_report(self, encoder, loss.item(), elapsed)
        self._paused += time.perf_counter() - begin


def discriminant_2d(train, labels, shown):
    """Project onto the two directions that separate the class means best."""
    mu, sd = train.mean(0), train.std(0).clamp_min(1e-6)
    train, shown = ((train - mu) / sd).double(), ((shown - mu) / sd).double()
    means = torch.stack([train[labels == c].mean(0) for c in range(10)])
    within = (train - means[labels]).T @ (train - means[labels]) / len(train)
    within += 1e-2 * torch.eye(within.size(0), dtype=within.dtype)
    values, vectors = torch.linalg.eigh(within)
    whiten = vectors @ torch.diag(values.rsqrt()) @ vectors.T
    _, _, axes = torch.linalg.svd(means @ whiten, full_matrices=False)
    return shown @ whiten @ axes[:2].T


def align(points, target):
    """Rotate or mirror points onto target. The scale stays, so growing separation stays visible."""
    points = points - points.mean(0)
    u, _, vt = torch.linalg.svd(points.T @ (target - target.mean(0)))
    return points @ u @ vt


def record(overrides, train_set, val_set, shown, budget):
    module = load_train_module(EXPERIMENT / "train.py", overrides)
    make_projector, projectors, snapshots = module.make_projector, [], []
    module.make_projector = lambda dim: projectors.append(make_projector(dim)) or projectors[-1]

    def snapshot(encoder, seconds, step, loss):
        encoder.eval()
        train_features = extract_features(encoder, train_set[0])
        features = extract_features(encoder, val_set[0][shown])
        projectors[0].eval()
        with torch.no_grad():
            z = projectors[0](features)
        projectors[0].train()
        encoder.train()
        acc = linear_probe(encoder, train_set, val_set)
        unit = torch.nn.functional.normalize(
            (features - train_features.mean(0)) / train_features.std(0).clamp_min(1e-6), dim=1
        )
        near = (unit @ unit.T - 2 * torch.eye(len(shown))).topk(NEIGHBOURS).indices
        snapshots.append(
            {
                "t": round(seconds, 1),
                "step": step,
                "loss": loss,
                "acc": round(acc, 4),
                "spread": float(f"{z.std(0).mean().item():.3g}"),
                "xy": discriminant_2d(train_features, train_set[1], features),
                "near": near.tolist(),
            }
        )
        print(overrides, {k: v for k, v in snapshots[-1].items() if k not in ("xy", "near")}, flush=True)

    def on_report(task, encoder, loss, elapsed):
        # The first call comes after step 1, close enough to an untrained network.
        if len(snapshots) < len(times) and elapsed >= times[len(snapshots)]:
            snapshot(encoder, elapsed, task.steps, round(loss, 4))

    times = [t for t in TIMES if t < budget]
    warm_up(torch.device("cpu"))
    torch.manual_seed(0)
    task = RecordingTask(train_set[0], torch.device("cpu"), budget, on_report)
    task.start_clock()
    encoder = module.train(task)
    snapshot(encoder, task.elapsed(), task.steps, snapshots[-1]["loss"])

    for i in range(len(snapshots) - 2, -1, -1):
        snapshots[i]["xy"] = align(snapshots[i]["xy"], snapshots[i + 1]["xy"])
    for s in snapshots:
        s["xy"] = [round(v, 2) for v in (s["xy"] - s["xy"].mean(0)).flatten().tolist()]
        s["near"] = [j for row in s["near"] for j in row]
    return snapshots


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=TIME_BUDGET)
    args = p.parse_args()

    cpu = torch.device("cpu")
    train_set, val_set = load_split("train", cpu), load_split("val", cpu)
    shown = torch.cat([(val_set[1] == c).nonzero()[:PER_CLASS, 0] for c in range(10)])
    shown = shown[torch.randperm(len(shown), generator=torch.Generator().manual_seed(0))]

    images = val_set[0][shown].permute(0, 2, 3, 1).numpy()
    rows = [np.concatenate(images[i : i + COLUMNS], 1) for i in range(0, len(images), COLUMNS)]
    jpeg = io.BytesIO()
    Image.fromarray(np.concatenate(rows)).save(jpeg, "JPEG", quality=88)

    # A script instead of JSON, so that the page also works when opened straight from disk.
    args.out.write_text(
        "window.RECORDING = "
        + json.dumps(
            {
                "columns": COLUMNS,
                "neighbours": NEIGHBOURS,
                "labels": val_set[1][shown].tolist(),
                "sigreg": record([], train_set, val_set, shown, args.budget),
                "none": record(["LAMBDA=0.0"], train_set, val_set, shown, args.budget),
                "sprite": "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode(),
            },
            separators=(",", ":"),
        )
        + ";\n"
    )


if __name__ == "__main__":
    main()
