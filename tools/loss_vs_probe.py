"""
Does the training loss predict probe accuracy here? Trains a grid of configurations and
prints Spearman correlations, overall and within groups that share the same objective.

    uv run tools/loss_vs_probe.py --out runs/loss_vs_probe.tsv --jobs 4

With --jobs N on CPU every run gets one thread, so scores differ from normal runs.
"""

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from auto_research_jepa.paths import EXPERIMENT, ROOT

GRID = {"LAMBDA": [0.005, 0.02, 0.08, 0.3], "LR": [2e-4, 2e-3], "WIDTH": [16, 32]}


def spearman(a, b):
    rank = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def run(config, budget, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        command = [
            sys.executable,
            "-m",
            "auto_research_jepa.benchmark.run",
            "--train",
            str(EXPERIMENT / "train.py"),
            "--budget",
            str(budget),
            "--json",
            str(out),
        ]
        for name, value in config.items():
            command += ["--set", f"{name}={value}"]
        env = dict(os.environ, OMP_NUM_THREADS="1") if jobs > 1 else None
        done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"{config} failed:\n{done.stderr[-2000:]}")
        result = json.loads(out.read_text())
    row = {**config, "train_loss": result["train_loss"], "val_acc": result["val_acc"]}
    print(row, flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=100)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()

    configs = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda c: run(c, args.budget, args.jobs), configs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    acc = np.array([r["val_acc"] for r in rows])
    loss = np.array([r["train_loss"] for r in rows])
    lam = np.array([r["LAMBDA"] for r in rows])
    # The sign is flipped so that +1 means "lower loss, higher accuracy".
    print(f"all runs, raw loss:             {-spearman(loss, acc):+.2f}")
    print(f"all runs, loss / lambda^0.4:    {-spearman(loss / lam**0.4, acc):+.2f}   (scaling from the LeJEPA paper)")
    for value in GRID["LAMBDA"]:
        same = lam == value
        print(f"lambda = {value:<6} ({same.sum()} runs):     {-spearman(loss[same], acc[same]):+.2f}")


if __name__ == "__main__":
    main()
