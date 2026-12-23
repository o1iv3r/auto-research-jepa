"""
Fixed: train one version of train.py for the time budget and score it.

    uv run jepa-run                          # train for the time budget, print val_acc
    uv run jepa-run --seed 1                 # another seed
    uv run jepa-run --target 0.60            # speedrun: also report the time to 60% val_acc
    uv run jepa-run --set LR=1e-3 --set WIDTH=64
    uv run jepa-run --split test             # final report only, never for choosing experiments
"""

import argparse
import ast
import importlib.util
import json
import math
import resource
import sys
import time
from pathlib import Path

import torch

from auto_research_jepa.benchmark.data import load_split
from auto_research_jepa.benchmark.gpu_monitor import GpuMonitor
from auto_research_jepa.benchmark.probe import linear_probe
from auto_research_jepa.benchmark.task import BUDGET_TOLERANCE, TIME_BUDGET, Task


def load_train_module(path, overrides):
    spec = importlib.util.spec_from_file_location("candidate_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for item in overrides:
        name, _, value = item.partition("=")
        if not name.isupper() or not hasattr(module, name):
            raise SystemExit(f"--set {name}: no such hyperparameter in {path}")
        setattr(module, name, ast.literal_eval(value))
    return module


def warm_up(device):
    """One tiny training step, so that loading libraries is not part of the first run's budget."""
    layer = torch.nn.Conv2d(3, 8, 3).to(device)
    opt = torch.optim.AdamW(layer.parameters())
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss = layer(torch.zeros(2, 3, 32, 32, device=device)).square().mean()
    loss.backward()
    opt.step()


class Progress:
    """Collects the losses of a run, and with a target also the probe accuracy along the way."""

    def __init__(self, probe, budget, num_probes):
        self.probe, self.budget, self.num_probes = probe, budget, num_probes   # num_probes: 0 without a target
        self.losses = []
        self.curve = []   # (seconds, accuracy)

    def on_report(self, task, encoder, new_losses, elapsed):
        for loss in new_losses:
            self.losses.append(loss)
            if not math.isfinite(loss):
                raise ValueError(f"loss is {loss} at step {len(self.losses)}")
        print(f"step {task.steps:6d}  {elapsed:6.1f}s  loss {loss:.4f}", flush=True)
        # The last probe is the final score, so it is not taken here.
        if len(self.curve) < self.num_probes - 1 and elapsed >= self.budget * (len(self.curve) + 1) / self.num_probes:
            acc = self.probe(encoder)
            self.add_probe(elapsed, acc)
            print(f"probe at {elapsed:.1f}s: {acc:.4f}", flush=True)

    def add_probe(self, seconds, acc):
        self.curve.append((round(seconds, 1), round(acc, 4)))

    def final_loss(self):
        """Average over the last 5% of the steps."""
        tail = self.losses[-max(1, len(self.losses) // 20):]
        return round(sum(tail) / len(tail), 5) if tail else None


def peak_memory_mb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 2**10)


def run(args):
    """Train and score once. Returns the result as a dict."""
    started = time.perf_counter()
    device = torch.device(args.device)
    module = load_train_module(args.train, args.overrides)
    train_set = load_split("train", device)
    heldout = load_split(args.split, device)

    def probe(encoder):
        return linear_probe(encoder, train_set, heldout)

    progress = Progress(probe, args.budget, args.probes if args.target else 0)
    warm_up(device)
    torch.manual_seed(args.seed)
    task = Task(train_set[0], device, args.budget, progress.on_report)
    task.start_clock()
    with GpuMonitor(device) as gpu:
        encoder = module.train(task)
        train_seconds = task.elapsed(exact=True)
    task.flush(encoder)
    gpu_util, gpu_power = gpu.averages()
    if train_seconds > args.budget * BUDGET_TOLERANCE + 2:
        raise SystemExit(f"invalid run: trained {train_seconds:.1f}s with a budget of {args.budget:.0f}s")

    acc = probe(encoder)
    result = {
        f"{args.split}_acc": round(acc, 4),
        "train_loss": progress.final_loss(),
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(time.perf_counter() - started, 1),
        "num_steps": task.steps,
        "encoder_params_k": round(sum(q.numel() for q in encoder.parameters()) / 1e3, 1),
        "peak_memory_mb": round(peak_memory_mb(device)),
        "gpu_util": gpu_util,
        "gpu_power": gpu_power,
        "seed": args.seed,
        "device": str(device),
    }
    if args.target:
        progress.add_probe(train_seconds, acc)
        result["seconds_to_target"] = next((t for t, a in progress.curve if a >= args.target), None)
        result["curve"] = progress.curve
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="experiment/train.py", help="path to the train.py to run")
    p.add_argument("--budget", type=float, default=TIME_BUDGET, help="training seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--target", type=float, help="probe during training and report the time to this accuracy")
    p.add_argument("--probes", type=int, default=10, help="number of probes along the way with --target")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="overrides")
    p.add_argument("--json", type=Path, help="write the result to this file")
    args = p.parse_args()

    result = run(args)
    print("---")
    for key, value in result.items():
        print(f"{key + ':':18s}{value}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
