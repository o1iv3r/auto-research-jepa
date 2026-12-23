"""
Fixed part of the benchmark: run one experiment and score it.

    uv run run.py                          # train for the time budget, print val_acc
    uv run run.py --seed 1                 # another seed
    uv run run.py --target 0.60            # speedrun: also report the time to 60% val_acc
    uv run run.py --set LR=1e-3 --set WIDTH=64
    uv run run.py --split test             # final report only, never for choosing experiments
"""

import argparse
import ast
import importlib.util
import json
import math
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

import prepare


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


class GpuMonitor:
    """
    Samples the GPU twice a second while training, with nvidia-smi in its own process.

    Utilization is the share of time in which the GPU did anything at all, so a tiny model can
    show 90%. Power as a share of the limit says more about how much of the GPU was used.
    """

    def __init__(self, device):
        self.enabled = device.type == "cuda" and shutil.which("nvidia-smi") is not None

    def __enter__(self):
        if self.enabled:
            self.out = tempfile.TemporaryFile("w+")
            self.process = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,power.limit",
                 "--format=csv,noheader,nounits", "--loop-ms=500", "--id=0"],
                stdout=self.out, stderr=subprocess.DEVNULL,
            )
        return self

    def __exit__(self, *_):
        if self.enabled:
            self.process.terminate()
            self.process.wait()

    def averages(self):
        """(utilization, power) in percent, None where the GPU does not report it."""
        if not self.enabled:
            return None, None
        self.out.seek(0)
        return summarize_gpu(self.out.read())


def summarize_gpu(text):
    used, power = [], []
    for line in text.splitlines():
        try:
            fields = [float(v) for v in line.split(",")]
        except ValueError:   # "[N/A]", or a line cut off at the end
            continue
        if len(fields) == 3:
            used.append(fields[0])
            power.append(100 * fields[1] / fields[2])
    if not used:
        return None, None
    return round(sum(used) / len(used), 1), round(sum(power) / len(power), 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="train.py", help="path to the train.py to run")
    p.add_argument("--budget", type=float, default=prepare.TIME_BUDGET, help="training seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--target", type=float, help="probe during training and report the time to this accuracy")
    p.add_argument("--probes", type=int, default=10, help="number of probes along the way with --target")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="overrides")
    p.add_argument("--json", type=Path, help="write the result to this file")
    args = p.parse_args()

    started = time.perf_counter()
    device = torch.device(args.device)
    module = load_train_module(args.train, args.overrides)
    train_set = prepare.load_split("train", device)
    heldout = prepare.load_split(args.split, device)

    curve, losses = [], []

    def on_report(task, encoder, new_losses, elapsed):
        for loss in new_losses:
            losses.append(loss)
            if not math.isfinite(loss):
                raise ValueError(f"loss is {loss} at step {len(losses)}")
        print(f"step {task.steps:6d}  {elapsed:6.1f}s  loss {loss:.4f}", flush=True)
        if args.target and len(curve) < args.probes - 1 and elapsed >= args.budget * (len(curve) + 1) / args.probes:
            acc = prepare.linear_probe(encoder, train_set, heldout)
            curve.append((round(elapsed, 1), round(acc, 4)))
            print(f"probe at {elapsed:.1f}s: {acc:.4f}", flush=True)

    warm_up(device)
    torch.manual_seed(args.seed)
    task = prepare.Task(train_set[0], device, args.budget, on_report)
    task.start_clock()
    with GpuMonitor(device) as gpu:
        encoder = module.train(task)
        train_seconds = task.elapsed(exact=True)
    task.flush(encoder)
    gpu_util, gpu_power = gpu.averages()
    if train_seconds > args.budget * prepare.BUDGET_TOLERANCE + 2:
        raise SystemExit(f"invalid run: trained {train_seconds:.1f}s with a budget of {args.budget:.0f}s")

    acc = prepare.linear_probe(encoder, train_set, heldout)
    tail = losses[-max(1, len(losses) // 20):]
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
    else:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = rss / (2**20 if sys.platform == "darwin" else 2**10)
    result = {
        f"{args.split}_acc": round(acc, 4),
        "train_loss": round(sum(tail) / len(tail), 5) if tail else None,
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(time.perf_counter() - started, 1),
        "num_steps": task.steps,
        "encoder_params_k": round(sum(q.numel() for q in encoder.parameters()) / 1e3, 1),
        "peak_memory_mb": round(peak_mb),
        "gpu_util": gpu_util,
        "gpu_power": gpu_power,
        "seed": args.seed,
        "device": str(device),
    }
    if args.target:
        curve.append((round(train_seconds, 1), round(acc, 4)))
        result["seconds_to_target"] = next((t for t, a in curve if a >= args.target), None)
        result["curve"] = curve
    print("---")
    for key, value in result.items():
        print(f"{key + ':':18s}{value}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
