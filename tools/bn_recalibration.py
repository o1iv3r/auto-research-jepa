"""
Why does recalibrating BatchNorm after training help (gpu1/exp_013)?

    uv run tools/bn_recalibration.py --max-usd 2                 # 5 seeds at each training size on an A10
    uv run tools/bn_recalibration.py --local --budget 10 --seeds 1    # quick check of this file, no Modal

Trains the current best version at 24x24 and at 32x32. Each trained encoder is then probed several times with
the same weights and only different BatchNorm statistics, so the noise between training runs cancels:

    running      as training left them
    views_train  averaged over augmented views at the training size: removes only the lag of the running average
    views_32     augmented views at 32x32, the size the probe uses
    clean_train  unaugmented images at the training size
    clean_32     unaugmented images at 32x32, what the best version does

This uses validation labels inside the run, which a candidate of the loop may not do. It is a study, not a candidate.
"""

import argparse
import contextlib
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from auto_research_jepa.paths import ROOT

OUT = ROOT / "results" / "bn_recalibration.json"
CONDITIONS = ("running", "views_train", "views_32", "clean_train", "clean_32")
MARK = "BN_STUDY "

# Appended to train.py, where it replaces the function that train() calls at the end.
STUDY = """

def calibrate_batchnorm(encoder, task):
    import json
    import time

    from auto_research_jepa.benchmark.data import load_split
    from auto_research_jepa.benchmark.probe import linear_probe

    if task.device.type == "cuda":
        torch.cuda.synchronize()
    begin = time.perf_counter()
    splits = load_split("train", task.device), load_split("val", task.device)
    norms = [m for m in encoder.modules() if isinstance(m, nn.BatchNorm2d)]

    def batch(kind, size):
        n = CALIBRATION_BATCH_SIZE
        x = task.images(n) if kind == "clean" else task.views(n, 1)[0]
        if size == x.size(-1):
            return x
        return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)

    accuracy = {"running": linear_probe(encoder, *splits)}
    for name, kind, size in [
        ("views_train", "views", TRAIN_SIZE),
        ("views_32", "views", 32),
        ("clean_train", "clean", TRAIN_SIZE),
        ("clean_32", "clean", 32),  # last, so that the harness scores the same encoder as for the best version
    ]:
        encoder.train()
        with torch.no_grad():
            for i in range(CALIBRATION_BATCHES):
                for m in norms:
                    m.momentum = 1 / (i + 1)
                encoder(batch(kind, size))
        accuracy[name] = linear_probe(encoder, *splits)
    print("BN_STUDY " + json.dumps(accuracy), flush=True)
    if task.device.type == "cuda":
        torch.cuda.synchronize()
    task._paused += time.perf_counter() - begin  # the study is not training time
"""


def run_local(code, budget, seed, overrides):
    with tempfile.TemporaryDirectory() as tmp:
        train, out = Path(tmp) / "train.py", Path(tmp) / "result.json"
        train.write_text(code)
        command = [sys.executable, "-m", "auto_research_jepa.benchmark.run", "--train", str(train), "--json", str(out)]
        command += ["--budget", str(budget), "--seed", str(seed)]
        command += [part for item in overrides for part in ("--set", item)]
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return json.loads(out.read_text()) if out.exists() else None, done.stdout


def report(rows):
    """Per training size: average accuracy, and the gain over `running` with the same weights."""
    for size in sorted({r["train_size"] for r in rows}):
        group = [r["accuracy"] for r in rows if r["train_size"] == size]
        print(f"\ntrained at {size}x{size}, {len(group)} seeds")
        for name in CONDITIONS:
            gains = [100 * (a[name] - a["running"]) for a in group]
            se = statistics.stdev(gains) / math.sqrt(len(gains)) if len(gains) > 1 else float("nan")
            mean = 100 * statistics.mean(a[name] for a in group)
            print(f"  {name:12s} {mean:6.2f}%   {statistics.mean(gains):+.2f} ± {se:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-usd", type=float, help="this month's limit, shared with jepa-loop")
    p.add_argument("--local", action="store_true", help="run on this machine, prints only")
    p.add_argument("--train", type=Path, default=ROOT / "runs/gpu1/best/train.py")
    p.add_argument("--sizes", type=int, nargs="+", default=[24, 32])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=100, help="not used by the loop, so these models are new")
    p.add_argument("--budget", type=float, default=300)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="overrides")
    args = p.parse_args()
    if not args.local and args.max_usd is None:
        p.error("needs --max-usd, or --local")
    code = args.train.read_text() + STUDY

    if args.local:
        series, rows = contextlib.nullcontext(), []
        run = run_local
    else:
        from auto_research_jepa.cloud.ledger import LEDGER_PATH, Ledger
        from auto_research_jepa.cloud.modal_runner import ModalRunner

        runner = ModalRunner("A10", Ledger(LEDGER_PATH, args.max_usd))
        series, rows = runner.series(), json.loads(OUT.read_text()) if OUT.exists() else []

        def run(code, budget, seed, overrides):
            return runner.run(code, budget, seed, f"bn_study/{overrides[0]}/seed{seed}", overrides)

    done = {(r["train_size"], r["seed"]) for r in rows}
    with series:
        # Alternate the sizes, so that a stop halfway leaves both with about the same number of seeds.
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            for size in args.sizes:
                if (size, seed) in done:
                    continue
                result, log = run(code, args.budget, seed, [f"TRAIN_SIZE={size}", *args.overrides])
                found = re.search(rf"^{MARK}(.*)$", log, re.M)
                if result is None or not found:
                    raise SystemExit(f"failed at size {size}, seed {seed}:\n{log[-3000:]}")
                rows.append({"train_size": size, "seed": seed, "accuracy": json.loads(found[1]), "result": result})
                print(size, seed, rows[-1]["accuracy"], "harness", result["val_acc"], flush=True)
                if not args.local:
                    OUT.write_text(json.dumps(rows, indent=1) + "\n")
    report(rows)


if __name__ == "__main__":
    main()
