"""
Which GPU and which model size give the most training for the money?

    uv run tools/gpu_bench.py --max-usd 2                      # 5 sizes on L4 and A10, 30 s each
    uv run tools/gpu_bench.py --max-usd 2 --gpus L4 --budget 300 --only 2 3

Short runs of train.py on Modal, booked against the same spending limit as the loop. Speed, GPU use
and price hold for long runs too. Accuracy does not: large models look worse in a short run.
"""

import argparse
import re
import sys
from pathlib import Path

import modal

from auto_research_jepa.cloud import modal_runner
from auto_research_jepa.cloud.ledger import LEDGER_PATH, Ledger, RunnerError
from auto_research_jepa.paths import EXPERIMENT

CONFIGS = [  # settings of train.py, from the CPU baseline to a large model
    [],
    ["BATCH_SIZE=512"],
    ["WIDTH=64", "STEM_STRIDE=1", "BATCH_SIZE=256"],
    ["WIDTH=64", "STEM_STRIDE=1", "BATCH_SIZE=512"],
    ["WIDTH=128", "STEM_STRIDE=1", "BATCH_SIZE=512"],
]


def batch_size(code, overrides):
    values = [o.split("=")[1] for o in overrides if o.startswith("BATCH_SIZE=")]
    return int(values[-1] if values else re.search(r"^BATCH_SIZE = (\d+)", code, re.M).group(1))


def bench(runner, code, configs, budget):
    """Yields (settings, result or None, images per second, images per dollar of training time)."""
    with runner.series():
        for overrides in configs:
            name = " ".join(overrides) or "as in train.py"
            result, log = runner.run(code, budget, 0, f"bench/{runner.gpu}/{name}", overrides)
            if result is None:
                print(log[-1500:], file=sys.stderr)
                yield name, None, 0, 0
                continue
            speed = result["num_steps"] * batch_size(code, overrides) / result["train_seconds"]
            yield name, result, speed, speed / modal_runner.usd_per_second(runner.gpu)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-usd", type=float, required=True, help="this month's limit, shared with jepa-loop")
    p.add_argument("--gpus", nargs="+", choices=list(modal_runner.GPU_PRICES), default=list(modal_runner.GPU_PRICES))
    p.add_argument("--budget", type=float, default=30, help="training seconds per run")
    p.add_argument("--train", type=Path, default=EXPERIMENT / "train.py")
    p.add_argument("--only", type=int, nargs="+", metavar="N", help="numbers of the sizes to run, from 0")
    args = p.parse_args()
    if args.budget > modal_runner.MAX_BUDGET:
        p.error(f"--budget is at most {modal_runner.MAX_BUDGET}")

    ledger = Ledger(LEDGER_PATH, args.max_usd)
    configs = [CONFIGS[i] for i in args.only] if args.only else CONFIGS
    print(
        f"{'GPU':4s} {'images/s':>9s} {'M images/$':>11s} {'busy %':>7s} {'power %':>8s} {'val_acc':>8s} {'paid s':>7s}  settings"
    )
    show = lambda v: "-" if v is None else f"{v:.0f}"
    try:
        for gpu in args.gpus:
            runner = modal_runner.ModalRunner(gpu, ledger)
            with modal.enable_output():  # shows the image build
                for name, r, speed, value in bench(runner, args.train.read_text(), configs, args.budget):
                    if r is None:
                        print(f"{gpu:4s} failed: {name}", flush=True)
                        continue
                    print(
                        f"{gpu:4s} {speed:9.0f} {value / 1e6:11.1f} {show(r['gpu_util']):>7s} "
                        f"{show(r['gpu_power']):>8s} {r['val_acc']:8.4f} {r['paid_seconds']:7.0f}  {name}",
                        flush=True,
                    )
    except RunnerError as e:
        raise SystemExit(f"Stopping: {e}")
    finally:
        print(f"Modal this month: ${ledger.spent():.2f} of ${args.max_usd:.2f} (upper estimate)")


if __name__ == "__main__":
    main()
