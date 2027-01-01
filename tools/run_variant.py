"""
Several seeds of one train.py with changed settings, at the same time on separate Modal A10s. Validation images only.

    uv run tools/run_variant.py --max-usd 10 --name wide_baseline --set WIDTH=128

For comparisons that are not ideas of the loop, such as a control. Writes results/<name>.json. Every seed counts,
because none of them decides whether the others run.
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from auto_research_jepa.cloud.ledger import LEDGER_PATH, Ledger
from auto_research_jepa.cloud.modal_runner import ModalRunner
from auto_research_jepa.paths import EXPERIMENT, ROOT


def one(code, budget, seed, name, overrides, max_usd):
    """In its own process, and so with its own Modal app and container."""
    runner = ModalRunner("A10", Ledger(LEDGER_PATH, max_usd))
    return seed, *runner.run(code, budget, seed, f"{name}/seed{seed}", overrides)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-usd", type=float, required=True, help="this month's limit, shared with jepa-loop")
    p.add_argument("--name", required=True)
    p.add_argument("--train", type=Path, default=EXPERIMENT / "train_a10.py")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="overrides")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--budget", type=float, default=300)
    args = p.parse_args()
    out = ROOT / "results" / f"{args.name}.json"
    if out.exists():
        p.error(f"{out} exists")
    ledger = Ledger(LEDGER_PATH, args.max_usd)
    ledger.check(args.seeds * ModalRunner("A10", ledger).worst_case)

    runs, code = [], args.train.read_text()
    with ProcessPoolExecutor(args.seeds, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(one, code, args.budget, seed, args.name, args.overrides, args.max_usd)
            for seed in range(args.seeds)
        ]
        for job in as_completed(jobs):
            try:
                seed, result, log = job.result()
            except Exception as e:  # the other seeds are paid for, so keep them
                print(f"a seed failed: {type(e).__name__}: {e}", flush=True)
                continue
            if result is None:
                print(f"seed {seed} failed:\n{log[-2000:]}", flush=True)
                continue
            runs.append(result)
            runs.sort(key=lambda r: r["seed"])
            record = {"train": args.train.name, "overrides": args.overrides, "budget": args.budget, "runs": runs}
            out.write_text(json.dumps(record, indent=1) + "\n")
            print(f"seed {seed}: {result['val_acc']:.4f}, {result['num_steps']} steps", flush=True)
    scores = [100 * r["val_acc"] for r in runs]
    if len(scores) > 1:
        error = statistics.stdev(scores) / len(scores) ** 0.5
        print(f"{statistics.mean(scores):.2f}% ± {error:.2f}, {len(scores)} seeds")
    print(f"Modal this month: ${ledger.spent():.2f} of ${args.max_usd:.2f} (upper estimate)")


if __name__ == "__main__":
    main()
