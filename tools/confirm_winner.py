"""
Train the winner and the baseline for longer, with early stopping, and score both once on the test images.

    uv run tools/confirm_winner.py --max-usd 6                       # 80 minutes each, both at the same time
    uv run tools/confirm_winner.py --max-usd 10 --control wide_baseline --set WIDTH=128    # one more model, same settings
    uv run tools/confirm_winner.py --local --budget 20 --probes 3    # quick check of this file, no Modal

Early stopping and the choice of the checkpoint use the validation images. Writes results/<name>/ with the scores,
the code and the weights of both encoders, and refuses to run again once that exists: the test images are for one final check.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from auto_research_jepa.paths import EXPERIMENT, ROOT

MAX_USD_PER_RUN = 10


def save(out, name, code, answer):
    (out / f"{name}_train.py").write_text(code)
    (out / f"{name}.json").write_text(json.dumps(answer["result"], indent=1) + "\n")
    if answer["weights"]:
        (out / f"{name}.pt").write_bytes(answer["weights"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-usd", type=float, help="this month's limit, shared with jepa-loop")
    p.add_argument("--local", action="store_true", help="run on this machine, one after the other, prints only")
    p.add_argument("--winner", type=Path, default=ROOT / "runs/gpu1/best/train.py")
    p.add_argument("--baseline", type=Path, default=EXPERIMENT / "train_a10.py")
    p.add_argument("--name", default="confirm-80min", help="folder in results/")
    p.add_argument("--budget", type=float, default=4800, help="training seconds, also the length of the LR schedule")
    p.add_argument("--probes", type=int, default=40, help="validation scores along the way")
    p.add_argument("--patience", type=float, default=0.25, help="stop after this share of the budget without a gain")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--control", help="train only this: the baseline with the settings of --set, saved under this name")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="overrides")
    args = p.parse_args()
    codes = {"winner": args.winner.read_text(), "baseline": args.baseline.read_text()}
    if bool(args.control) != bool(args.overrides) or args.control in codes:
        p.error("--control needs a new name and at least one --set")
    if args.control:
        changes = "".join(f"{name} = {value}\n" for name, _, value in (o.partition("=") for o in args.overrides))
        codes = {
            args.control: codes["baseline"] + "\n\n# Changed for this control by tools/confirm_winner.py\n" + changes
        }
    settings = args.budget, args.seed, args.probes, args.patience

    from auto_research_jepa.cloud import long_run

    if args.local:
        for name, code in codes.items():
            answer = long_run.train_long(code, *settings, device="cpu")
            print(name, json.dumps(answer["result"]), len(answer["weights"]), "bytes")
        return

    import modal

    from auto_research_jepa.cloud.ledger import LEDGER_PATH, Ledger

    if args.max_usd is None:
        p.error("needs --max-usd, or --local")
    if args.budget > long_run.MAX_BUDGET or long_run.worst_case(args.budget) > MAX_USD_PER_RUN:
        p.error("--budget is too long")
    out = ROOT / "results" / args.name
    if any((out / f"{name}_train.py").exists() or (out / f"{name}.json").exists() for name in codes):
        p.error(f"{out} has results already, the test images were used for this")
    if out.exists() != bool(args.control):
        p.error(f"{out}: a control belongs to an existing comparison, winner and baseline to a new one")
    ledger = Ledger(LEDGER_PATH, args.max_usd)
    ledger.check(len(codes) * long_run.worst_case(args.budget))
    out.mkdir(parents=True, exist_ok=True)

    def one(slot, name):
        note = f"{args.name}/{name}"
        answer = long_run.run_on_modal(slot, codes[name], *settings, ledger, note)
        save(out, name, codes[name], answer)
        r = answer["result"]
        print(
            f"{name}: test {r['test_acc']:.4f}, val {r['val_acc']:.4f}, stopped early: {r['stopped_early']}", flush=True
        )

    with modal.enable_output(), long_run.app.run(), ThreadPoolExecutor() as pool:
        for job in [pool.submit(one, slot, name) for slot, name in enumerate(codes)]:
            job.result()
    print(f"Modal this month: ${ledger.spent():.2f} of ${args.max_usd:.2f} (upper estimate)")


if __name__ == "__main__":
    main()
