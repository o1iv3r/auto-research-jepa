"""
The research loop: ask an agent for one change to train.py, run it, keep it or drop it, repeat.

    uv run jepa-loop --tag dec22                        # headless Claude Code on your subscription
    uv run jepa-loop --tag dec22 --agent api            # Claude API with ANTHROPIC_API_KEY
    uv run jepa-loop --tag dec22-gpu --modal --max-usd 20   # train on a Modal GPU, stop at $20
    uv run jepa-loop --tag dec22 --proposal experiment/my_train.py --title "wider stem"   # try your own edit

    uv run jepa-loop --tag dec22 --resume               # go on where an earlier loop stopped

Everything is tracked in runs/<tag>/runs.json, after every single training run. Your
experiment/train.py is never touched; the best version is runs/<tag>/best/train.py.
"""

import argparse
import importlib.util
from pathlib import Path

from auto_research_jepa.benchmark.task import TIME_BUDGET
from auto_research_jepa.cloud.ledger import LEDGER_PATH, Ledger, RunnerError
from auto_research_jepa.paths import EXPERIMENT
from auto_research_jepa.research import agents
from auto_research_jepa.research.loop import Loop, LoopError
from auto_research_jepa.research.record import RecordError
from auto_research_jepa.research.trainers import LocalTrainer, ModalTrainer


def parse_args():
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="name of this research run")
    p.add_argument(
        "--resume", action="store_true", help="continue the run with this tag, including a half-finished experiment"
    )
    p.add_argument("--agent", choices=list(agents.AGENTS), default="claude-code")
    p.add_argument("--model", default=agents.MODEL)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--experiments", type=int, default=10, help="experiments to run before stopping")
    p.add_argument("--budget", type=float, default=TIME_BUDGET, help="training seconds per run")
    p.add_argument("--baseline", type=Path, default=EXPERIMENT / "train.py", help="starting point of a new run")
    p.add_argument("--baseline-seeds", type=int, default=10, help="seeds of the baseline, which also measure the noise")
    p.add_argument("--recheck-every", type=int, default=5, help="experiments between rechecks of a kept change")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--proposal", type=Path, help="run this train.py as the next experiment instead of asking an agent")
    p.add_argument("--title", default="manual proposal")
    p.add_argument("--hypothesis", default="")
    p.add_argument("--modal", action="store_true", help="train on a Modal GPU instead of this machine")
    p.add_argument("--gpu", choices=["L4", "A10"], default="L4", help="GPU type with --modal")
    p.add_argument("--max-usd", type=float, help="with --modal: stop before this month's GPU spending passes this")
    p.add_argument("--mlflow", action="store_true", help="also log every experiment to a local MLflow database")
    args = p.parse_args()
    if args.baseline_seeds < 3:
        p.error("--baseline-seeds must be at least 3 to measure the noise")
    if args.mlflow and importlib.util.find_spec("mlflow") is None:
        p.error("MLflow is not installed. Start the loop with `uv run --extra mlflow jepa-loop ...`")
    if args.modal:
        from auto_research_jepa.cloud.modal_runner import MAX_BUDGET

        if args.max_usd is None:
            p.error("--modal needs --max-usd, the most this month's runs may cost in total")
        if args.budget > MAX_BUDGET:
            p.error(f"--budget is at most {MAX_BUDGET} with --modal")
        args.device = f"modal:{args.gpu}"
    elif args.max_usd is not None:
        p.error("--max-usd only works with --modal")
    return args


def make_trainer(args):
    if not args.modal:
        return LocalTrainer(args.budget, args.device)
    from auto_research_jepa.cloud.modal_runner import ModalRunner

    return ModalTrainer(args.budget, ModalRunner(args.gpu, Ledger(LEDGER_PATH, args.max_usd)))


def print_spending(ledger, record):
    print(f"Modal this month: ${ledger.spent():.2f} of ${ledger.max_usd:.2f} (upper estimate)")
    if share := record.paid_share():
        print(f"Training was {share:.0%} of the paid GPU time in this run, the rest was startup and probes")


def main():
    args = parse_args()
    trainer = make_trainer(args)
    loop = Loop(args, trainer)
    try:
        loop.run()
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted. Continue with --resume.")
    except RunnerError as e:
        raise SystemExit(f"Stopping: {e}. Continue later with --resume.")
    except (LoopError, RecordError) as e:
        raise SystemExit(str(e))
    finally:
        if args.modal:
            print_spending(trainer.runner.ledger, loop.record)


if __name__ == "__main__":
    main()
