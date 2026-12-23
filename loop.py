"""
The research loop: ask an agent for one change to train.py, run it, keep it or drop it, repeat.

    uv run loop.py --tag dec22                        # headless Claude Code on your subscription
    uv run loop.py --tag dec22 --agent api            # Claude API with ANTHROPIC_API_KEY
    uv run loop.py --tag dec22-gpu --modal --max-usd 20   # train on a Modal GPU, stop at $20
    uv run loop.py --tag dec22 --proposal my_train.py --title "wider stem"   # try your own edit

    uv run loop.py --tag dec22 --resume               # go on where an earlier loop stopped

Everything is tracked in runs/<tag>/runs.json, after every single training run. Your train.py is
never touched; the best version is runs/<tag>/best/train.py.
"""

import argparse
import ast
import csv
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import agents
import leaderboard
import prepare
import tracking

ROOT = Path(__file__).resolve().parent
COLUMNS = ["exp", "status", "val_acc", "seeds", "train_loss", "steps", "params_k", "cost_usd", "title", "hypothesis"]
ALLOWED_IMPORTS = {
    "torch", "numpy", "math", "random", "time", "copy", "itertools", "functools", "collections",
    "dataclasses", "contextlib", "typing", "__future__",
}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "__builtins__", "globals", "getattr", "vars"}
BANNED_ATTRIBUTES = {"load", "hub", "fromfile", "memmap", "genfromtxt", "loadtxt"}


def check_code(code):
    """
    Return why a candidate breaks the rules, or None. This catches shortcuts, it is not a
    sandbox: run the loop on a machine where you would also run the agent's code by hand.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "train" for n in tree.body):
        return "train.py does not define train(task)"
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "."]
        for name in names:
            if name.split(".")[0] not in ALLOWED_IMPORTS:
                return f"import of {name} is not allowed"
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of {node.id} is not allowed"
        if isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRIBUTES:
                return f"use of .{node.attr} is not allowed"
            if node.attr.startswith("_") and isinstance(node.value, ast.Name) and node.value.id == "task":
                return f"access to task.{node.attr} is not allowed"
    return None


def describe_hardware(device):
    if device.startswith("modal:"):
        memory = {"L4": 24, "A10": 24}[device[6:]]
        return f"NVIDIA {device[6:]}, {memory} GB, 2 CPU cores (Modal)"
    if device.startswith("cuda"):
        import torch

        gpu = torch.cuda.get_device_properties(0)
        return f"{gpu.name}, {gpu.total_memory / 2**30:.0f} GB"
    return f"CPU only, {os.cpu_count()} cores, {platform.machine()}"


def summary(entry):
    """One line of results.tsv: averages over the seeds of an experiment."""
    def mean(key, spec):
        values = [r[key] for r in entry["runs"] if r.get(key) is not None]
        return format(sum(values) / len(values), spec) if values else ""

    row = {
        "exp": entry["exp"], "status": entry["status"], "seeds": len(entry["runs"]),
        "val_acc": mean("val_acc", ".4f"), "train_loss": mean("train_loss", ".4f"),
        "steps": mean("num_steps", ".0f"), "params_k": mean("encoder_params_k", ".0f"),
        "cost_usd": "" if entry["cost_usd"] is None else f"{entry['cost_usd']:.3f}",
        "title": entry["title"], "hypothesis": entry["hypothesis"],
    }
    return {k: " ".join(str(v).split()) for k, v in row.items()}


class Loop:
    def __init__(self, args):
        self.args = args
        self.dir = ROOT / "runs" / args.tag
        self.best_dir = self.dir / "best"
        self.results_path = self.dir / "results.tsv"
        self.modal = None
        if args.modal:
            import modal_runner

            ledger = modal_runner.Ledger(ROOT / "runs" / "modal_spend.json", args.max_usd)
            self.modal = modal_runner.ModalRunner(args.gpu, ledger)
        # runs.json is the only state. results.tsv and best/ are derived from it.
        self.record_path = self.dir / "runs.json"
        self.config = {k: getattr(args, k) for k in ("budget", "seeds", "min_delta", "device")}
        self.state = {
            "config": self.config, "hardware": describe_hardware(args.device), "best": None, "experiments": [],
        }

    @property
    def experiments(self):
        return self.state["experiments"]

    def load(self):
        """Pick up an existing record if that is allowed, otherwise start a new one."""
        if self.record_path.exists():
            if not (self.args.resume or self.args.proposal):
                raise SystemExit(f"Run {self.args.tag} already exists. Add --resume to continue it, or use a new --tag.")
            self.state = json.loads(self.record_path.read_text())
            if self.state["config"] != self.config:
                raise SystemExit(
                    f"Run {self.args.tag} was made with {self.state['config']}, not {self.config}. "
                    "Scores would not be comparable: use the same settings or a new --tag."
                )
            print(f"Resuming {self.args.tag}: {len(self.experiments)} experiments on record", flush=True)
        elif self.dir.exists() and any(self.dir.iterdir()):
            raise SystemExit(f"{self.dir} has files but no runs.json. Use a new --tag.")
        self.save()

    def save(self):
        """Replace runs.json in one step, so an interruption never leaves half a file."""
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.record_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n")
        tmp.replace(self.record_path)
        with self.results_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, delimiter="\t")
            writer.writeheader()
            writer.writerows(summary(e) for e in self.experiments if e["status"] != "running")
        if self.state["best"]:
            self.best_dir.mkdir(exist_ok=True)
            shutil.copy(self.dir / self.state["best"] / "train.py", self.best_dir)

    def best_scores(self):
        entry = next(e for e in self.experiments if e["exp"] == self.state["best"])
        return [r["val_acc"] for r in entry["runs"]]

    def experiment(self, exp_dir, seed):
        """Run one seed in its own process. Returns the result dict, or None if it crashed."""
        out, log = exp_dir / f"seed{seed}.json", exp_dir / f"seed{seed}.log"
        if self.modal:
            code = (exp_dir / "train.py").read_text()
            result, text = self.modal.run(code, self.args.budget, seed, f"{self.args.tag}/{exp_dir.name}/seed{seed}")
            log.write_text(text)
            if result:
                out.write_text(json.dumps(result, indent=2) + "\n")
            return result
        command = [
            sys.executable, str(ROOT / "run.py"), "--train", str(exp_dir / "train.py"),
            "--budget", str(self.args.budget), "--seed", str(seed), "--device", self.args.device,
            "--json", str(out),
        ]
        # The agent's code does not need credentials.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE", "MODAL_"))}
        with log.open("w") as f:
            try:
                code = subprocess.run(
                    command, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                    timeout=self.args.budget * 2 + 600,
                ).returncode
            except subprocess.TimeoutExpired:
                code = -1
                f.write("\nkilled: timeout\n")
        return json.loads(out.read_text()) if code == 0 and out.exists() else None

    def evaluate(self, entry, best_scores):
        """
        Seed 0 screens the candidate: only if it beats the mean of the current best is it run on
        the remaining seeds, and then its own mean has to win by min_delta. This keeps lucky
        runs out and costs a single run for most ideas.

        Every finished seed is saved at once. Seeds already on record are not run again.
        """
        best = sum(best_scores) / len(best_scores) if best_scores else None
        runs = entry["runs"]
        for seed in range(self.args.seeds):
            if seed == len(runs):
                result = self.experiment(self.dir / entry["exp"], seed)
                if result is None:
                    return "crash"
                runs.append(result)
                self.save()
            if best_scores and seed == 0 and runs[0]["val_acc"] <= best:
                return "discard"
        if best_scores is None:
            return "baseline"
        mean = sum(r["val_acc"] for r in runs) / len(runs)
        return "keep" if mean >= best + self.args.min_delta else "discard"

    def add(self, proposal, status="running"):
        """Put a new experiment and its code on record before it is run."""
        exp = f"exp_{len(self.experiments):03d}"
        exp_dir = self.dir / exp
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "train.py").write_text(proposal.code)
        self.experiments.append({
            "exp": exp, "status": status, "title": proposal.title, "hypothesis": proposal.hypothesis,
            "cost_usd": proposal.cost_usd, "runs": [],
        })
        self.save()

    def finish(self):
        """Run the last experiment on record to its decision, from wherever it stands."""
        entry = self.experiments[-1]
        baseline = self.state["best"] is None
        if baseline:
            print(f"Baseline: {self.args.seeds} seeds, {self.args.budget:.0f}s each", flush=True)
        if entry["status"] == "running":
            status = self.evaluate(entry, None if baseline else self.best_scores())
            if baseline and status == "crash":
                self.experiments.pop()   # so that a fixed train.py is used next time
                self.save()
                raise SystemExit(f"The baseline crashed, see {self.dir / entry['exp']}")
            entry["status"] = status
            if status in ("baseline", "keep"):
                self.state["best"] = entry["exp"]
            self.save()
        row = summary(entry)
        print(f"[{row['exp']}] {row['status']:8s} {row['val_acc'] or '-':8s} {row['title']}", flush=True)
        leaderboard.write(ROOT)
        if self.args.mlflow:
            try:
                tracking.sync(self.args.tag, ROOT)
            except Exception as e:   # tracking must never stop the research
                print(f"MLflow logging failed, runs.json is complete: {type(e).__name__}: {e}", flush=True)

    def workspace(self, exp_dir):
        """A fresh directory for the agent. Only its train.py is read back."""
        ws = exp_dir / "workspace"
        shutil.rmtree(ws, ignore_errors=True)
        ws.mkdir(parents=True)
        for name in ("program.md", "prepare.py", "run.py"):
            shutil.copy(ROOT / name, ws)
        shutil.copy(self.best_dir / "train.py", ws)
        shutil.copy(self.results_path, ws)
        logs = sorted(self.dir.glob("exp_*/seed*.log"), key=lambda p: p.stat().st_mtime)
        if logs:
            (ws / "last_run.log").write_text(logs[-1].read_text()[-6000:])
        return ws

    def situation(self):
        scores = self.best_scores()
        mean = sum(scores) / len(scores)
        return (
            f"Hardware: {self.state['hardware']}. Time budget: {self.args.budget:.0f}s of training.\n"
            f"Current best: {self.state['best']} with val_acc {mean:.4f} (seeds: {scores}).\n"
            f"A change is kept if seed 0 beats that mean and it then wins by {self.args.min_delta} on the mean "
            f"of {self.args.seeds} seeds. Differences below {self.args.min_delta} are noise."
        )

    def step(self):
        """One experiment. Returns False if the agent gave nothing usable."""
        if self.modal:   # do not ask the agent for an experiment there is no money to finish
            self.modal.ledger.check(self.args.seeds * self.modal.worst_case)
        exp = f"exp_{len(self.experiments):03d}"
        ws = self.workspace(self.dir / exp)
        args = self.args
        try:
            if args.proposal:
                proposal = agents.Proposal(args.proposal.read_text(), args.title, args.hypothesis)
            else:
                proposal = agents.AGENTS[args.agent](ws, self.situation(), args.model, args.effort)
        except agents.AgentError as e:
            print(f"[{exp}] agent failed: {e}", flush=True)
            return False
        finally:
            shutil.rmtree(ws, ignore_errors=True)

        problem = check_code(proposal.code)
        if proposal.code == (self.best_dir / "train.py").read_text():
            problem = "train.py is unchanged"
        if problem:
            proposal.hypothesis += f" [rejected: {problem}]"
        self.add(proposal, "rejected" if problem else "running")
        self.finish()
        return True

    def run(self):
        self.load()
        if not self.experiments:
            self.add(agents.Proposal((ROOT / "train.py").read_text(), "unmodified train.py", ""))
        if self.experiments[-1]["status"] == "running":   # the baseline, or one that was interrupted
            self.finish()

        failures = done = 0
        while done < (1 if self.args.proposal else self.args.experiments):
            if self.step():
                done, failures = done + 1, 0
                continue
            failures += 1
            if self.args.proposal or failures == 3:
                raise SystemExit("Stopping: no usable proposal from the agent. Continue later with --resume.")
            time.sleep(60 * failures)
        print(f"\nBest: {self.state['best']} {self.best_scores()}, code in {self.best_dir / 'train.py'}")


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="name of this research run")
    p.add_argument("--resume", action="store_true", help="continue the run with this tag, including a half-finished experiment")
    p.add_argument("--agent", choices=list(agents.AGENTS), default="claude-code")
    p.add_argument("--model", default=agents.MODEL)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--experiments", type=int, default=10, help="experiments to run before stopping")
    p.add_argument("--budget", type=float, default=prepare.TIME_BUDGET, help="training seconds per run")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--min-delta", type=float, default=0.01, help="gain in mean val_acc needed to keep a change")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--proposal", type=Path, help="run this train.py as the next experiment instead of asking an agent")
    p.add_argument("--title", default="manual proposal")
    p.add_argument("--hypothesis", default="")
    p.add_argument("--modal", action="store_true", help="train on a Modal GPU instead of this machine")
    p.add_argument("--gpu", choices=["L4", "A10"], default="L4", help="GPU type with --modal")
    p.add_argument("--max-usd", type=float, help="with --modal: stop before this month's GPU spending passes this")
    p.add_argument("--mlflow", action="store_true", help="also log every experiment to a local MLflow database")
    args = p.parse_args()
    if args.mlflow and importlib.util.find_spec("mlflow") is None:
        p.error("MLflow is not installed. Start the loop with `uv run --extra mlflow loop.py ...`")
    if args.modal:
        import modal_runner

        if args.max_usd is None:
            p.error("--modal needs --max-usd, the most this month's runs may cost in total")
        if args.budget > modal_runner.MAX_BUDGET:
            p.error(f"--budget is at most {modal_runner.MAX_BUDGET} with --modal")
        args.device = f"modal:{args.gpu}"
    elif args.max_usd is not None:
        p.error("--max-usd only works with --modal")
    lp = Loop(args)
    try:
        lp.run()
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted. Continue with --resume.")
    except Exception as e:
        if args.modal and isinstance(e, modal_runner.RunnerError):
            raise SystemExit(f"Stopping: {e}. Continue later with --resume.")
        raise
    finally:
        if lp.modal:
            print(f"Modal this month: ${lp.modal.ledger.spent():.2f} of ${args.max_usd:.2f} (upper estimate)")


if __name__ == "__main__":
    main()
