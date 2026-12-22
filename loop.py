"""
The research loop: ask an agent for one change to train.py, run it, keep it or drop it, repeat.

    uv run loop.py --tag dec22                        # headless Claude Code on your subscription
    uv run loop.py --tag dec22 --agent api            # Claude API with ANTHROPIC_API_KEY
    uv run loop.py --tag dec22-gpu --modal --max-usd 20   # train on a Modal GPU, stop at $20
    uv run loop.py --tag dec22 --proposal my_train.py --title "wider stem"   # try your own edit

State lives in runs/<tag>/, so the same command resumes a stopped loop. Your train.py is never
touched; the best version is runs/<tag>/best/train.py.
"""

import argparse
import ast
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import agents
import prepare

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
        self.rows = []
        if self.results_path.exists():
            with self.results_path.open(newline="") as f:
                self.rows = list(csv.DictReader(f, delimiter="\t"))

    def log(self, **row):
        clean = {c: " ".join(str(row.get(c, "")).split()) for c in COLUMNS}
        self.rows.append(clean)
        with self.results_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, delimiter="\t")
            writer.writeheader()
            writer.writerows(self.rows)
        print(f"[{clean['exp']}] {clean['status']:8s} {clean['val_acc'] or '-':8s} {clean['title']}", flush=True)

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
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE"))}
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

    def evaluate(self, exp_dir, best_scores):
        """
        Seed 0 screens the candidate: only if it beats the mean of the current best is it run on
        the remaining seeds, and then its own mean has to win by min_delta. This keeps lucky
        runs out and costs a single run for most ideas.
        """
        best = sum(best_scores) / len(best_scores) if best_scores else None
        results = []
        for seed in range(self.args.seeds):
            result = self.experiment(exp_dir, seed)
            if result is None:
                return "crash", results
            results.append(result)
            if best_scores and seed == 0 and result["val_acc"] <= best:
                return "discard", results
        if best_scores is None:
            return "baseline", results
        mean = sum(r["val_acc"] for r in results) / len(results)
        return ("keep" if mean >= best + self.args.min_delta else "discard"), results

    def record(self, exp, status, results, proposal):
        def mean(key):
            values = [r[key] for r in results if r.get(key) is not None]
            return sum(values) / len(values) if values else None

        fmt = lambda key, spec: "" if mean(key) is None else format(mean(key), spec)
        self.log(
            exp=exp, status=status, seeds=len(results), val_acc=fmt("val_acc", ".4f"),
            train_loss=fmt("train_loss", ".4f"), steps=fmt("num_steps", ".0f"),
            params_k=fmt("encoder_params_k", ".0f"),
            cost_usd="" if proposal.cost_usd is None else f"{proposal.cost_usd:.3f}",
            title=proposal.title, hypothesis=proposal.hypothesis,
        )

    def promote(self, exp_dir, results):
        shutil.rmtree(self.best_dir, ignore_errors=True)
        self.best_dir.mkdir(parents=True)
        shutil.copy(exp_dir / "train.py", self.best_dir)
        state = {"exp": exp_dir.name, "scores": [r["val_acc"] for r in results]}
        (self.best_dir / "best.json").write_text(json.dumps(state) + "\n")

    def best(self):
        path = self.best_dir / "best.json"
        return json.loads(path.read_text()) if path.exists() else None

    def baseline(self):
        print(f"Baseline: {self.args.seeds} seeds, {self.args.budget:.0f}s each", flush=True)
        exp_dir = self.dir / "exp_000"
        exp_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "train.py", exp_dir)
        status, results = self.evaluate(exp_dir, None)
        if status == "crash":
            raise SystemExit(f"The baseline crashed, see {exp_dir}")
        self.record("exp_000", status, results, agents.Proposal("", "unmodified train.py", ""))
        self.promote(exp_dir, results)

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
        best = self.best()
        mean = sum(best["scores"]) / len(best["scores"])
        return (
            f"Hardware: {describe_hardware(self.args.device)}. Time budget: {self.args.budget:.0f}s of training.\n"
            f"Current best: {best['exp']} with val_acc {mean:.4f} (seeds: {best['scores']}).\n"
            f"A change is kept if seed 0 beats that mean and it then wins by {self.args.min_delta} on the mean "
            f"of {self.args.seeds} seeds. Differences below {self.args.min_delta} are noise."
        )

    def step(self):
        """One experiment. Returns False if the agent gave nothing usable."""
        if self.modal:   # do not ask the agent for an experiment there is no money to finish
            self.modal.ledger.check(self.args.seeds * self.modal.worst_case)
        exp = f"exp_{len(self.rows):03d}"
        exp_dir = self.dir / exp
        ws = self.workspace(exp_dir)
        args = self.args
        try:
            if args.proposal:
                proposal = agents.Proposal(args.proposal.read_text(), args.title, args.hypothesis)
            else:
                proposal = agents.AGENTS[args.agent](ws, self.situation(), args.model, args.effort)
        except agents.AgentError as e:
            print(f"[{exp}] agent failed: {e}", flush=True)
            shutil.rmtree(exp_dir)
            return False
        finally:
            shutil.rmtree(ws, ignore_errors=True)

        (exp_dir / "train.py").write_text(proposal.code)
        problem = check_code(proposal.code)
        if proposal.code == (self.best_dir / "train.py").read_text():
            problem = "train.py is unchanged"
        if problem:
            proposal.hypothesis += f" [rejected: {problem}]"
            self.record(exp, "rejected", [], proposal)
            return True
        status, results = self.evaluate(exp_dir, self.best()["scores"])
        self.record(exp, status, results, proposal)
        if status == "keep":
            self.promote(exp_dir, results)
        return True

    def run(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        config = {k: getattr(self.args, k) for k in ("budget", "seeds", "min_delta", "device")}
        config_path = self.dir / "config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise SystemExit(f"{config_path} has other settings. Scores would not be comparable, use a new --tag.")
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        if self.best() is None:
            self.baseline()

        failures = done = 0
        while done < (1 if self.args.proposal else self.args.experiments):
            if self.step():
                done, failures = done + 1, 0
                continue
            failures += 1
            if self.args.proposal or failures == 3:
                raise SystemExit("Stopping: no usable proposal from the agent. The same command resumes the run.")
            time.sleep(60 * failures)
        best = self.best()
        print(f"\nBest: {best['exp']} {best['scores']}, code in {self.best_dir / 'train.py'}")


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="name of this research run")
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
    args = p.parse_args()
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
    except Exception as e:
        if args.modal and isinstance(e, modal_runner.RunnerError):
            raise SystemExit(f"Stopping: {e}")
        raise
    finally:
        if lp.modal:
            print(f"Modal this month: ${lp.modal.ledger.spent():.2f} of ${args.max_usd:.2f} (upper estimate)")


if __name__ == "__main__":
    main()
