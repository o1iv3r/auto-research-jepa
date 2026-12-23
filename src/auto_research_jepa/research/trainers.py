"""
Two places to train a candidate: this machine or a Modal GPU. Both offer the same three methods.

    train(exp_dir, seed)    train exp_dir/train.py once, returns the result dict or None if it crashed
    series()                context for several seeds of the same code
    check_funds(runs)       raises an error if that many runs could cost more than is left
"""

import contextlib
import json
import os
import platform
import subprocess
import sys

from auto_research_jepa.paths import ROOT


class LocalTrainer:
    def __init__(self, budget, device):
        self.budget, self.device = budget, device

    def hardware(self):
        if self.device.startswith("cuda"):
            import torch

            gpu = torch.cuda.get_device_properties(0)
            return f"{gpu.name}, {gpu.total_memory / 2**30:.0f} GB"
        return f"CPU only, {os.cpu_count()} cores, {platform.machine()}"

    def train(self, exp_dir, seed):
        """Runs in its own process, so that a crash does not end the loop."""
        out = exp_dir / f"seed{seed}.json"
        command = [
            sys.executable,
            "-m",
            "auto_research_jepa.benchmark.run",
            "--train",
            str(exp_dir / "train.py"),
            "--budget",
            str(self.budget),
            "--seed",
            str(seed),
            "--device",
            self.device,
            "--json",
            str(out),
        ]
        # The agent's code does not need credentials.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE", "MODAL_"))}
        with (exp_dir / f"seed{seed}.log").open("w") as log:
            try:
                code = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=self.budget * 2 + 600,
                ).returncode
            except subprocess.TimeoutExpired:
                code = -1
                log.write("\nkilled: timeout\n")
        return json.loads(out.read_text()) if code == 0 and out.exists() else None

    def series(self):
        return contextlib.nullcontext()

    def check_funds(self, runs):
        """Training here costs nothing."""


class ModalTrainer:
    """Writes the same files as LocalTrainer, but the training happens in a Modal container."""

    MEMORY_GB = {"L4": 24, "A10": 24}

    def __init__(self, budget, runner):
        self.budget, self.runner = budget, runner

    def hardware(self):
        return f"NVIDIA {self.runner.gpu}, {self.MEMORY_GB[self.runner.gpu]} GB, 2 CPU cores (Modal)"

    def train(self, exp_dir, seed):
        note = f"{exp_dir.parent.name}/{exp_dir.name}/seed{seed}"
        result, log = self.runner.run((exp_dir / "train.py").read_text(), self.budget, seed, note)
        (exp_dir / f"seed{seed}.log").write_text(log)
        if result:
            (exp_dir / f"seed{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    def series(self):
        """The seeds share a GPU container. It never idles while the agent thinks."""
        return self.runner.series()

    def check_funds(self, runs):
        self.runner.ledger.check(runs * self.runner.worst_case)
