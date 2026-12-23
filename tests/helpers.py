"""Fakes and example data shared by the tests."""

import contextlib

import torch

from auto_research_jepa.paths import EXPERIMENT

TRAIN_PY = (EXPERIMENT / "train.py").read_text()

BASE = [0.50, 0.51, 0.49]   # mean 0.50, standard deviation 0.01
GOOD = [0.54, 0.53, 0.53, 0.53, 0.53]


def fake_images(n):
    return torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8)


def candidates(*names):
    """Versions of train.py that FakeTrainer can tell apart."""
    return [TRAIN_PY + f"# {n}\n" for n in names]


class FakeTrainer:
    """Looks scores up instead of training. scores: {candidate name: [score per seed or None for a crash]}"""

    def __init__(self, scores):
        self.scores = scores
        self.ran = []   # (experiment, seed)

    def hardware(self):
        return "fake"

    def train(self, exp_dir, seed):
        self.ran.append((exp_dir.name, seed))
        code = (exp_dir / "train.py").read_text()
        name = code.rsplit("# ", 1)[-1].strip() if code != TRAIN_PY else "base"
        acc = self.scores[name][seed]
        return None if acc is None else {
            "val_acc": acc, "train_loss": 1.0, "num_steps": 10, "encoder_params_k": 5.0}

    def series(self):
        return contextlib.nullcontext()

    def check_funds(self, runs):
        pass
