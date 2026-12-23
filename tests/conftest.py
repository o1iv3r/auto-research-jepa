"""No test needs the dataset, a GPU or an account."""

from types import SimpleNamespace

import numpy as np
import pytest

from auto_research_jepa.cloud.ledger import Ledger
from auto_research_jepa.cloud.modal_runner import ModalRunner
from auto_research_jepa.paths import EXPERIMENT
from auto_research_jepa.research import agents
from auto_research_jepa.research.loop import Loop
from helpers import BASE, GOOD, TRAIN_PY, FakeTrainer, candidates, fake_images


@pytest.fixture
def make_loop(tmp_path, monkeypatch):
    def build(scores, proposals, resume=False, recheck_every=100):
        """scores: see FakeTrainer. proposals: what the agent answers, one after the other."""
        args = SimpleNamespace(
            tag="t",
            agent="fake",
            model="m",
            effort="low",
            experiments=len(proposals),
            budget=1,
            baseline=EXPERIMENT / "train.py",
            baseline_seeds=3,
            recheck_every=recheck_every,
            device="cpu",
            proposal=None,
            title="",
            hypothesis="",
            resume=resume,
            mlflow=False,
        )
        queue = iter(proposals)
        monkeypatch.setitem(agents.AGENTS, "fake", lambda *_: agents.Proposal(next(queue), "t\tt", "h\nh"))
        return Loop(args, FakeTrainer(scores), root=tmp_path)

    return build


@pytest.fixture
def finished_loop(make_loop):
    """One experiment of every kind."""
    scores = {"base": BASE, "good": GOOD, "noise": [0.535, 0.53, 0.53, 0.525, 0.525], "bad": [0.30], "crash": [None]}
    lp = make_loop(scores, candidates("good", "noise", "bad", "crash") + [TRAIN_PY + "import os\n"])
    lp.run()
    return lp


@pytest.fixture
def runner(tmp_path):
    return ModalRunner("L4", Ledger(tmp_path / "spend.json", max_usd=1.0))


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    """Random images in place of CIFAR-10, for tests that start a real training process."""
    for split, n in (("train", 600), ("val", 100)):
        np.savez(tmp_path / f"{split}.npz", x=fake_images(n).numpy(), y=np.arange(n) % 10)
    monkeypatch.setenv("JEPA_CACHE", str(tmp_path))
