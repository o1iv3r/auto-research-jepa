"""Which candidates are rejected before training."""

import pytest

from auto_research_jepa.research.code_rules import check_code
from helpers import TRAIN_PY


def test_baseline_passes_the_rules():
    assert check_code(TRAIN_PY) is None


@pytest.mark.parametrize(
    "line",
    [
        "import auto_research_jepa",
        "import os",
        "from pathlib import Path",
        "import torchvision",
        "x = open('labels')",
        "x = torch.load('w.pt')",
        "x = np.load('train.npz')",
        "def f(task): return task._images",
        "def f(",
    ],
)
def test_shortcuts_are_rejected(line):
    assert check_code(TRAIN_PY + "\n" + line + "\n")
