"""What the agent gets to see before it proposes an experiment: a directory of files and a prompt."""

import shutil

from auto_research_jepa.paths import BENCHMARK, EXPERIMENT
from auto_research_jepa.research import keep_rule

LOG_TAIL = 6000   # characters of the last log


def make_workspace(record, directory):
    """A fresh directory for the agent. Only its train.py is read back."""
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    shutil.copy(EXPERIMENT / "program.md", directory)
    shutil.copytree(BENCHMARK, directory / "benchmark", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(record.best_dir / "train.py", directory)
    shutil.copy(record.results_path, directory)
    logs = sorted(record.dir.glob("exp_*/seed*.log"), key=lambda p: p.stat().st_mtime)
    if logs:
        (directory / "last_run.log").write_text(logs[-1].read_text()[-LOG_TAIL:])


def situation(record, budget):
    """The part of the prompt that changes from experiment to experiment."""
    scores, sd = record.best_scores(), record.noise_sd
    best = keep_rule.mean(scores)
    return (
        f"Hardware: {record.state['hardware']}. Time budget: {budget:.0f}s of training.\n"
        f"Current best: {record.best} with val_acc {best:.4f}, average of {len(scores)} seeds.\n"
        f"Noise: the standard deviation of a single seed is {sd:.4f}.\n"
        f"A change is dropped if its first seed is below {best - keep_rule.SCREEN_SE * sd:.4f}. Otherwise "
        f"it gets up to {keep_rule.CONFIRM_SEEDS} fresh seeds, fewer if it falls clearly behind, and is kept if "
        "their average is above the best's.\n"
        "So a small gain in the table may still be luck.\n"
        "In results.tsv, `gain` is against the best at that time. Status `dropped` means that a kept "
        "change lost its gain when it was rechecked with new seeds."
    )
