"""
The record of one research run in runs/<tag>/.

runs.json is the only state. results.tsv and best/ are derived from it on every save.
"""

import csv
import json
import shutil

from auto_research_jepa.research.keep_rule import mean

COLUMNS = [
    "exp",
    "status",
    "val_acc",
    "gain",
    "seeds",
    "train_loss",
    "steps",
    "params_k",
    "gpu_util",
    "gpu_power",
    "cost_usd",
    "title",
    "hypothesis",
]


class RecordError(RuntimeError):
    """The record cannot be started or continued with these settings."""


def scores(entry):
    """Scores that were not picked for being high: every seed but the one that passed the screening."""
    return [r["val_acc"] for r in entry["runs"] if r["role"] != "screen"]


def summary(entry):
    """One line of results.tsv. Everything but the score is averaged over all seeds."""

    def average(key, spec):
        values = [r[key] for r in entry["runs"] if r.get(key) is not None]
        return format(mean(values), spec) if values else ""

    row = {
        "exp": entry["exp"],
        "status": entry["status"],
        "seeds": len(entry["runs"]),
        "val_acc": "" if entry["score"] is None else f"{entry['score']:.4f}",
        "gain": "" if entry["gain"] is None else f"{entry['gain']:+.4f}",
        "train_loss": average("train_loss", ".4f"),
        "steps": average("num_steps", ".0f"),
        "params_k": average("encoder_params_k", ".0f"),
        "gpu_util": average("gpu_util", ".0f"),
        "gpu_power": average("gpu_power", ".0f"),
        "cost_usd": "" if entry["cost_usd"] is None else f"{entry['cost_usd']:.3f}",
        "title": entry["title"],
        "hypothesis": entry["hypothesis"],
    }
    return {k: " ".join(str(v).split()) for k, v in row.items()}


class RunRecord:
    def __init__(self, directory, config, hardware):
        self.dir = directory
        self.config = config
        self.path = directory / "runs.json"
        self.results_path = directory / "results.tsv"
        self.best_dir = directory / "best"
        self.state = {"config": config, "hardware": hardware, "noise_sd": None, "best": None, "experiments": []}

    @property
    def experiments(self):
        return self.state["experiments"]

    @property
    def best(self):
        """Name of the current best experiment, None before the baseline is finished."""
        return self.state["best"]

    @best.setter
    def best(self, exp):
        self.state["best"] = exp

    @property
    def noise_sd(self):
        return self.state["noise_sd"]

    @noise_sd.setter
    def noise_sd(self, sd):
        self.state["noise_sd"] = sd

    def load(self, may_continue):
        """Pick up an existing record if that is allowed, otherwise start a new one."""
        tag = self.dir.name
        if self.path.exists():
            if not may_continue:
                raise RecordError(f"Run {tag} already exists. Add --resume to continue it, or use a new --tag.")
            self.state = json.loads(self.path.read_text())
            if self.state["config"] != self.config:
                raise RecordError(
                    f"Run {tag} was made with {self.state['config']}, not {self.config}. "
                    "Scores would not be comparable: use the same settings or a new --tag."
                )
            print(f"Resuming {tag}: {len(self.experiments)} experiments on record", flush=True)
        elif self.dir.exists() and any(self.dir.iterdir()):
            raise RecordError(f"{self.dir} has files but no runs.json. Use a new --tag.")
        self.save()

    def save(self):
        """Replace runs.json in one step, so an interruption never leaves half a file."""
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n")
        tmp.replace(self.path)
        with self.results_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, delimiter="\t")
            writer.writeheader()
            writer.writerows(summary(e) for e in self.experiments if e["status"] != "running")
        if self.best:
            self.best_dir.mkdir(exist_ok=True)
            shutil.copy(self.dir / self.best / "train.py", self.best_dir)

    def entry(self, exp):
        return next(e for e in self.experiments if e["exp"] == exp)

    def best_scores(self):
        return scores(self.entry(self.best))

    def next_name(self):
        return f"exp_{len(self.experiments):03d}"

    def add(self, proposal, status="running"):
        """Put a new experiment and its code on record before it is run."""
        exp = self.next_name()
        exp_dir = self.dir / exp
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "train.py").write_text(proposal.code)
        self.experiments.append(
            {
                "exp": exp,
                "status": status,
                "title": proposal.title,
                "hypothesis": proposal.hypothesis,
                "cost_usd": proposal.cost_usd,
                "parent": self.best,
                "score": None,
                "gain": None,
                "recheck_at": [],
                "rechecks_done": 0,
                "runs": [],
            }
        )
        self.save()

    def rate(self, entry):
        """Update score and gain. Until there are fresh seeds, the screening score has to do."""
        values = scores(entry) or [r["val_acc"] for r in entry["runs"]]
        entry["score"] = mean(values) if values else None
        if values and entry["parent"]:
            entry["gain"] = entry["score"] - mean(scores(self.entry(entry["parent"])))

    def paid_share(self):
        """Share of the paid GPU seconds of this run that went into training, or None."""
        runs = [r for e in self.experiments for r in e["runs"] if r.get("paid_seconds")]
        return sum(r["train_seconds"] for r in runs) / sum(r["paid_seconds"] for r in runs) if runs else None
