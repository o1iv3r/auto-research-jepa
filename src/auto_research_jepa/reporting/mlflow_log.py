"""
Local MLflow tracking: one MLflow experiment per tag, one MLflow run per experiment of the loop.

    uv run --extra mlflow jepa-loop --tag dec22 --mlflow          # log while the loop runs
    uv run --extra mlflow jepa-mlflow --tag dec22               # add a run made without --mlflow
    MLFLOW_DISABLE_TELEMETRY=true uv run --extra mlflow mlflow ui --backend-store-uri sqlite:///runs/mlflow.db

Everything stays on this machine, in runs/mlflow.db and runs/mlflow-artifacts. The data comes from
runs.json and the log files, so Modal runs are included and MLflow is never needed to resume.
"""

import argparse
import difflib
import json
import os
import re
import time
from pathlib import Path

from auto_research_jepa.paths import ROOT
from auto_research_jepa.reporting import leaderboard

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

LOSS_LINE = re.compile(r"^step\s+(\d+)\s+([\d.]+)s\s+loss\s+(\S+)", re.M)
SEED_METRICS = (
    "val_acc",
    "train_loss",
    "num_steps",
    "encoder_params_k",
    "peak_memory_mb",
    "total_seconds",
    "gpu_util",
    "gpu_power",
    "paid_seconds",
)


def _log(client, experiment_id, tag, state, entry, folder):
    from mlflow.entities import Metric, Param

    exp_dir = folder / entry["exp"]
    now = int(time.time() * 1000)
    run_id = client.create_run(
        experiment_id,
        run_name=f"{entry['exp']} {entry['title']}",
        tags={
            "exp": entry["exp"],
            "status": entry["status"],
            "verdict": entry["verdict"],
            "mlflow.note.content": entry["hypothesis"],
        },
    ).info.run_id

    params = {
        **state["config"],
        "tag": tag,
        "hardware": state["hardware"],
        "change": entry["title"],
        "built_on": entry["parent"] or "",
    }
    metrics = {
        "seeds_run": len(entry["runs"]),
        "val_acc": entry["score"],
        "gain": entry["gain"],
        "noise_sd": state.get("noise_sd"),
        "agent_cost_usd": entry["cost_usd"],
    }
    for i, result in enumerate(entry["runs"]):
        metrics.update({f"seed{i}/{k}": result.get(k) for k in SEED_METRICS})
    batch = [Metric(k, float(v), now, 0) for k, v in metrics.items() if v is not None]
    for log in sorted(exp_dir.glob("seed*.log")):
        batch += [
            Metric(f"{log.stem}/loss", float(loss), now + int(float(seconds) * 1000), int(step))
            for step, seconds, loss in LOSS_LINE.findall(log.read_text())
        ]
    client.log_batch(run_id, params=[Param(k, str(v)[:500]) for k, v in params.items()])
    for i in range(0, len(batch), 1000):  # the most MLflow takes at once
        client.log_batch(run_id, metrics=batch[i : i + 1000])

    code = exp_dir / "train.py"
    if entry["parent"]:
        old = (folder / entry["parent"] / "train.py").read_text().splitlines(keepends=True)
        diff = difflib.unified_diff(old, code.read_text().splitlines(keepends=True), entry["parent"], entry["exp"])
        client.log_text(run_id, "".join(diff), "change.diff")
    for path in [code, *sorted(exp_dir.glob("seed*.log"))]:
        client.log_artifact(run_id, str(path))
    # Set last: a run without it was cut off and is logged again next time.
    client.set_terminated(run_id, "FAILED" if entry["status"] == "crash" else "FINISHED")


def sync(tag, root=ROOT):
    """Log every finished experiment that is not in MLflow yet or got more seeds. Returns how many."""
    from mlflow import MlflowClient

    runs = Path(root) / "runs"
    folder = runs / tag
    state = json.loads((folder / "runs.json").read_text())
    client = MlflowClient(tracking_uri=f"sqlite:///{runs / 'mlflow.db'}")
    experiment = client.get_experiment_by_name(tag)
    if experiment:
        experiment_id = experiment.experiment_id
    else:
        experiment_id = client.create_experiment(
            tag,
            artifact_location=(runs / "mlflow-artifacts" / tag).as_uri(),
        )

    judged = leaderboard.judge(state)
    current = {e["exp"]: (e["status"], len(e["runs"])) for e in judged}
    present, page = set(), None
    while True:
        found = client.search_runs([experiment_id], page_token=page)
        for run in found:
            logged = run.data.tags["status"], int(run.data.metrics.get("seeds_run", -1))
            if run.info.status == "RUNNING" or logged != current.get(run.data.tags["exp"]):
                client.delete_run(run.info.run_id)
            else:
                present.add(run.data.tags["exp"])
        page = found.token
        if not page:
            break
    missing = [e for e in judged if e["exp"] not in present]
    for entry in missing:
        _log(client, experiment_id, tag, state, entry, folder)
    return len(missing)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    print(f"{sync(p.parse_args().tag)} experiments added to runs/mlflow.db")


if __name__ == "__main__":
    main()
