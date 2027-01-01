"""Leaderboard, results page and MLflow."""

import json

import pytest

from auto_research_jepa.paths import ROOT
from auto_research_jepa.reporting import leaderboard, mlflow_log, results_page


def test_judge_compares_with_the_best_at_that_time(finished_loop):
    judged = {e["exp"]: e for e in leaderboard.judge(finished_loop.record.state)}
    assert [e["verdict"] for e in judged.values()] == [
        "baseline",
        "kept",
        "no clear difference",
        "worse",
        "crashed",
        "rejected before training",
    ]
    assert [e["parent"] for e in judged.values()] == [None, "exp_000"] + ["exp_001"] * 4
    assert judged["exp_001"]["gain"] == pytest.approx(0.03)
    assert judged["exp_003"]["gain"] == pytest.approx(-0.23)


def test_leaderboard_shows_every_experiment_but_ranks_only_complete_ones(finished_loop, tmp_path):
    text = (tmp_path / "LEADERBOARD.md").read_text()  # written by the loop itself
    top, rest = text.split("### What worked")
    assert (
        "| 1 | 53.00 | 0.50 | 4 |" in top
        and "| 2 | 52.75 | 0.50 | 4 |" in top
        and "| 3 | 50.00 | 0.58 | 3 |" in top
        and "\n| 4 |" not in top
    )
    assert all(f"t/exp_00{i}" in rest for i in range(1, 6))


def test_different_hardware_is_not_ranked_together(finished_loop):
    other = json.loads(json.dumps(finished_loop.record.state))
    other["hardware"] = "NVIDIA L4"
    assert leaderboard.render({"a": finished_loop.record.state, "b": other}).count("### Top 10") == 2


def page_data(html):
    return json.loads(html.split('<script type="application/json" id="data">')[1].split("</script>")[0])


def test_results_page_has_every_experiment_and_its_code(finished_loop, tmp_path):
    run = page_data((tmp_path / "docs" / "results.html").read_text())["runs"][0]  # written by the loop itself
    entries = {e["exp"]: e for e in run["entries"]}
    assert len(entries) == 6 and run["best"] == "exp_001"
    assert [e["best_after"] for e in entries.values()] == ["exp_000"] + ["exp_001"] * 5
    assert "+# good" in entries["exp_001"]["diff"]
    assert entries["exp_001"]["contribution"] == pytest.approx(0.03) and entries["exp_002"]["contribution"] is None
    # 0.53 four times, 0.53 0.53 0.525 0.525 and the baseline's 0.50 0.51 0.49
    assert run["sd"] == pytest.approx(((0 + 0.000025 + 0.0002) / 8) ** 0.5)
    assert entries["exp_004"]["gain_error"] is None  # crashed


def test_results_page_uses_the_notes_and_escapes_text(finished_loop):
    state = finished_loop.record.state
    state["experiments"][1]["hypothesis"] = "</script><b>"
    notes = {"t": {"exp_001": {"type": "Optimizer", "short": "Good"}}}
    entries = page_data(results_page.render({"t": state}, notes))["runs"][0]["entries"]
    assert (entries[1]["type"], entries[1]["short"]) == ("Optimizer", "Good")
    assert entries[1]["hypothesis"] == "</script><b>"
    assert entries[2]["type"] == results_page.UNSORTED


def test_results_page_leaves_out_the_dry_run(finished_loop):
    state = finished_loop.record.state
    assert [r["tag"] for r in page_data(results_page.render({"dryrun-cpu": state, "t": state}, {}))["runs"]] == ["t"]


def test_every_note_names_a_type_with_a_colour():
    notes = json.loads((ROOT / "results" / "idea_notes.json").read_text())
    page = results_page.TEMPLATE.read_text()
    assert all(f"'{note['type']}'" in page for run in notes.values() for note in run.values())


def test_mlflow_gets_each_experiment_once(finished_loop, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    (finished_loop.record.dir / "exp_001" / "seed0.log").write_text(
        "step     50     2.0s  loss 0.5000\nstep    100     4.0s  loss 0.2500\n"
    )
    assert mlflow_log.sync("t", tmp_path) == 6
    assert mlflow_log.sync("t", tmp_path) == 0
    entry = finished_loop.record.experiments[1]
    entry["runs"].append({**entry["runs"][-1], "role": "recheck"})
    finished_loop.record.save()
    assert mlflow_log.sync("t", tmp_path) == 1  # more seeds: replaced, not duplicated
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'runs' / 'mlflow.db'}")
    runs = {r.data.tags["exp"]: r for r in client.search_runs([client.get_experiment_by_name("t").experiment_id])}
    good = runs["exp_001"]
    assert good.data.metrics["val_acc"] == pytest.approx(0.53) and good.data.params["built_on"] == "exp_000"
    curve = client.get_metric_history(good.info.run_id, "seed0/loss")
    assert [(m.step, m.value) for m in curve] == [(50, 0.5), (100, 0.25)]
    assert {f.path for f in client.list_artifacts(good.info.run_id)} == {"train.py", "change.diff", "seed0.log"}
    assert runs["exp_004"].info.status == "FAILED"


def test_records_of_the_old_rule_are_still_readable():
    state = json.loads((ROOT / "results" / "dryrun-cpu" / "runs.json").read_text())
    judged = leaderboard.judge(state)
    assert [e["verdict"] for e in judged] == ["baseline", "no clear difference", "kept", "no clear difference", "kept"]
    assert sum(e["complete"] for e in judged) == 4


def test_results_page_shows_the_final_check_once_both_sides_exist(finished_loop, tmp_path):
    state, folder = {"t": finished_loop.record.state}, tmp_path / "results" / "confirm"
    folder.mkdir(parents=True)
    (folder / "winner.json").write_text('{"test_acc": 0.9}')
    assert page_data(results_page.render(state, {}, tmp_path))["final"] == []
    (folder / "baseline.json").write_text('{"test_acc": 0.8}')
    final = page_data(results_page.render(state, {}, tmp_path))["final"]
    assert [(f["name"], f["winner"]["test_acc"], f["baseline"]["test_acc"]) for f in final] == [("confirm", 0.9, 0.8)]
