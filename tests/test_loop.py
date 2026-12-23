"""The research loop with a fake agent and a fake trainer."""

import json

import pytest

from auto_research_jepa.research import agents
from auto_research_jepa.research.loop import LoopError
from auto_research_jepa.research.record import RecordError
from auto_research_jepa.research.trainers import LocalTrainer
from helpers import BASE, GOOD, TRAIN_PY, candidates


def test_loop_spends_seeds_only_on_promising_ideas(make_loop):
    scores = {
        "base": BASE,
        "worse": [0.48],
        "lucky": [0.60, 0.49],
        "crash": [None],
        "modest": [0.505, 0.53, 0.53, 0.53, 0.53],
        "close": [0.535, 0.53, 0.53, 0.53, 0.52],
    }
    lp = make_loop(scores, candidates("worse", "lucky", "crash", "modest", "close") + [TRAIN_PY + "import os\n"])
    lp.run()
    assert lp.record.noise_sd == pytest.approx(0.01)
    assert [e["status"] for e in lp.record.experiments] == [
        "baseline",
        "discard",
        "discard",
        "crash",
        "keep",
        "discard",
        "rejected",
    ]
    assert [len(e["runs"]) for e in lp.record.experiments] == [3, 1, 2, 0, 5, 5, 0]
    # The first seed, 0.505, is not part of the result.
    assert lp.record.best == "exp_004" and lp.record.best_scores() == [0.53] * 4
    assert lp.record.experiments[4]["gain"] == pytest.approx(0.03)
    assert (lp.record.best_dir / "train.py").read_text().endswith("# modest\n")


@pytest.mark.parametrize(
    "later, status, best, seeds",
    [
        ([0.53, 0.52, 0.53, 0.52], "keep", "exp_001", 9),  # holds up: two rounds, then left alone
        ([0.44, 0.43], "dropped", "exp_000", 7),  # was luck
        ([0.56, 0.52, 0.36, 0.35], "dropped", "exp_000", 9),  # all fresh seeds count together
        ([None, None], "dropped", "exp_000", 5),  # fails twice
    ],
)
def test_kept_changes_are_rechecked(make_loop, later, status, best, seeds):
    scores = {"base": BASE, "good": GOOD + later, **{f"bad{i}": [0.4] for i in range(9)}}
    lp = make_loop(scores, candidates("good", *(f"bad{i}" for i in range(9))), recheck_every=2)
    lp.run()
    entry = lp.record.experiments[1]
    assert (entry["status"], lp.record.best, len(entry["runs"])) == (status, best, seeds)
    kept_code = "# good\n" if best == "exp_001" else TRAIN_PY[-20:]
    assert (lp.record.best_dir / "train.py").read_text().endswith(kept_code)
    if status == "dropped" and seeds > 5:
        assert lp.record.experiments[-1]["parent"] == "exp_000"


def test_resume_is_explicit_and_needs_the_same_settings(make_loop):
    scores = {"base": BASE, "a": [0.4]}
    make_loop(scores, candidates("a")).run()
    with pytest.raises(RecordError, match="--resume"):
        make_loop(scores, []).run()
    again = make_loop(scores, candidates("a"), resume=True)
    again.run()
    assert [e["exp"] for e in again.record.experiments] == ["exp_000", "exp_001", "exp_002"]
    other = make_loop(scores, [], resume=True)
    other.record.config["budget"] = 2
    with pytest.raises(RecordError, match="not be comparable"):
        other.run()


# Training runs: 3 baseline, 5 for `good`, 1 for each `bad`, and a recheck of `good` in between.
WHOLE = (
    [("exp_000", i) for i in range(3)]
    + [("exp_001", i) for i in range(5)]
    + [("exp_002", 0), ("exp_001", 5), ("exp_001", 6), ("exp_003", 0)]
)


@pytest.mark.parametrize("stop_at", range(len(WHOLE)))
def test_interrupted_loop_ends_like_an_uninterrupted_one(make_loop, stop_at):
    """Stop during any training run: nothing finished is repeated and no proposal is asked for twice."""
    scores = {"base": BASE, "good": GOOD + [0.53, 0.53], "bad": [0.4], "bad2": [0.4]}
    names = ["good", "bad", "bad2"]

    def build(names, resume):
        return make_loop(scores, candidates(*names), resume=resume, recheck_every=1)

    lp = build(names, False)
    train_one = lp.trainer.train

    def interrupted(exp_dir, seed):
        if len(lp.trainer.ran) == stop_at:
            raise KeyboardInterrupt
        return train_one(exp_dir, seed)

    lp.trainer.train = interrupted
    with pytest.raises(KeyboardInterrupt):
        lp.run()
    asked = len(lp.record.experiments) - 1
    again = build(names[asked:], True)
    again.run()
    assert lp.trainer.ran + again.trainer.ran == WHOLE
    assert [e["status"] for e in again.record.experiments] == ["baseline", "keep", "discard", "discard"]
    assert json.loads(again.record.path.read_text()) == again.record.state


def test_a_crashed_baseline_is_not_kept(make_loop):
    with pytest.raises(LoopError, match="baseline crashed"):
        make_loop({"base": [0.5, None]}, []).run()
    lp = make_loop({"base": BASE}, [], resume=True)
    lp.run()
    assert [e["status"] for e in lp.record.experiments] == ["baseline"]


def test_agent_sees_the_benchmark_and_only_its_train_py_comes_back(make_loop, monkeypatch):
    seen = {}

    def agent(workspace, situation, *_):
        seen.update({str(p.relative_to(workspace)): p.read_text() for p in workspace.rglob("*") if p.is_file()})
        seen["situation"] = situation
        return agents.Proposal(candidates("a")[0], "t", "h")

    lp = make_loop({"base": BASE, "a": [0.4]}, candidates("a"))
    monkeypatch.setitem(agents.AGENTS, "fake", agent)
    lp.run()
    assert {"program.md", "train.py", "results.tsv", "benchmark/task.py", "benchmark/probe.py"} <= set(seen)
    assert "val_acc 0.5000" in seen["situation"]
    assert not (lp.record.dir / "exp_001" / "workspace").exists()


def test_local_trainer_runs_the_benchmark(tmp_path, tiny_dataset):
    # A tiny model: one step of the real one can overrun this budget on a slow CPU.
    small = TRAIN_PY.replace("WIDTH = 32", "WIDTH = 8").replace("BATCH_SIZE = 128", "BATCH_SIZE = 16")
    assert small != TRAIN_PY
    (tmp_path / "train.py").write_text(small)
    result = LocalTrainer(budget=1, device="cpu").train(tmp_path, seed=3)
    assert result, (tmp_path / "seed3.log").read_text()
    assert result["seed"] == 3 and result["num_steps"] > 0
    assert (tmp_path / "seed3.log").read_text().startswith("step")
    (tmp_path / "train.py").write_text("def train(task): raise ValueError('broken')")
    assert LocalTrainer(budget=1, device="cpu").train(tmp_path, seed=4) is None
    assert "broken" in (tmp_path / "seed4.log").read_text()
