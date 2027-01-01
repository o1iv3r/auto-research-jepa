"""Modal and the spending limit, without a Modal account."""

import contextlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import gpu_bench
from auto_research_jepa.cloud import long_run, modal_runner
from auto_research_jepa.cloud.ledger import Ledger, RunnerError
from auto_research_jepa.paths import BENCHMARK
from auto_research_jepa.research import cli, keep_rule
from auto_research_jepa.research.trainers import ModalTrainer
from helpers import BASE, TRAIN_PY, candidates


def funded(trainer, runner):
    """The fake trainer with the containers and the spending limit of the real one."""
    modal_trainer = ModalTrainer(1, runner)
    trainer.series, trainer.check_funds = modal_trainer.series, modal_trainer.check_funds
    return trainer


def test_spending_never_passes_the_limit(runner, monkeypatch):
    """Even if every run costs its worst case, the total stays below the limit."""
    now = [0.0]
    monkeypatch.setattr(modal_runner.time, "monotonic", lambda: now[0])
    calls = []

    def call(*_):
        calls.append(1)
        now[0] += modal_runner.CALL_LIMIT
        return {"log": "ok", "result": '{"val_acc": 0.5}'}

    monkeypatch.setattr(runner, "_call", call)
    with pytest.raises(RunnerError, match="spending limit"):
        for _ in range(100):
            runner.run("code", 300, 0, "x")
    assert len(calls) == int(1.0 / runner.worst_case) and runner.ledger.spent() <= 1.0


def test_seeds_of_one_experiment_share_a_container_but_experiments_do_not(make_loop, runner, monkeypatch):
    now, apps, open_apps = [0.0], [], []
    monkeypatch.setattr(modal_runner.time, "monotonic", lambda: now[0])

    @contextlib.contextmanager
    def app_run():
        apps.append([])
        open_apps.append(1)
        now[0] += 30  # container start
        yield
        open_apps.pop()

    class Call:
        def get(self, timeout):
            now[0] += 310
            return {"log": "", "result": '{"val_acc": 0.5, "train_seconds": 300}'}

    class Function:
        def spawn(self, code, budget, seed, overrides):
            apps[-1].append(seed)
            return Call()

    monkeypatch.setattr(modal_runner.app, "run", app_run)
    monkeypatch.setitem(modal_runner.FUNCTIONS, "L4", Function())
    runner.ledger.max_usd = 100
    results = []
    with runner.series():
        for seed in range(3):
            results.append(runner.run("a", 300, seed, "x")[0])
            now[0] += 2  # the container waits for the next seed and costs money
    assert not open_apps
    runner.run("b", 300, 0, "x")
    assert apps == [[0, 1, 2], [0]]
    assert [r["paid_seconds"] for r in results] == [340, 312, 312]
    assert runner.ledger.spent() == pytest.approx((340 + 312 + 312 + 340) * modal_runner.usd_per_second("L4"), abs=1e-4)

    lp = make_loop({"base": BASE}, [])
    lp.trainer = funded(lp.trainer, runner)
    entered = []

    @contextlib.contextmanager
    def series():
        entered.append(len(lp.trainer.ran))
        yield

    monkeypatch.setattr(runner, "series", series)
    lp.run()
    assert entered == [0] and len(lp.trainer.ran) == 3


def test_gpu_bench_counts_images(runner, tiny_dataset, monkeypatch):
    seen = []

    def execute(code, budget, seed, overrides):
        seen.append(list(overrides))
        return modal_runner.execute(code, budget, seed, overrides, device="cpu")

    monkeypatch.setattr(runner, "_call", execute)
    runner.ledger.max_usd = 100
    rows = list(gpu_bench.bench(runner, TRAIN_PY, [["BATCH_SIZE=64", "WIDTH=8"], ["NOPE=1"]], 1))
    (_, result, speed, _), failed = rows
    assert speed == pytest.approx(result["num_steps"] * 64 / result["train_seconds"]) and speed > 0
    assert result["gpu_util"] is None and failed[1] is None
    assert gpu_bench.batch_size(TRAIN_PY, []) == 128


class QueuedCall:
    """Waits in the queue for `queue` seconds, then runs for 40."""

    def __init__(self, now, queue):
        self.now, self.start = now, now[0] + queue

    def get(self, timeout):
        self.now[0] += min(timeout, max(0, self.start + 40 - self.now[0]))
        if self.now[0] < self.start + 40:
            raise TimeoutError
        return {"log": "", "result": '{"val_acc": 0.5}', "seconds": 38}


@pytest.fixture
def queue(runner, monkeypatch):
    """Sets how long the next call waits for a GPU, and returns the fake clock."""
    now, calls = [0.0], []
    monkeypatch.setattr(modal_runner.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(modal_runner.app, "run", contextlib.nullcontext)

    def build(seconds):
        class Function:
            def spawn(self, *_):
                calls.append(QueuedCall(now, seconds))
                return calls[-1]

            def get_current_stats(self):
                waiting = now[0] < calls[-1].start
                return SimpleNamespace(backlog=int(waiting), num_total_runners=int(not waiting))

        monkeypatch.setitem(modal_runner.FUNCTIONS, "L4", Function())
        return now

    return build


def test_waiting_for_a_gpu_is_shown_and_not_paid(runner, queue, capsys):
    queue(400)
    result, _ = runner.run("code", 30, 0, "x")
    longest = 40 + modal_runner.QUEUE_MARGIN + modal_runner.POLL_SECONDS
    assert 40 <= result["paid_seconds"] <= longest
    assert runner.ledger.spent() <= longest * modal_runner.usd_per_second("L4") + 1e-5
    assert "waiting for a free L4" in capsys.readouterr().err


def test_only_the_wait_is_free_if_modal_replaces_the_container(runner, queue, monkeypatch):
    """A container runs for 100 s and is lost, the next one comes 200 s later and runs for 40 s."""
    now = queue(300)
    monkeypatch.setattr(runner, "_has_no_container", lambda: 100 <= now[0] < 300)
    paid = runner.run("code", 30, 0, "x")[0]["paid_seconds"]
    assert 140 <= paid <= 140 + modal_runner.QUEUE_MARGIN + 2 * modal_runner.POLL_SECONDS


def test_time_in_the_container_is_paid_even_if_modal_reports_no_container(runner, queue, monkeypatch):
    queue(0)
    monkeypatch.setattr(runner, "_has_no_container", lambda: True)
    monkeypatch.setattr(modal_runner, "QUEUE_MARGIN", 0)
    assert runner.run("code", 30, 0, "x")[0]["paid_seconds"] >= 38


def test_no_free_gpu_costs_almost_nothing(runner, queue):
    now = queue(10**6)
    with pytest.raises(RunnerError, match="no L4 was free"):
        runner.run("code", 30, 0, "x")
    assert now[0] == modal_runner.CALL_LIMIT
    assert runner.ledger.spent() <= modal_runner.QUEUE_MARGIN * modal_runner.usd_per_second("L4") + 1e-5


@pytest.mark.parametrize("wait, in_queue", [(10**6, True), (0, False)])
def test_ctrl_c_costs_the_worst_case_only_with_a_container(runner, queue, monkeypatch, wait, in_queue):
    now = queue(wait)
    original = QueuedCall.get

    def get(self, timeout):
        if now[0] >= 20:
            raise KeyboardInterrupt
        return original(self, timeout)

    monkeypatch.setattr(QueuedCall, "get", get)
    with pytest.raises(KeyboardInterrupt):
        runner.run("code", 30, 0, "x")
    expected = 20 * modal_runner.usd_per_second("L4") if in_queue else runner.worst_case
    assert runner.ledger.spent() == pytest.approx(expected, abs=1e-5)


def test_interrupted_run_stays_booked_at_worst_case(runner, monkeypatch):
    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "_call", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run("code", 300, 0, "x")
    assert runner.ledger.spent() == pytest.approx(runner.worst_case)


def test_limit_counts_across_restarts_but_only_this_month(runner):
    runner.ledger.book(0.3, "x")
    again = Ledger(runner.ledger.path, max_usd=1.0)
    again._write(again._entries() + [{"time": "2020-01-31T00:00:00+00:00", "usd": 99, "note": "old"}])
    assert again.spent() == pytest.approx(0.3)


def test_loop_stops_before_asking_the_agent_when_money_is_short(make_loop, runner):
    lp = make_loop({"base": BASE}, candidates("a"))
    lp.trainer = funded(lp.trainer, runner)
    runner.ledger.max_usd = (keep_rule.CONFIRM_SEEDS + 0.5) * runner.worst_case  # one seed short
    with pytest.raises(RunnerError):
        lp.run()
    assert [e["exp"] for e in lp.record.experiments] == ["exp_000"]


def test_time_limits_fit_together():
    longest = modal_runner.MAX_BUDGET * 1.5 + 200
    assert longest < modal_runner.RUN_LIMIT < modal_runner.CALL_LIMIT


@pytest.mark.parametrize(
    "extra, message", [(["--modal"], "--max-usd"), (["--modal", "--max-usd", "5", "--budget", "9999"], "at most")]
)
def test_modal_needs_a_limit(monkeypatch, capsys, extra, message):
    monkeypatch.setattr(sys, "argv", ["jepa-loop", "--tag", "t", *extra])
    with pytest.raises(SystemExit):
        cli.main()
    assert message in capsys.readouterr().err


def test_modal_trainer_writes_the_same_files_as_the_local_one(runner, tmp_path, monkeypatch):
    (tmp_path / "train.py").write_text("code")
    monkeypatch.setattr(runner, "_call", lambda *_: {"log": "LOG", "result": '{"val_acc": 0.5}'})
    trainer = ModalTrainer(300, runner)
    assert trainer.train(tmp_path, 0)["val_acc"] == 0.5
    assert (tmp_path / "seed0.log").read_text() == "LOG"
    assert json.loads((tmp_path / "seed0.json").read_text())["val_acc"] == 0.5
    monkeypatch.setattr(runner, "_call", lambda *_: {"log": "BROKEN", "result": None})
    assert trainer.train(tmp_path, 1) is None and not (tmp_path / "seed1.json").exists()


def test_data_download_runs_without_the_package(tmp_path):
    """The Modal image runs data.py alone, before the rest of the package is there."""
    shutil.copy(BENCHMARK / "data.py", tmp_path)
    code = "import sys, data; assert not any(m.startswith('auto_research_jepa') for m in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)


def test_parallel_runs_do_not_lose_bookings(tmp_path):
    def book_and_correct(i):
        ledger = Ledger(tmp_path / "spend.json", 100)  # one per run, like separate processes
        ledger.correct(ledger.book(1.0, str(i)), 0.01 * i)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(book_and_correct, range(40)))
    entries = json.loads((tmp_path / "spend.json").read_text())
    assert {e["note"]: e["usd"] for e in entries} == {str(i): round(0.01 * i, 5) for i in range(40)}


def test_early_stopping_keeps_the_best_encoder(monkeypatch):
    accuracies = iter([0.5, 0.7, 0.6, 0.6, 0.9])
    monkeypatch.setattr("auto_research_jepa.benchmark.probe.linear_probe", lambda *_: next(accuracies))
    monitor = long_run.Monitor(SimpleNamespace(), None, None, budget=100, probes=10, patience=0.2)
    task = SimpleNamespace(steps=1)
    with pytest.raises(long_run.EarlyStop):
        for t in range(5, 101, 5):
            monitor.on_report(task, {"t": t}, [], t)
    assert monitor.best == (0.7, 20, {"t": 20}) and monitor.curve[-1][0] == 40


def test_long_run_returns_the_weights_in_pieces(tmp_path, monkeypatch):
    weights = bytes(range(256)) * 10
    monkeypatch.setattr(long_run, "CHUNK", 1000)
    monkeypatch.setattr(long_run, "WEIGHTS", tmp_path / "encoder.pt")
    monkeypatch.setattr(long_run, "train_long", lambda *_: {"result": {"test_acc": 0.5}, "weights": weights})

    class Function:
        def spawn(self, *args):
            return SimpleNamespace(get=lambda timeout: long_run.work(*args))

    monkeypatch.setattr(long_run, "FUNCTIONS", (None, Function()))
    ledger = Ledger(tmp_path / "spend.json", 10)
    answer = long_run.run_on_modal(1, "code", 100, 0, 3, 0.5, ledger, "x")
    assert answer["weights"] == weights and answer["result"]["test_acc"] == 0.5
    assert ledger.spent() < long_run.worst_case(100)
