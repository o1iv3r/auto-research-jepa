"""Fast checks of the fixed parts and the loop. No dataset, no Claude account needed."""

import contextlib
import json
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agents
import decide
import leaderboard
import loop
import modal_runner
import prepare
import run
import tracking
import train

CPU = torch.device("cpu")
TRAIN_PY = (ROOT / "train.py").read_text()


def fake_images(n):
    return torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8)


# --- fixed parts ------------------------------------------------------------


def test_views_have_documented_shapes():
    task = prepare.Task(fake_images(40), CPU, 10)
    views = task.views(16, num_global=2, num_local=3)
    assert [tuple(v.shape) for v in views] == [(16, 3, 32, 32)] * 2 + [(16, 3, 16, 16)] * 3
    assert all(torch.isfinite(v).all() for v in views)


def test_every_image_is_seen_once_per_epoch():
    images = torch.arange(20, dtype=torch.uint8).view(20, 1, 1, 1).expand(20, 3, 32, 32)
    task = prepare.Task(images, CPU, 10)
    seen = torch.cat([task._next(5)[:, 0, 0, 0] for _ in range(4)])
    assert sorted(seen.tolist()) == list(range(20))


def test_clock_is_paused_during_report(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(prepare.time, "perf_counter", lambda: now[0])

    def slow_probe(*_):
        now[0] += 100

    task = prepare.Task(fake_images(4), CPU, 10, slow_probe)
    task.start_clock()
    now[0] += 4
    task.report(None, torch.tensor(0.5))
    task.flush(None)
    assert task.elapsed() == 4 and not task.done()


def test_losses_reach_the_harness_in_batches_and_completely():
    batches = []
    task = prepare.Task(fake_images(4), CPU, 1000, lambda t, e, losses, s: batches.append(losses))
    task.start_clock()
    for i in range(prepare.REPORT_STEPS + 3):
        task.report(None, torch.tensor(float(i)) if i % 2 else float(i))   # plain numbers work too
    task.flush(None)
    assert [len(b) for b in batches] == [prepare.REPORT_STEPS, 3]
    assert sum(batches, []) == list(range(prepare.REPORT_STEPS + 3))


def test_gpu_is_not_made_to_wait_every_step(monkeypatch):
    """No GPU here, so this counts the calls that would block on one."""
    waited, synced = [], []

    class Event:
        def record(self):
            self.step = task.steps

        def synchronize(self):
            waited.append(self.step)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synced.append(task.steps))
    task = prepare.Task(fake_images(4), torch.device("cuda"), 1000, lambda *_: None)
    task.start_clock()
    for _ in range(prepare.REPORT_STEPS):
        assert not task.done() and task.progress() < 1
        task.report(None, torch.tensor(1.0))
    assert synced == [prepare.REPORT_STEPS]                                                  # once per report
    assert waited == list(range(1, prepare.REPORT_STEPS + 1 - prepare.MAX_STEPS_AHEAD))      # never more than 2 ahead


def test_gpu_monitor_output():
    text = "90, 36.0, 72.0\n100, 72.00, 72.00\n[N/A], [N/A], 72.0\n80, 5"
    assert run.summarize_gpu(text) == (95.0, 75.0)
    assert run.summarize_gpu("") == (None, None)


class Mean(torch.nn.Module):
    def forward(self, x):
        return x.mean((2, 3))


def test_probe_solves_a_separable_problem_and_is_deterministic():
    y = torch.arange(400) % 10
    x = (y * 25).to(torch.uint8).view(-1, 1, 1, 1).expand(400, 3, 32, 32).clone()
    x[:, 1] = torch.where((y % 2 == 0).view(-1, 1, 1), 200, 20).to(torch.uint8)
    x[:, 2] = (torch.sin(y * 1.0) * 100 + 120).to(torch.uint8).view(-1, 1, 1)
    first = prepare.linear_probe(Mean(), (x, y), (x, y))
    assert first > 0.8
    assert prepare.linear_probe(Mean(), (x, y), (x, y)) == first


@pytest.mark.parametrize("bad", [lambda x: x, lambda x: x.flatten(1), lambda x: x.mean((2, 3)) * float("nan")])
def test_probe_rejects_bad_features(bad):
    encoder = torch.nn.Identity()
    encoder.forward = bad
    with pytest.raises(ValueError):
        prepare.linear_probe(encoder, (fake_images(4), torch.arange(4)), (fake_images(4), torch.arange(4)))


def test_sigreg_prefers_a_gaussian():
    torch.manual_seed(0)
    gauss = torch.randn(1, 2048, 16)
    assert train.sigreg(gauss) < 0.1 * train.sigreg(torch.zeros_like(gauss))
    assert train.sigreg(gauss) < 0.1 * train.sigreg(gauss * 0.3)


# --- rules for candidates ---------------------------------------------------


def test_baseline_passes_the_rules():
    assert loop.check_code(TRAIN_PY) is None


@pytest.mark.parametrize("line", [
    "import prepare", "import os", "from pathlib import Path", "import torchvision",
    "x = open('labels')", "x = torch.load('w.pt')", "x = np.load('train.npz')",
    "def f(task): return task._images", "def f(",
])
def test_shortcuts_are_rejected(line):
    assert loop.check_code(TRAIN_PY + "\n" + line + "\n")


# --- decision rule ----------------------------------------------------------


@pytest.fixture
def make_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "ROOT", tmp_path)
    for name in ("train.py", "prepare.py", "run.py", "program.md"):
        (tmp_path / name).write_text((ROOT / name).read_text())

    def build(scores, proposals, resume=False):
        """scores: {code marker: [score per seed or None]}; proposals: list of code strings."""
        args = SimpleNamespace(
            tag="t", agent="fake", model="m", effort="low", experiments=len(proposals), budget=1,
            baseline=ROOT / "train.py", baseline_seeds=3, recheck_every=100, device="cpu", proposal=None, title="", hypothesis="", modal=False, resume=resume, mlflow=False,
        )
        queue, ran = iter(proposals), []
        monkeypatch.setitem(agents.AGENTS, "fake", lambda *_: agents.Proposal(next(queue), "t\tt", "h\nh"))
        lp = loop.Loop(args)

        def experiment(exp_dir, seed):
            ran.append((exp_dir.name, seed))
            code = (exp_dir / "train.py").read_text()
            marker = code.rsplit("# ", 1)[-1].strip() if code != TRAIN_PY else "base"
            acc = scores[marker][seed]
            return None if acc is None else {
                "val_acc": acc, "train_loss": 1.0, "num_steps": 10, "encoder_params_k": 5.0}

        lp.experiment, lp.ran = experiment, ran
        return lp

    return build


BASE = [0.50, 0.51, 0.49]   # mean 0.50, standard deviation 0.01
GOOD = [0.54, 0.53, 0.53, 0.53, 0.53]


def candidates(*names):
    return [TRAIN_PY + f"# {n}\n" for n in names]


def test_loop_spends_seeds_only_on_promising_ideas(make_loop):
    scores = {
        "base": BASE, "worse": [0.48], "lucky": [0.60, 0.49], "crash": [None],
        "modest": [0.505, 0.53, 0.53, 0.53, 0.53], "close": [0.535, 0.53, 0.53, 0.53, 0.52],
    }
    lp = make_loop(scores, candidates("worse", "lucky", "crash", "modest", "close") + [TRAIN_PY + "import os\n"])
    lp.run()
    assert lp.state["noise_sd"] == pytest.approx(0.01)
    assert [e["status"] for e in lp.experiments] == [
        "baseline", "discard", "discard", "crash", "keep", "discard", "rejected"]
    assert [len(e["runs"]) for e in lp.experiments] == [3, 1, 2, 0, 5, 5, 0]
    # The first seed, 0.505, is not part of the result.
    assert lp.state["best"] == "exp_004" and lp.best_scores() == [0.53] * 4
    assert lp.experiments[4]["gain"] == pytest.approx(0.03)
    assert (lp.best_dir / "train.py").read_text().endswith("# modest\n")


@pytest.mark.parametrize("later, status, best, seeds", [
    ([0.53, 0.52, 0.53, 0.52], "keep", "exp_001", 9),        # holds up: two rounds, then left alone
    ([0.44, 0.43], "dropped", "exp_000", 7),                 # was luck
    ([0.56, 0.52, 0.36, 0.35], "dropped", "exp_000", 9),     # all fresh seeds count together
    ([None, None], "dropped", "exp_000", 5),                 # fails twice
])
def test_kept_changes_are_rechecked(make_loop, later, status, best, seeds):
    scores = {"base": BASE, "good": GOOD + later, **{f"bad{i}": [0.4] for i in range(9)}}
    lp = make_loop(scores, candidates("good", *(f"bad{i}" for i in range(9))))
    lp.args.recheck_every = lp.config["recheck_every"] = 2
    lp.run()
    entry = lp.experiments[1]
    assert (entry["status"], lp.state["best"], len(entry["runs"])) == (status, best, seeds)
    kept_code = "# good\n" if best == "exp_001" else TRAIN_PY[-20:]
    assert (lp.best_dir / "train.py").read_text().endswith(kept_code)
    if status == "dropped" and seeds > 5:
        assert lp.experiments[-1]["parent"] == "exp_000"


def test_resume_is_explicit_and_needs_the_same_settings(make_loop):
    scores = {"base": BASE, "a": [0.4]}
    make_loop(scores, candidates("a")).run()
    with pytest.raises(SystemExit, match="--resume"):
        make_loop(scores, []).run()
    again = make_loop(scores, candidates("a"), resume=True)
    again.run()
    assert [e["exp"] for e in again.experiments] == ["exp_000", "exp_001", "exp_002"]
    other = make_loop(scores, [], resume=True)
    other.config["budget"] = 2
    with pytest.raises(SystemExit, match="not be comparable"):
        other.run()


# Training runs: 3 baseline, 5 for `good`, 1 for each `bad`, and a recheck of `good` in between.
WHOLE = [("exp_000", i) for i in range(3)] + [("exp_001", i) for i in range(5)] + [
    ("exp_002", 0), ("exp_001", 5), ("exp_001", 6), ("exp_003", 0)]


@pytest.mark.parametrize("stop_at", range(len(WHOLE)))
def test_interrupted_loop_ends_like_an_uninterrupted_one(make_loop, stop_at):
    """Stop during any training run: nothing finished is repeated and no proposal is asked for twice."""
    scores = {"base": BASE, "good": GOOD + [0.53, 0.53], "bad": [0.4], "bad2": [0.4]}
    names = ["good", "bad", "bad2"]

    def build(names, resume):
        lp = make_loop(scores, candidates(*names), resume=resume)
        lp.args.recheck_every = lp.config["recheck_every"] = 1
        return lp

    lp = build(names, False)
    train_one = lp.experiment

    def interrupted(exp_dir, seed):
        if len(lp.ran) == stop_at:
            raise KeyboardInterrupt
        return train_one(exp_dir, seed)

    lp.experiment = interrupted
    with pytest.raises(KeyboardInterrupt):
        lp.run()
    asked = len(lp.experiments) - 1
    again = build(names[asked:], True)
    again.run()
    assert lp.ran + again.ran == WHOLE
    assert [e["status"] for e in again.experiments] == ["baseline", "keep", "discard", "discard"]
    assert json.loads(again.record_path.read_text()) == again.state


def test_a_crashed_baseline_is_not_kept(make_loop):
    with pytest.raises(SystemExit, match="baseline crashed"):
        make_loop({"base": [0.5, None]}, []).run()
    lp = make_loop({"base": BASE}, [], resume=True)
    lp.run()
    assert [e["status"] for e in lp.experiments] == ["baseline"]


def test_the_higher_average_wins_without_a_margin(monkeypatch):
    best = [0.5] * 10
    assert decide.passes_screen(0.501, best, sd=0.01) and not decide.passes_screen(0.499, best, sd=0.01)
    assert decide.confirm([0.501] * 4, best, sd=0.01) == "keep"
    assert decide.confirm([0.5] * 4, best, sd=0.01) == "discard"
    assert decide.confirm([0.496], best, sd=0.01) == "more"
    assert decide.confirm([0.494], best, sd=0.01) == "discard"          # clearly behind
    assert decide.confirm([0.496] * 2, best, sd=0.01) == "discard"      # more seeds, less doubt
    monkeypatch.setattr(decide, "STOP_SE", None)
    assert decide.confirm([0.3] * 3, best, sd=0.01) == "more"


# --- agent backends, against local stand-ins --------------------------------


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "train.py").write_text("old")
    (ws / "program.md").write_text("PROGRAM")
    return ws


def install_fake_claude(tmp_path, monkeypatch, body):
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(f"#!{sys.executable}\nimport json, os, sys\n{body}\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(exe.parent))


def test_claude_code_backend(tmp_path, workspace, monkeypatch):
    install_fake_claude(tmp_path, monkeypatch, """
assert "ANTHROPIC_API_KEY" not in os.environ
assert "Bash" not in " ".join(sys.argv)
open("train.py", "w").write("new")
print(json.dumps({"is_error": False, "structured_output": {"title": "T", "hypothesis": "H"}}))""")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-be-used")
    got = agents.claude_code(workspace, "situation", agents.MODEL, "low")
    assert (got.code, got.title, got.hypothesis) == ("new", "T", "H")


def test_claude_code_errors_are_reported(tmp_path, workspace, monkeypatch):
    install_fake_claude(tmp_path, monkeypatch, 'print(json.dumps({"is_error": True, "result": "usage limit"}))')
    with pytest.raises(agents.AgentError, match="usage limit"):
        agents.claude_code(workspace, "s", agents.MODEL, "low")


def serve(status, stop_reason="end_turn"):
    """A local server that speaks just enough of the Messages API streaming format."""
    seen = {}
    answer = json.dumps({"title": "T", "hypothesis": "H", "train_py": "new"})
    events = [
        {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": agents.MODEL, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": answer}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": {"output_tokens": 500}},
        {"type": "message_stop"},
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["body"] = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen["headers"] = {k.lower(): v for k, v in self.headers.items()}
            self.send_response(status)
            self.send_header("content-type", "text/event-stream" if status == 200 else "application/json")
            self.end_headers()
            if status == 200:
                for e in events:
                    self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
            else:
                self.wfile.write(b'{"type": "error", "error": {"type": "x", "message": "nope"}}')

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


@pytest.fixture
def api_env(monkeypatch):
    def use(server):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    return use


def test_api_backend(workspace, api_env):
    server, seen = serve(200)
    api_env(server)
    got = agents.api(workspace, "SITUATION", agents.MODEL, "low")
    server.shutdown()
    assert (got.code, got.title) == ("new", "T")
    assert got.cost_usd == pytest.approx((1000 * 4 + 500 * 20) / 1e6)
    assert "test-key" in str(seen["headers"])
    assert seen["body"]["model"] == agents.MODEL
    prompt = json.dumps(seen["body"]["messages"])
    assert "PROGRAM" in prompt and "SITUATION" in prompt


@pytest.mark.parametrize("status, stop, message", [(401, None, "credentials"), (200, "refusal", "refusal")])
def test_api_errors_are_reported(workspace, api_env, status, stop, message):
    server, _ = serve(status, stop)
    api_env(server)
    with pytest.raises(agents.AgentError, match=message):
        agents.api(workspace, "s", agents.MODEL, "low")
    server.shutdown()


# --- Modal and the spending limit, without a Modal account -------------------


@pytest.fixture
def runner(tmp_path):
    ledger = modal_runner.Ledger(tmp_path / "spend.json", max_usd=1.0)
    return modal_runner.ModalRunner("L4", ledger)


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
    with pytest.raises(modal_runner.RunnerError, match="spending limit"):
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
        now[0] += 30   # container start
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
            now[0] += 2   # the container waits for the next seed and costs money
    assert not open_apps
    runner.run("b", 300, 0, "x")
    assert apps == [[0, 1, 2], [0]]
    assert [r["paid_seconds"] for r in results] == [340, 312, 312]
    assert runner.ledger.spent() == pytest.approx((340 + 312 + 312 + 340) * modal_runner.usd_per_second("L4"), abs=1e-4)

    lp = make_loop({"base": BASE}, [])
    lp.modal = runner
    entered = []

    @contextlib.contextmanager
    def series():
        entered.append(len(lp.ran))
        yield

    monkeypatch.setattr(runner, "series", series)
    lp.run()
    assert entered == [0] and len(lp.ran) == 3


def test_gpu_bench_counts_images(runner, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import gpu_bench

    seen = []

    def execute(code, budget, seed, overrides):
        seen.append(list(overrides))
        return modal_runner.execute(code, budget, seed, overrides, harness=str(ROOT), device="cpu")

    monkeypatch.setattr(runner, "_call", execute)
    runner.ledger.max_usd = 100
    rows = list(gpu_bench.bench(runner, TRAIN_PY, [["BATCH_SIZE=64", "WIDTH=8"], ["NOPE=1"]], 1))
    (_, result, speed, _), failed = rows
    assert speed == pytest.approx(result["num_steps"] * 64 / result["train_seconds"]) and speed > 0
    assert result["gpu_util"] is None and failed[1] is None
    assert gpu_bench.batch_size(TRAIN_PY, []) == 128


def test_interrupted_run_stays_booked_at_worst_case(runner, monkeypatch):
    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "_call", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run("code", 300, 0, "x")
    assert runner.ledger.spent() == pytest.approx(runner.worst_case)


def test_limit_counts_across_restarts_but_only_this_month(runner):
    runner.ledger.book(0.3, "x")
    again = modal_runner.Ledger(runner.ledger.path, max_usd=1.0)
    again._write(again._entries() + [{"time": "2020-01-31T00:00:00+00:00", "usd": 99, "note": "old"}])
    assert again.spent() == pytest.approx(0.3)


def test_loop_stops_before_asking_the_agent_when_money_is_short(make_loop, runner):
    lp = make_loop({"base": BASE}, candidates("a"))
    lp.modal = runner
    runner.ledger.max_usd = (decide.CONFIRM_SEEDS + 0.5) * runner.worst_case   # one seed short
    with pytest.raises(modal_runner.RunnerError):
        lp.run()
    assert [e["exp"] for e in lp.experiments] == ["exp_000"]


def test_time_limits_fit_together():
    longest = modal_runner.MAX_BUDGET * 1.5 + 200
    assert longest < modal_runner.RUN_LIMIT < modal_runner.CALL_LIMIT


@pytest.mark.parametrize("extra, message", [(["--modal"], "--max-usd"), (["--modal", "--max-usd", "5", "--budget", "9999"], "at most")])
def test_modal_needs_a_limit(monkeypatch, capsys, extra, message):
    monkeypatch.setattr(sys, "argv", ["loop.py", "--tag", "t", *extra])
    with pytest.raises(SystemExit):
        loop.main()
    assert message in capsys.readouterr().err


# --- leaderboard and MLflow --------------------------------------------------


@pytest.fixture
def finished_loop(make_loop):
    scores = {"base": BASE, "good": GOOD, "noise": [0.535, 0.53, 0.53, 0.525, 0.525], "bad": [0.30], "crash": [None]}
    lp = make_loop(scores, candidates("good", "noise", "bad", "crash") + [TRAIN_PY + "import os\n"])
    lp.run()
    return lp


def test_judge_compares_with_the_best_at_that_time(finished_loop):
    judged = {e["exp"]: e for e in leaderboard.judge(finished_loop.state)}
    assert [e["verdict"] for e in judged.values()] == [
        "baseline", "kept", "no clear difference", "worse", "crashed", "rejected before training"]
    assert [e["parent"] for e in judged.values()] == [None, "exp_000"] + ["exp_001"] * 4
    assert judged["exp_001"]["gain"] == pytest.approx(0.03)
    assert judged["exp_003"]["gain"] == pytest.approx(-0.23)


def test_leaderboard_shows_every_experiment_but_ranks_only_complete_ones(finished_loop, tmp_path):
    text = (tmp_path / "LEADERBOARD.md").read_text()   # written by the loop itself
    top, rest = text.split("### What worked")
    assert "| 1 | 53.00 | 0.50 | 4 |" in top and "| 2 | 52.75 | 0.50 | 4 |" in top and "| 3 | 50.00 | 0.58 | 3 |" in top and "\n| 4 |" not in top
    assert all(f"t/exp_00{i}" in rest for i in range(1, 6))


def test_different_hardware_is_not_ranked_together(finished_loop):
    other = json.loads(json.dumps(finished_loop.state))
    other["hardware"] = "NVIDIA L4"
    assert leaderboard.render({"a": finished_loop.state, "b": other}).count("### Top 10") == 2


def test_mlflow_gets_each_experiment_once(finished_loop, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    (finished_loop.dir / "exp_001" / "seed0.log").write_text("step     50     2.0s  loss 0.5000\nstep    100     4.0s  loss 0.2500\n")
    assert tracking.sync("t", tmp_path) == 6
    assert tracking.sync("t", tmp_path) == 0
    entry = finished_loop.experiments[1]
    entry["runs"].append({**entry["runs"][-1], "role": "recheck"})
    finished_loop.save()
    assert tracking.sync("t", tmp_path) == 1   # more seeds: replaced, not duplicated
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
