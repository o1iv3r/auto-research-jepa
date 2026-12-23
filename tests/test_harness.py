"""Fast checks of the fixed parts and the loop. No dataset, no Claude account needed."""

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
import leaderboard
import loop
import modal_runner
import prepare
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
    task.report(None, 0.0)
    assert task.elapsed() == 4 and not task.done()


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
            seeds=2, min_delta=0.01, device="cpu", proposal=None, title="", hypothesis="", modal=False, resume=resume, mlflow=False,
        )
        queue = iter(proposals)
        monkeypatch.setitem(agents.AGENTS, "fake", lambda *_: agents.Proposal(next(queue), "t\tt", "h\nh"))
        lp = loop.Loop(args)

        def experiment(exp_dir, seed):
            code = (exp_dir / "train.py").read_text()
            marker = code.rsplit("# ", 1)[-1].strip() if code != TRAIN_PY else "base"
            acc = scores[marker][seed]
            return None if acc is None else {
                "val_acc": acc, "train_loss": 1.0, "num_steps": 10, "encoder_params_k": 5.0}

        lp.experiment = experiment
        return lp

    return build


def test_loop_keeps_only_real_improvements(make_loop):
    scores = {
        "base": [0.50, 0.50], "lucky": [0.52, 0.49], "worse": [0.49, 0.99],
        "crash": [None, None], "good": [0.55, 0.53],
    }
    codes = [TRAIN_PY + f"# {m}\n" for m in ("lucky", "worse", "crash", "good")] + [TRAIN_PY + "import os\n"]
    lp = make_loop(scores, codes)
    lp.run()
    assert [e["status"] for e in lp.experiments] == ["baseline", "discard", "discard", "crash", "keep", "rejected"]
    assert [len(e["runs"]) for e in lp.experiments] == [2, 2, 1, 0, 2, 0]
    assert lp.state["best"] == "exp_004" and lp.best_scores() == [0.55, 0.53]
    assert (lp.best_dir / "train.py").read_text().endswith("# good\n")


def test_resume_is_explicit_and_needs_the_same_settings(make_loop):
    scores = {"base": [0.5, 0.5], "a": [0.4, 0.4]}
    make_loop(scores, [TRAIN_PY + "# a\n"]).run()
    with pytest.raises(SystemExit, match="--resume"):
        make_loop(scores, []).run()
    again = make_loop(scores, [TRAIN_PY + "# a\n"], resume=True)
    again.run()
    assert [e["exp"] for e in again.experiments] == ["exp_000", "exp_001", "exp_002"]
    other = make_loop(scores, [], resume=True)
    other.config["budget"] = 2
    with pytest.raises(SystemExit, match="not be comparable"):
        other.run()


@pytest.mark.parametrize("stop_at", range(4))
def test_interrupted_loop_ends_like_an_uninterrupted_one(make_loop, stop_at):
    """Stop during any of the four training runs: nothing finished is repeated or asked again."""
    scores = {"base": [0.50, 0.50], "good": [0.55, 0.53]}
    lp = make_loop(scores, [TRAIN_PY + "# good\n"])
    ran, train_one = [], lp.experiment

    def interrupted(exp_dir, seed):
        if len(ran) == stop_at:
            raise KeyboardInterrupt
        ran.append((exp_dir.name, seed))
        return train_one(exp_dir, seed)

    lp.experiment = interrupted
    with pytest.raises(KeyboardInterrupt):
        lp.run()

    # Stopped in the baseline: the agent was not asked yet. Later: its proposal is on record.
    again = make_loop(scores, [TRAIN_PY + "# good\n"] if stop_at < 2 else [], resume=True)
    train_again = again.experiment
    again.experiment = lambda exp_dir, seed: ran.append((exp_dir.name, seed)) or train_again(exp_dir, seed)
    again.run()
    assert ran == [("exp_000", 0), ("exp_000", 1), ("exp_001", 0), ("exp_001", 1)]
    assert [e["status"] for e in again.experiments] == ["baseline", "keep"]
    assert (again.best_dir / "train.py").read_text().endswith("# good\n")
    assert json.loads(again.record_path.read_text()) == again.state


def test_a_crashed_baseline_is_not_kept(make_loop, tmp_path):
    with pytest.raises(SystemExit, match="baseline crashed"):
        make_loop({"base": [None]}, []).run()
    lp = make_loop({"base": [0.5, 0.5]}, [], resume=True)
    lp.run()
    assert [e["status"] for e in lp.experiments] == ["baseline"]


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
    lp = make_loop({"base": [0.5, 0.5]}, [TRAIN_PY + "# a\n"])
    lp.modal = runner
    runner.ledger.max_usd = 1.5 * runner.worst_case   # enough for one seed, not for two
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
    scores = {
        "base": [0.50, 0.50], "good": [0.55, 0.53], "noise": [0.545, 0.54], "bad": [0.30, 0.30], "crash": [None],
    }
    codes = [TRAIN_PY + f"# {m}\n" for m in ("good", "noise", "bad", "crash")] + [TRAIN_PY + "import os\n"]
    lp = make_loop(scores, codes)
    lp.run()
    return lp


def test_judge_compares_with_the_best_at_that_time(finished_loop):
    judged = {e["exp"]: e for e in leaderboard.judge(finished_loop.state)}
    assert [e["verdict"] for e in judged.values()] == [
        "baseline", "kept", "no clear difference", "worse", "crashed", "rejected before training"]
    assert [e["parent"] for e in judged.values()] == [None, "exp_000"] + ["exp_001"] * 4
    assert judged["exp_001"]["gain"] == pytest.approx(0.04)
    assert judged["exp_003"]["gain"] == pytest.approx(-0.24)


def test_leaderboard_shows_every_experiment_but_ranks_only_complete_ones(finished_loop, tmp_path):
    text = (tmp_path / "LEADERBOARD.md").read_text()   # written by the loop itself
    top, rest = text.split("### What worked")
    assert "| 1 | 54.25 |" in top and "| 3 | 50.00 |" in top and "| 4 |" not in top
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
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'runs' / 'mlflow.db'}")
    runs = {r.data.tags["exp"]: r for r in client.search_runs([client.get_experiment_by_name("t").experiment_id])}
    good = runs["exp_001"]
    assert good.data.metrics["val_acc"] == pytest.approx(0.54) and good.data.params["built_on"] == "exp_000"
    curve = client.get_metric_history(good.info.run_id, "seed0/loss")
    assert [(m.step, m.value) for m in curve] == [(50, 0.5), (100, 0.25)]
    assert {f.path for f in client.list_artifacts(good.info.run_id)} == {"train.py", "change.diff", "seed0.log"}
    assert runs["exp_004"].info.status == "FAILED"
