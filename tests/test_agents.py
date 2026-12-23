"""Both ways to call Claude, against local stand-ins."""

import json
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from auto_research_jepa.research import agents


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "train.py").write_text("old")
    (ws / "program.md").write_text("PROGRAM")
    (ws / "benchmark").mkdir()
    (ws / "benchmark" / "task.py").write_text("BENCHMARK")
    return ws


def install_fake_claude(tmp_path, monkeypatch, body):
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(f"#!{sys.executable}\nimport json, os, sys\n{body}\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(exe.parent))


def test_claude_code_backend(tmp_path, workspace, monkeypatch):
    install_fake_claude(
        tmp_path,
        monkeypatch,
        """
assert "ANTHROPIC_API_KEY" not in os.environ
assert "Bash" not in " ".join(sys.argv)
open("train.py", "w").write("new")
print(json.dumps({"is_error": False, "structured_output": {"title": "T", "hypothesis": "H"}}))""",
    )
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
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": agents.MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": answer}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 500},
        },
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
    assert "PROGRAM" in prompt and "BENCHMARK" in prompt and "SITUATION" in prompt


@pytest.mark.parametrize("status, stop, message", [(401, None, "credentials"), (200, "refusal", "refusal")])
def test_api_errors_are_reported(workspace, api_env, status, stop, message):
    server, _ = serve(status, stop)
    api_env(server)
    with pytest.raises(agents.AgentError, match=message):
        agents.api(workspace, "s", agents.MODEL, "low")
    server.shutdown()
