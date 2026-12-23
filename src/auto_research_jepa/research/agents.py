"""
Two ways to ask Claude for the next experiment. Both get the same workspace directory and
return a Proposal; the loop does the rest and never lets the agent run code itself.

    claude-code   `claude -p` (headless Claude Code), billed to your Claude subscription
    api           one Claude API call through the Anthropic SDK, billed to your API key
"""

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

MODEL = "claude-opus-5-6"
AGENT_TIMEOUT = 1800
CONTEXT_FILES = ["program.md", "benchmark/*.py", "train.py", "results.tsv", "last_run.log"]

META = {
    "title": {"type": "string", "description": "The change in at most 12 words, no tabs or newlines"},
    "hypothesis": {"type": "string", "description": "What should improve and why, in one or two sentences"},
}


class AgentError(RuntimeError):
    """The agent gave no usable proposal."""


@dataclass
class Proposal:
    code: str
    title: str
    hypothesis: str
    cost_usd: float | None = None


def _schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def claude_code(workspace: Path, situation: str, model: str, effort: str) -> Proposal:
    """Headless Claude Code edits train.py in the workspace. It has file tools only, no shell."""
    prompt = (
        "Follow program.md. Read results.tsv, train.py and the files in benchmark/, then edit train.py "
        f"for exactly one new experiment.\n\n{situation}"
    )
    command = [
        "claude",
        "-p",
        prompt,
        "--model",
        model,
        "--effort",
        effort,
        "--restricted",
        "--strict-mcp-config",
        "--tools",
        "Read,Edit,Write,Glob,Grep",
        "--permission-mode",
        "acceptEdits",
        "--permission-prompts",
        "none",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(_schema(META)),
    ]
    # In -p mode an API key in the environment wins over the subscription login. Drop it, so
    # this agent never bills API credits by accident. Use the `api` agent for that.
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    try:
        done = subprocess.run(
            command,
            cwd=workspace,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=AGENT_TIMEOUT,
        )
    except FileNotFoundError:
        raise AgentError("`claude` not found. Install Claude Code: https://code.claude.com/docs/en/setup")
    except subprocess.TimeoutExpired:
        raise AgentError(f"claude did not finish within {AGENT_TIMEOUT}s")
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise AgentError(f"claude exited with {done.returncode}: {(done.stderr or done.stdout)[-500:]}")
    if reply.get("is_error"):
        raise AgentError(f"claude: {reply.get('result')}")
    meta = reply.get("structured_output")
    if not meta:
        raise AgentError("claude returned no structured output")
    # No cost here: the CLI's figure is an API-price estimate, not something a subscription pays.
    return Proposal((workspace / "train.py").read_text(), meta["title"], meta["hypothesis"])


# USD per million tokens (input, output) for the cost column. Check current prices at
# https://claude.com/pricing#api before relying on it.
PRICES = {"claude-opus-5-6": (4.0, 20.0), "claude-sonnet-5-6": (2.0, 10.0)}


def api(workspace: Path, situation: str, model: str, effort: str) -> Proposal:
    """One Messages API call that returns the complete new train.py."""
    import anthropic

    files = "\n\n".join(
        f'<file name="{path.relative_to(workspace)}">\n{path.read_text()}\n</file>'
        for pattern in CONTEXT_FILES
        for path in sorted(workspace.glob(pattern))
    )
    schema = _schema({**META, "train_py": {"type": "string", "description": "The complete new train.py"}})
    try:
        # Reads ANTHROPIC_API_KEY, or an `ant auth login` profile.
        client = anthropic.Anthropic()
        with client.beta.messages.stream(
            model=model,
            max_tokens=64000,
            system="You are the research agent described in program.md. You have no tools: "
            "return the complete new train.py for exactly one new experiment.",
            messages=[{"role": "user", "content": f"{files}\n\n{situation}"}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise AgentError("the API rejected the credentials. Check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError as e:
        raise AgentError(f"API rate or spend limit: {e.message}")
    except anthropic.APIStatusError as e:
        raise AgentError(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError as e:
        raise AgentError(f"could not reach the API: {e}")
    except anthropic.AnthropicError as e:
        raise AgentError(f"no usable credentials, set ANTHROPIC_API_KEY ({e})")
    if message.stop_reason != "end_turn":
        raise AgentError(f"no usable answer, stop_reason is {message.stop_reason}")
    try:
        reply = json.loads("".join(b.text for b in message.content if b.type == "text"))
        code, title, hypothesis = reply["train_py"], reply["title"], reply["hypothesis"]
    except (json.JSONDecodeError, KeyError) as e:
        raise AgentError(f"answer does not match the schema: {e!r}")
    cost = None
    if model in PRICES:
        price_in, price_out = PRICES[model]
        cost = (message.usage.input_tokens * price_in + message.usage.output_tokens * price_out) / 1e6
    return Proposal(code, title, hypothesis, cost)


AGENTS = {"claude-code": claude_code, "api": api}
