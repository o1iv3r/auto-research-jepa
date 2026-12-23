"""
Run experiments on a Modal GPU, with a spending limit that is checked before every run.

Used by `loop.py --modal --max-usd 20`. Only run.py, prepare.py and the candidate train.py go to
Modal. The container has no network, no secrets and no access to your Modal account.

The limit here is the second brake. The first is the workspace budget you set at
https://modal.com/settings/usage, which Modal enforces even if this code is wrong.
"""

import contextlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
CPU_CORES = 2
MEMORY_MB = 8192
MAX_BUDGET = 600       # longest training budget per run, in seconds
RUN_LIMIT = 1200       # Modal kills a run after this many seconds
STARTUP_LIMIT = 300    # and a container that has not started after this many
IDLE_LIMIT = 10        # a container that waited this long for the next seed is stopped
CALL_LIMIT = RUN_LIMIT + STARTUP_LIMIT   # we cancel after this, whatever happened

# USD per second, from https://modal.com/pricing on 2026-12-22. Check them now and then.
GPU_PRICES = {"L4": 0.000206, "A10": 0.000275}
CPU_PRICE = 0.0000131      # per physical core
MEMORY_PRICE = 0.00000222  # per GiB


class RunnerError(RuntimeError):
    """The run could not be carried out for a reason unrelated to the candidate."""


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(ROOT))
    .env({"JEPA_CACHE": "/data"})
    .add_local_file(ROOT / "prepare.py", "/harness/prepare.py", copy=True)
    .run_commands("cd /harness && python prepare.py")
    .add_local_file(ROOT / "run.py", "/harness/run.py")
)
app = modal.App("auto-research-jepa", image=image)

LIMITS = dict(
    cpu=(CPU_CORES, CPU_CORES),
    memory=(MEMORY_MB, MEMORY_MB),
    timeout=RUN_LIMIT,
    startup_timeout=STARTUP_LIMIT,
    retries=0,
    max_containers=1,
    scaledown_window=IDLE_LIMIT,
    block_network=True,
    restrict_modal_access=True,
    allow_pickle=False,
)


def execute(code, budget, seed, overrides=(), harness="/harness", device="cuda"):
    """Runs inside the container: one run.py process, its log and its result."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        train, out = Path(tmp) / "train.py", Path(tmp) / "result.json"
        train.write_text(code)
        command = [sys.executable, f"{harness}/run.py", "--train", str(train), "--budget", str(budget),
                   "--seed", str(seed), "--device", device, "--json", str(out)]
        command += [part for item in overrides for part in ("--set", item)]
        try:
            done = subprocess.run(command, cwd=harness, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=budget * 1.5 + 200)
            log, ok = done.stdout, done.returncode == 0 and out.exists()
        except subprocess.TimeoutExpired as e:
            text = e.stdout or ""
            text = text.decode(errors="replace") if isinstance(text, bytes) else text
            log, ok = text + "\nkilled: timeout\n", False
        return {"log": log, "result": out.read_text() if ok else None}


@app.function(gpu="L4", **LIMITS)
def run_l4(code: str, budget: float, seed: int, overrides: list[str]):
    return execute(code, budget, seed, overrides)


@app.function(gpu="A10", **LIMITS)
def run_a10(code: str, budget: float, seed: int, overrides: list[str]):
    return execute(code, budget, seed, overrides)


FUNCTIONS = {"L4": run_l4, "A10": run_a10}


def usd_per_second(gpu):
    return GPU_PRICES[gpu] + CPU_CORES * CPU_PRICE + MEMORY_MB / 1024 * MEMORY_PRICE


class Ledger:
    """
    Spending of the current calendar month (UTC) across all tags, in one JSON file.

    A run is booked at its worst case before it starts and corrected afterwards, so a crash or
    Ctrl-C in between counts too much, never too little.
    """

    def __init__(self, path, max_usd):
        self.path, self.max_usd = Path(path), max_usd

    def _entries(self):
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def spent(self):
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        return sum(e["usd"] for e in self._entries() if e["time"].startswith(month))

    def check(self, usd):
        if self.spent() + usd > self.max_usd:
            raise RunnerError(
                f"spending limit: ${self.spent():.2f} of ${self.max_usd:.2f} used this month, "
                f"and the next step could cost up to ${usd:.2f}"
            )

    def book(self, usd, note):
        self.check(usd)
        entries = self._entries()
        entries.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "usd": usd, "note": note})
        self._write(entries)
        return len(entries) - 1

    def correct(self, index, usd):
        entries = self._entries()
        entries[index]["usd"] = round(usd, 5)
        self._write(entries)

    def _write(self, entries):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, indent=1) + "\n")
        tmp.replace(self.path)


class ModalRunner:
    def __init__(self, gpu, ledger):
        self.gpu, self.ledger = gpu, ledger
        self.worst_case = (CALL_LIMIT + IDLE_LIMIT) * usd_per_second(gpu)
        self._stack = None       # open during a series
        self._app_open = False
        self._last_end = None    # end of the previous run of the series

    @contextlib.contextmanager
    def series(self):
        """
        Runs inside this block share one container, so only the first pays for its start.

        Use it for several seeds of the same code only: the next candidate must not find anything
        the previous one left behind. Leaving the block stops the app and with it the container.
        """
        try:
            with contextlib.ExitStack() as self._stack:
                yield
        finally:
            self._stack, self._app_open, self._last_end = None, False, None

    def _call(self, code, budget, seed, overrides):
        """Run on Modal. Returns the container's answer, or None if it hit the time limit."""
        if not self._app_open:
            self._stack.enter_context(app.run())
            self._app_open = True
        call = FUNCTIONS[self.gpu].spawn(code, budget, seed, list(overrides))
        try:
            return call.get(timeout=CALL_LIMIT)
        except modal.exception.FunctionTimeoutError:
            return None
        except (TimeoutError, modal.exception.TimeoutError):
            raise RunnerError(f"no answer from Modal within {CALL_LIMIT}s, maybe no {self.gpu} was free")

    def run(self, code, budget, seed, note, overrides=()):
        if self._stack is None:
            with self.series():
                return self._run(code, budget, seed, note, overrides)
        return self._run(code, budget, seed, note, overrides)

    def _run(self, code, budget, seed, note, overrides):
        """Returns (result dict or None if the candidate failed, log text)."""
        entry = self.ledger.book(self.worst_case, note)
        started = time.monotonic()
        if self._last_end is not None:   # the container also cost money while it waited for this run
            started = max(self._last_end, started - IDLE_LIMIT)
        try:
            answer = self._call(code, budget, seed, overrides)
        except modal.exception.AuthError as e:
            self.ledger.correct(entry, 0.0)   # nothing was started
            raise RunnerError(f"not logged in to Modal, run `uv run modal setup` ({e})")
        except (modal.exception.Error, OSError) as e:
            raise RunnerError(f"Modal: {type(e).__name__}: {e}")
        # Wall clock includes queueing and startup, so this is an upper estimate.
        self._last_end = time.monotonic()
        paid = self._last_end - started
        self.ledger.correct(entry, paid * usd_per_second(self.gpu))
        if answer is None:
            return None, "killed: Modal time limit\n"
        result = json.loads(answer["result"]) if answer["result"] else None
        if result:
            result["paid_seconds"] = round(paid, 1)
        return result, answer["log"]
