"""
Run experiments on a Modal GPU, with a spending limit that is checked before every run.

Used by `jepa-loop --modal --max-usd 20`. Only this package and the candidate train.py go to Modal,
no run records. The container has no network, no secrets and no access to your Modal account.

The limit here is the second brake. The first is the workspace budget you set at
https://modal.com/settings/usage, which Modal enforces even if this code is wrong.
"""

import contextlib
import json
import sys
import time
from pathlib import Path

import modal

from auto_research_jepa.cloud.ledger import RunnerError
from auto_research_jepa.paths import BENCHMARK, PACKAGE, ROOT

CPU_CORES = 2
MEMORY_MB = 8192
MAX_BUDGET = 600  # longest training budget per run, in seconds
RUN_LIMIT = 1200  # Modal kills a run after this many seconds
STARTUP_LIMIT = 300  # and a container that has not started after this many
IDLE_LIMIT = 10  # a container that waited this long for the next seed is stopped
CALL_LIMIT = RUN_LIMIT + STARTUP_LIMIT  # we cancel after this, whatever happened
POLL_SECONDS = 5  # how often we ask whether the run is done, or still waits for a GPU
QUEUE_MARGIN = 30  # the end of the wait counts as paid, because Modal may report a new container late

# USD per second, from https://modal.com/pricing on 2026-12-22. Check them now and then.
GPU_PRICES = {"L4": 0.000206, "A10": 0.000275}
CPU_PRICE = 0.0000131  # per physical core
MEMORY_PRICE = 0.00000222  # per GiB


image = (
    modal.Image.debian_slim(python_version="3.12")
    # The CUDA build of PyTorch. The project's default is the CPU build, see pyproject.toml.
    .uv_sync(str(ROOT), groups=["gpu"], extra_options="--no-group cpu --no-group dev")
    .env({"JEPA_CACHE": "/data"})
    # Only data.py goes in before the download, so that other changes do not repeat it.
    .add_local_file(BENCHMARK / "data.py", "/build/data.py", copy=True)
    .run_commands("python /build/data.py")
    .add_local_python_source(PACKAGE.name)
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


def execute(code, budget, seed, overrides=(), device="cuda"):
    """Runs inside the container: one benchmark process, its log and its result."""
    import subprocess
    import sys
    import tempfile

    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        train, out = Path(tmp) / "train.py", Path(tmp) / "result.json"
        train.write_text(code)
        command = [
            sys.executable,
            "-m",
            "auto_research_jepa.benchmark.run",
            "--train",
            str(train),
            "--budget",
            str(budget),
            "--seed",
            str(seed),
            "--device",
            device,
            "--json",
            str(out),
        ]
        command += [part for item in overrides for part in ("--set", item)]
        try:
            done = subprocess.run(
                command,
                cwd=PACKAGE.parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=budget * 1.5 + 200,
            )
            log, ok = done.stdout, done.returncode == 0 and out.exists()
        except subprocess.TimeoutExpired as e:
            text = e.stdout or ""
            text = text.decode(errors="replace") if isinstance(text, bytes) else text
            log, ok = text + "\nkilled: timeout\n", False
        return {"log": log, "result": out.read_text() if ok else None, "seconds": time.monotonic() - started}


@app.function(gpu="L4", **LIMITS)
def run_l4(code: str, budget: float, seed: int, overrides: list[str]):
    return execute(code, budget, seed, overrides)


@app.function(gpu="A10", **LIMITS)
def run_a10(code: str, budget: float, seed: int, overrides: list[str]):
    return execute(code, budget, seed, overrides)


FUNCTIONS = {"L4": run_l4, "A10": run_a10}


def usd_per_second(gpu):
    return GPU_PRICES[gpu] + CPU_CORES * CPU_PRICE + MEMORY_MB / 1024 * MEMORY_PRICE


class QueueTimeout(RunnerError):
    """The time limit passed and no container had started."""


class ModalRunner:
    def __init__(self, gpu, ledger):
        self.gpu, self.ledger = gpu, ledger
        self.worst_case = (CALL_LIMIT + IDLE_LIMIT) * usd_per_second(gpu)
        self._stack = None  # open during a series
        self._app_open = False
        self._last_end = None  # end of the previous run of the series
        self._queued = False  # the current run has no container yet
        self._waited = 0.0  # seconds the current run spent in the queue, not paid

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
        spawned = queued_since = time.monotonic()
        waited_before = 0.0  # in earlier waits of this call: Modal may replace a container midway
        next_message = 0
        while True:
            left = spawned + CALL_LIMIT - time.monotonic()
            try:
                return call.get(timeout=max(0, min(POLL_SECONDS, left)))
            except modal.exception.FunctionTimeoutError:
                return None
            except modal.exception.TimeoutError as e:
                raise RunnerError(f"no answer from Modal ({type(e).__name__}: {e})")
            except TimeoutError:  # not done yet
                pass
            asked = time.monotonic()
            self._queued = self._has_no_container()
            if self._queued:
                waiting = asked - queued_since
                self._waited = waited_before + max(0.0, waiting - QUEUE_MARGIN)
                if waiting >= next_message:
                    print(f"waiting for a free {self.gpu} on Modal, {waiting:.0f}s so far", file=sys.stderr)
                    next_message = waiting + 30
            else:  # a later wait starts here at the earliest, the time before it is paid
                queued_since, waited_before, next_message = asked, self._waited, 0
            if asked - spawned >= CALL_LIMIT:
                if self._queued:
                    raise QueueTimeout(f"no {self.gpu} was free on Modal within {CALL_LIMIT}s")
                raise RunnerError(f"no answer from Modal within {CALL_LIMIT}s")

    def _has_no_container(self):
        try:
            stats = FUNCTIONS[self.gpu].get_current_stats()
        except (modal.exception.Error, OSError):
            return False  # unknown, so the time counts as paid
        return stats.num_total_runners == 0 and stats.backlog > 0

    def run(self, code, budget, seed, note, overrides=()):
        if self._stack is None:
            with self.series():
                return self._run(code, budget, seed, note, overrides)
        return self._run(code, budget, seed, note, overrides)

    def _run(self, code, budget, seed, note, overrides):
        """Returns (result dict or None if the candidate failed, log text)."""
        entry = self.ledger.book(self.worst_case, note)
        self._queued, self._waited = False, 0.0
        started = time.monotonic()
        if self._last_end is not None:  # the container also cost money while it waited for this run
            started = max(self._last_end, started - IDLE_LIMIT)
        try:
            answer = self._call(code, budget, seed, overrides)
        except modal.exception.AuthError as e:
            self.ledger.correct(entry, 0.0)  # nothing was started
            raise RunnerError(f"not logged in to Modal, run `uv run modal setup` ({e})")
        except (modal.exception.Error, OSError) as e:
            raise RunnerError(f"Modal: {type(e).__name__}: {e}")
        except (KeyboardInterrupt, QueueTimeout):
            if self._queued:  # no container had started, and leaving the series stops the app
                paid = time.monotonic() - started - self._waited
                self.ledger.correct(entry, min(self.worst_case, paid * usd_per_second(self.gpu)))
            raise
        # Wall clock without the queue. It includes the image build and the start, so this is an upper estimate.
        self._last_end = time.monotonic()
        paid = self._last_end - started - self._waited
        if answer is not None:
            paid = max(paid, answer.get("seconds", 0))
        self.ledger.correct(entry, paid * usd_per_second(self.gpu))
        if answer is None:
            return None, "killed: Modal time limit\n"
        result = json.loads(answer["result"]) if answer["result"] else None
        if result:
            result["paid_seconds"] = round(paid, 1)
        return result, answer["log"]
