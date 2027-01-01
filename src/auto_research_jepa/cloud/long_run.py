"""
One long training run on a Modal A10 with early stopping, scored once on the test images. Keeps the weights.

Used by tools/confirm_winner.py. The loop does not use this: its runs are short, never see the test images and
keep no weights. Several long runs may go on at the same time, each in its own container.
"""

import copy
import io
import tempfile
import time
from pathlib import Path

import modal

from auto_research_jepa.cloud import modal_runner

GPU = "A10"
MAX_BUDGET = 3 * 3600  # longest training budget, in seconds
CHUNK = 2**20  # bytes. The container has no access to Modal's storage, which larger answers would need
OVERHEAD = 900  # on top of the budget: loading, probes along the way, the final scores

app = modal.App("auto-research-jepa-long", image=modal_runner.image)


class EarlyStop(Exception):
    """No better validation accuracy for `patience` of the time budget."""


class Monitor:
    """Probes the validation images along the way and keeps the best encoder. The clock is paused meanwhile."""

    def __init__(self, module, train_set, val_set, budget, probes, patience):
        self.module, self.train_set, self.val_set, self.budget = module, train_set, val_set, budget
        self.interval, self.patience = budget / probes, patience * budget
        self.curve = []  # (seconds, step, validation accuracy)
        self.best = (-1.0, 0.0, None)  # accuracy, seconds, encoder

    def on_report(self, task, encoder, losses, elapsed):
        if elapsed < self.interval * (len(self.curve) + 1):
            return
        snapshot = copy.deepcopy(encoder)
        if hasattr(self.module, "calibrate_batchnorm"):  # what the winner does at the end of training
            self.module.calibrate_batchnorm(snapshot, task)
        self.score(task, snapshot, elapsed)
        if elapsed - self.best[1] >= self.patience:
            raise EarlyStop

    def score(self, task, encoder, elapsed):
        from auto_research_jepa.benchmark.probe import linear_probe

        acc = linear_probe(encoder, self.train_set, self.val_set)
        self.curve.append((round(elapsed, 1), task.steps, round(acc, 4)))
        print(f"{elapsed:7.0f}s  step {task.steps:7d}  val {acc:.4f}", flush=True)
        if acc > self.best[0]:
            self.best = (acc, elapsed, encoder)


def train_long(code, budget, seed, probes, patience, device="cuda"):
    """Returns the scores as a dict and the best encoder's weights as bytes."""
    import torch

    from auto_research_jepa.benchmark.data import load_split
    from auto_research_jepa.benchmark.probe import linear_probe
    from auto_research_jepa.benchmark.run import load_train_module, warm_up
    from auto_research_jepa.benchmark.task import Task

    started, device = time.monotonic(), torch.device(device)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "train.py"
        path.write_text(code)
        module = load_train_module(path, [])
    train_set, val_set = load_split("train", device), load_split("val", device)
    monitor = Monitor(module, train_set, val_set, budget, probes, patience)
    warm_up(device)
    torch.manual_seed(seed)
    task = Task(train_set[0], device, budget, monitor.on_report)
    task.start_clock()
    try:
        encoder = module.train(task)
        stopped_early = False
        monitor.score(task, encoder, task.elapsed(exact=True))
    except EarlyStop:
        stopped_early = True

    val_acc, seconds, encoder = monitor.best
    # The test images are used here for the first and only time, after the encoder has been chosen.
    test_acc = linear_probe(encoder, train_set, load_split("test", device))
    weights = io.BytesIO()
    torch.save({k: v.cpu() for k, v in encoder.state_dict().items()}, weights)
    result = {
        "test_acc": round(test_acc, 4),
        "val_acc": round(val_acc, 4),
        "best_at_seconds": round(seconds, 1),
        "trained_seconds": monitor.curve[-1][0],
        "num_steps": task.steps,
        "stopped_early": stopped_early,
        "seed": seed,
        "budget": budget,
        "encoder_params_k": round(sum(p.numel() for p in encoder.parameters()) / 1e3, 1),
        "curve": monitor.curve,
        "seconds": round(time.monotonic() - started, 1),
    }
    return {"result": result, "weights": weights.getvalue()}


LIMITS = {**modal_runner.LIMITS, "timeout": MAX_BUDGET + OVERHEAD, "scaledown_window": 60}
WEIGHTS = Path(tempfile.gettempdir()) / "encoder.pt"  # on the container's disk, until the caller has fetched it


def work(code, budget, seed, probes, patience, chunk):
    """Runs inside the container. chunk -1: train and return the scores. Later calls fetch the weights in pieces."""
    if chunk >= 0:
        with WEIGHTS.open("rb") as f:
            f.seek(chunk * CHUNK)
            return f.read(CHUNK)
    answer = train_long(code, budget, seed, probes, patience)
    WEIGHTS.write_bytes(answer["weights"])
    return answer["result"] | {"weights_bytes": len(answer["weights"])}


# One function per run, each with a single container, so that runs in parallel never get each other's weights.
@app.function(gpu=GPU, **LIMITS)
def run_first(code: str, budget: float, seed: int, probes: int, patience: float, chunk: int):
    return work(code, budget, seed, probes, patience, chunk)


@app.function(gpu=GPU, **LIMITS)
def run_second(code: str, budget: float, seed: int, probes: int, patience: float, chunk: int):
    return work(code, budget, seed, probes, patience, chunk)


FUNCTIONS = (run_first, run_second)


def worst_case(budget):
    """Most that one run can cost in USD: the caller gives up after this time, which stops the app."""
    return call_limit(budget) * modal_runner.usd_per_second(GPU)


def call_limit(budget):
    return budget + OVERHEAD + modal_runner.STARTUP_LIMIT


def run_on_modal(slot, code, budget, seed, probes, patience, ledger, note):
    """
    Call inside app.run(), with another slot (0 or 1) for each run at the same time. Books the worst case first
    and corrects it to the real length. "weights" is None if only fetching them failed, the scores are kept then.
    """
    entry = ledger.book(worst_case(budget), note)
    started, function = time.monotonic(), FUNCTIONS[slot]
    call = function.spawn(code, budget, seed, probes, patience, -1)
    try:
        result = call.get(timeout=call_limit(budget))
    except BaseException:  # the worst case stays booked
        call.cancel(terminate_containers=True)
        raise
    size, weights = result["weights_bytes"], b""
    try:
        while len(weights) < size:
            weights += function.spawn("", 0, 0, 0, 0, len(weights) // CHUNK).get(timeout=60)
    except (modal.exception.Error, OSError) as e:
        print(f"{note}: the weights are lost, {type(e).__name__}: {e}")
        weights = None
    paid = time.monotonic() - started + LIMITS["scaledown_window"]
    ledger.correct(entry, paid * modal_runner.usd_per_second(GPU))
    return {"result": result, "weights": weights}
