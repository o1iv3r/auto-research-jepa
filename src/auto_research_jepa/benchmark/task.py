"""Fixed: what train(task) gets to see, which is unlabeled images and the clock."""

import time
from collections import deque

import torch

from auto_research_jepa.benchmark.preprocessing import normalize, random_view

TIME_BUDGET = 300         # seconds of training per experiment
BUDGET_TOLERANCE = 1.05   # a run that trains longer than this times the budget is invalid

REPORT_STEPS = 50         # fetch the losses from the GPU after this many steps
REPORT_SECONDS = 5        # or this many seconds
MAX_STEPS_AHEAD = 2       # steps the CPU may queue before the GPU has finished them


class Task:
    """
    Passed to train(task). Gives access to unlabeled training images and the clock.

        task.device       torch device to train on
        task.num_images   number of training images
        task.images(n)    n random images, normalized, no augmentation
        task.views(n, num_global, num_local)
                          two views of the same n images are at the same batch index:
                          list of num_global tensors (n, 3, 32, 32), crop area 0.3 to 1.0,
                          then num_local tensors (n, 3, 16, 16), crop area 0.05 to 0.3
        task.progress()   fraction of the time budget used, 0.0 to 1.0
        task.done()       True once the budget is used up
        task.report(encoder, loss)
                          call once per step with the loss as a tensor. The harness logs and may
                          probe (clock paused). Do not call loss.item() yourself: it makes
                          the GPU wait for the CPU.

    On a GPU the CPU may run up to two steps ahead, so that the GPU always has work queued.
    The clock is therefore exact to about two steps. The final time is measured exactly.
    """

    def __init__(self, images, device, budget, on_report=None):
        self.device = device
        self.num_images = images.size(0)
        self.steps = 0
        self._pending = []       # losses not fetched from the GPU yet
        self._last_flush = 0.0
        self._queued = deque()   # GPU markers at the end of the latest steps
        self._images = images
        self._budget = budget
        self._on_report = on_report
        self._order = torch.empty(0, dtype=torch.long, device=images.device)
        self._start = None
        self._paused = 0.0

    def _next(self, n):
        """Walk through the training set in random order, reshuffling every epoch."""
        while self._order.numel() < n:
            perm = torch.randperm(self.num_images, device=self._images.device)
            self._order = torch.cat([self._order, perm])
        idx, self._order = self._order[:n], self._order[n:]
        return self._images[idx]

    def images(self, n):
        return normalize(self._next(n))

    def views(self, n, num_global=2, num_local=0):
        x = self._next(n)
        views = [random_view(x, 32, (0.3, 1.0)) for _ in range(num_global)]
        return views + [random_view(x, 16, (0.05, 0.3)) for _ in range(num_local)]

    def start_clock(self):
        self._start = time.perf_counter()

    def elapsed(self, exact=False):
        if exact and self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - self._start - self._paused

    def progress(self):
        return min(1.0, self.elapsed() / self._budget)

    def done(self):
        return self.elapsed() >= self._budget

    def report(self, encoder, loss):
        self.steps += 1
        if self.device.type == "cuda":
            marker = torch.cuda.Event()
            marker.record()
            self._queued.append(marker)
            if len(self._queued) > MAX_STEPS_AHEAD:
                self._queued.popleft().synchronize()
        self._pending.append(loss.detach() if torch.is_tensor(loss) else torch.tensor(float(loss)))
        if self.steps % REPORT_STEPS == 0 or self.elapsed() - self._last_flush >= REPORT_SECONDS:
            self.flush(encoder)

    def flush(self, encoder):
        """Hand the losses since the last call to the harness. The clock is paused once the GPU is idle."""
        elapsed = self.elapsed(exact=True)
        begin = time.perf_counter()
        if self._pending and self._on_report:
            self._on_report(self, encoder, torch.stack(self._pending).tolist(), elapsed)
        self._pending, self._last_flush = [], elapsed
        self._paused += time.perf_counter() - begin
