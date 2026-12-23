"""The fixed part, and the baseline train.py."""

import pytest
import torch

import train
from auto_research_jepa.benchmark import task as task_module
from auto_research_jepa.benchmark.gpu_monitor import summarize_gpu
from auto_research_jepa.benchmark.probe import linear_probe
from auto_research_jepa.benchmark.task import MAX_STEPS_AHEAD, REPORT_STEPS, Task
from helpers import fake_images

CPU = torch.device("cpu")


def test_views_have_documented_shapes():
    task = Task(fake_images(40), CPU, 10)
    views = task.views(16, num_global=2, num_local=3)
    assert [tuple(v.shape) for v in views] == [(16, 3, 32, 32)] * 2 + [(16, 3, 16, 16)] * 3
    assert all(torch.isfinite(v).all() for v in views)


def test_every_image_is_seen_once_per_epoch():
    images = torch.arange(20, dtype=torch.uint8).view(20, 1, 1, 1).expand(20, 3, 32, 32)
    task = Task(images, CPU, 10)
    seen = torch.cat([task._next(5)[:, 0, 0, 0] for _ in range(4)])
    assert sorted(seen.tolist()) == list(range(20))


def test_clock_is_paused_during_report(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(task_module.time, "perf_counter", lambda: now[0])

    def slow_probe(*_):
        now[0] += 100

    task = Task(fake_images(4), CPU, 10, slow_probe)
    task.start_clock()
    now[0] += 4
    task.report(None, torch.tensor(0.5))
    task.flush(None)
    assert task.elapsed() == 4 and not task.done()


def test_losses_reach_the_harness_in_batches_and_completely():
    batches = []
    task = Task(fake_images(4), CPU, 1000, lambda t, e, losses, s: batches.append(losses))
    task.start_clock()
    for i in range(REPORT_STEPS + 3):
        task.report(None, torch.tensor(float(i)) if i % 2 else float(i))   # plain numbers work too
    task.flush(None)
    assert [len(b) for b in batches] == [REPORT_STEPS, 3]
    assert sum(batches, []) == list(range(REPORT_STEPS + 3))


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
    task = Task(fake_images(4), torch.device("cuda"), 1000, lambda *_: None)
    task.start_clock()
    for _ in range(REPORT_STEPS):
        assert not task.done() and task.progress() < 1
        task.report(None, torch.tensor(1.0))
    assert synced == [REPORT_STEPS]                                                  # once per report
    assert waited == list(range(1, REPORT_STEPS + 1 - MAX_STEPS_AHEAD))      # never more than 2 ahead


def test_gpu_monitor_output():
    text = "90, 36.0, 72.0\n100, 72.00, 72.00\n[N/A], [N/A], 72.0\n80, 5"
    assert summarize_gpu(text) == (95.0, 75.0)
    assert summarize_gpu("") == (None, None)


class Mean(torch.nn.Module):
    def forward(self, x):
        return x.mean((2, 3))


def test_probe_solves_a_separable_problem_and_is_deterministic():
    y = torch.arange(400) % 10
    x = (y * 25).to(torch.uint8).view(-1, 1, 1, 1).expand(400, 3, 32, 32).clone()
    x[:, 1] = torch.where((y % 2 == 0).view(-1, 1, 1), 200, 20).to(torch.uint8)
    x[:, 2] = (torch.sin(y * 1.0) * 100 + 120).to(torch.uint8).view(-1, 1, 1)
    first = linear_probe(Mean(), (x, y), (x, y))
    assert first > 0.8
    assert linear_probe(Mean(), (x, y), (x, y)) == first


@pytest.mark.parametrize("bad", [lambda x: x, lambda x: x.flatten(1), lambda x: x.mean((2, 3)) * float("nan")])
def test_probe_rejects_bad_features(bad):
    encoder = torch.nn.Identity()
    encoder.forward = bad
    with pytest.raises(ValueError):
        linear_probe(encoder, (fake_images(4), torch.arange(4)), (fake_images(4), torch.arange(4)))


def test_sigreg_prefers_a_gaussian():
    torch.manual_seed(0)
    gauss = torch.randn(1, 2048, 16)
    assert train.sigreg(gauss) < 0.1 * train.sigreg(torch.zeros_like(gauss))
    assert train.sigreg(gauss) < 0.1 * train.sigreg(gauss * 0.3)
