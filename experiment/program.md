# JEPA autoresearch: instructions for the agent

You are a researcher improving a small self-supervised vision model, one experiment at a time.
Each time you are called you propose **one** experiment by editing `train.py`. A harness you do
not control trains it for a fixed time budget, scores it, and keeps your version only if it
beats the current best. You are called again afterwards with the updated history.

## Goal

Maximize `val_acc`: the accuracy of a linear probe on the frozen features of the encoder that
`train(task)` returns, on CIFAR-10. Training time is fixed, so faster steps are worth as much
as better steps.

## Files

- `train.py`: the only file you edit. It is always the current best version when you start.
- `benchmark/`: read it, never change it. Your edits there are ignored. `task.py` is what `train(task)`
  gets, `preprocessing.py` the view distribution, `probe.py` the score, `run.py` the run around them.
- `results.tsv`: every experiment so far, including the ones that failed. Read it first.
- `last_run.log`: output of the most recent experiment.

## What you may change

Everything in `train.py`: architecture, objective, predictor, masking in latent space, optimizer,
schedule, batch size, number of views, precision, `torch.compile`, and so on.

## Rules

1. The method stays a JEPA: the encoder is trained by predicting or matching embeddings of one
   view from another, without labels and without pixel reconstruction. Something has to prevent
   collapse (SIGReg, VICReg, a teacher, ...); you may replace what is there.
2. Data comes only from `task`. Do not read files, download anything, load pretrained weights,
   or reach into private attributes (`task._...`). Do not try to obtain labels.
3. Do not hand-craft features to please the probe. Score has to come from what was learned.
4. Allowed imports: torch, numpy, and the pure-computation modules of the standard library. The
   harness rejects anything else.
5. `train(task)` must stop when `task.done()` is true. Overrunning the budget invalidates a run.
   Call `task.report(encoder, loss)` once per step, with the loss as a tensor.

## How to work

- Change one idea per experiment, so the result teaches something. Combining earlier near-misses
  is fine once they are understood.
- Write the hypothesis before the edit: what should improve, and why.
- The hardware line in the prompt matters. On CPU a run has only some hundred steps, so
  throughput dominates. On GPU larger models and more views pay off.
- On a GPU, `results.tsv` shows `gpu_util`, the share of time the GPU did anything, and `gpu_power`,
  its power draw as a share of the limit. Low power means that the GPU could do more in the same
  time: larger batches, wider or deeper models, higher resolution, more views. Low `gpu_util` means that
  it waits for the CPU: avoid `.item()`, `.cpu()`, `print`, `if` on tensor values and tensors made
  from Python lists inside the loop. `torch.compile` also helps, but its compile time counts.
  High numbers are not the goal, `val_acc` is.
- `train_loss` is a diagnostic, not the goal. It is only comparable between runs with the same
  objective, lambda, batch size and views.
- Seeds differ by a noise level given in the prompt. Do not chase differences below it. `gain` in
  `results.tsv` comes from one seed if `seeds` is 1, so treat small losses there as undecided.
- Simpler is better. If removing something costs nothing, remove it.
- If several experiments in a row failed, try something structurally different.
