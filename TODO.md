# To do: if the study is extended, in this order

The best version after a loop is a hypothesis: it won at five minutes, on small images, after many
attempts. Steps marked with * need new code.

- [ ] **Run the agent against random search*,** with the same number of training runs for both. This is the
      test of the whole idea.
- [ ] **Confirm the winner.** Run winner and baseline with about ten new seeds each and score them on the
      test images, once. Tune the baseline with a similar budget first, or the comparison is unfair.
      `jepa-run --split test` does this on a local GPU or CPU, after `uv run jepa-prepare`; scoring the test images on Modal* is missing.
- [ ] **Find the cause.** Take the kept changes out one at a time to see which ones carry the gain.
- [ ] **Scale one thing at a time.** Train longer (5, 20, 80 minutes; Modal runs are capped at 10 minutes by
      `MAX_BUDGET` in `cloud/modal_runner.py`, and its time limits have to grow with it), then use a larger model.
      Retune basics such as the learning rate for both sides. What counts is whether the gap to the
      baseline holds, grows or vanishes.
- [ ] **Repeat the whole loop** from the same start at least three times. One loop is one sample, however
      many experiments it contains.
- [ ] **Only then change the task*:** harder data such as CIFAR-100 and ImageNet-100, predicting hidden
      parts of an image, or video.
- [ ] **Publish** the benchmark, the code and the full log, including what failed. If a change survives
      scaling, propose it to the LeJEPA project.

The assumptions behind this list are in the last chapter of [`docs/index.html`](docs/index.html).
