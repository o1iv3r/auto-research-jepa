# To do

Everything is built and tested on a CPU. Nothing has run on a real GPU yet, and no agent has run the
loop on its own. Details on every command are in the [README](README.md).

## 1. Set up your machine

- [ ] Create a [Modal](https://modal.com) account and set a Workspace budget, for example $30, at
      [Usage & Billing](https://modal.com/settings/usage). Do this before the first run: it is the limit
      that holds even if the code here is wrong.
- [ ] Install [uv](https://docs.astral.sh/uv/) and [Claude Code](https://code.claude.com/docs/en/setup).
      Run `claude` once and sign in with your subscription. (Or set `ANTHROPIC_API_KEY` and add
      `--agent api` to the loop commands below.)
- [ ] Get the code, run the tests and connect Modal. The login stays on your machine, no token
      has to go into any project settings.

```bash
git clone https://github.com/o1iv3r/auto-research-jepa
cd auto-research-jepa
git switch main
uv sync
uv run pytest
uv run modal setup
```

## 2. First GPU runs

`--max-usd` is the limit for the whole calendar month, over all commands together. The costs are estimates.

- [ ] **Compare GPUs and model sizes**, about $0.15. This is also the first test of the Modal connection.

```bash
uv run tools/gpu_bench.py --max-usd 2
```

- [ ] **Choose GPU and starting model** from that table. The A10 costs about 28% more per hour than the L4,
      so it has to be at least that much faster. Ignore the accuracy column: 30 seconds are too short for
      large models. Then copy `experiment/train.py` to `experiment/my_gpu_train.py` and enter the chosen `WIDTH`,
      `STEM_STRIDE` and `BATCH_SIZE` there.
- [ ] **Measure the noise**: ten baseline runs, about $1 on an L4. If you chose the A10, add
      `--gpu A10` here and in all later commands, and use `--max-usd 3` in this one.

```bash
uv run jepa-loop --tag gpu1 --modal --max-usd 2 --experiments 0 --baseline experiment/my_gpu_train.py
uv run tools/simulate_keep_rule.py --tag gpu1      # what the keep rule finds and misses at this noise
```

- [ ] **Try one experiment with the agent**, then let it run. The headless Claude Code call has not been
      tested with a real login yet, so look at the first result before you start ten.

```bash
uv run jepa-loop --tag gpu1 --modal --max-usd 5 --experiments 1 --resume
uv run jepa-loop --tag gpu1 --modal --max-usd 20 --experiments 10 --resume
```

- [ ] **Save the record.** `runs/` is not in git. Read `LEADERBOARD.md`, then:

```bash
uv run jepa-leaderboard --publish gpu1               # copies runs/gpu1 to results/gpu1, then commit both
```

## 3. If the study is extended, in this order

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

## 4. Publish the explainer with GitHub Pages

On a free GitHub account, Pages needs a public repository. Paid plans also serve it from a private one, but
the page itself is public either way. The page is ready in `docs/`: plain files, no build step.

- [ ] **Check for anything private before going public.** This exposes the full commit history, not only the
      current files. On 23 December 2026 a pattern search of all commits found no keys, tokens or personal
      email addresses. Look again at what was added since, above all `results/`. Commit messages and pull
      requests also contain links to Claude sessions and to the project thread.
- [ ] **Add a license.** Without one, others may read the code but not reuse it. The page also shows 480 small
      photos from CIFAR-10, credited in its references.
- [ ] **Make the repository public:** Settings > General > Danger Zone > Change repository visibility.
- [ ] **Turn on Pages:** [Settings > Pages](https://github.com/o1iv3r/auto-research-jepa/settings/pages), source
      "Deploy from a branch", branch `main`, folder `/docs`, then Save.
- [ ] **Open the page** at <https://o1iv3r.github.io/auto-research-jepa/> and add the link to the top of the README.
