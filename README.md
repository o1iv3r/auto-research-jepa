# auto-research-jepa

[Autoresearch](https://github.com/karpathy/autoresearch) for a JEPA instead of a GPT. An agent
edits one training file, a fixed harness trains it for five minutes and scores it, and the change
is kept only if it is better. Then it starts over.

The score is the accuracy of a **linear probe on frozen features** on CIFAR-10. The encoder is
trained without labels. The baseline is [LeJEPA](https://arxiv.org/abs/2511.08544) on a small ResNet.

New to JEPAs? [`docs/index.html`](docs/index.html) explains the method and this setup with interactive
figures, and [`docs/implementation.html`](docs/implementation.html) walks through the PyTorch code of the baseline line
by line. Open them in a browser, no server needed. `tools/record_explainer.py` recorded the training runs it shows.

**[`docs/experiments.md`](docs/experiments.md)** lists every research question with the script, settings and results that answer it.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). `uv sync` installs the CPU build of PyTorch; the Modal image gets the
CUDA build. To use a local NVIDIA GPU, run `uv sync --no-group cpu --group gpu` instead and add `--no-sync` to
every `uv run`, which would otherwise switch back to the CPU build.

```bash
git clone https://github.com/o1iv3r/auto-research-jepa
cd auto-research-jepa
uv sync
uv run jepa-prepare                             # download CIFAR-10, about 145 MB
uv run jepa-run                                 # one 5-minute experiment with experiment/train.py
uv run jepa-run --target 0.60                   # speedrun: also reports the time to 60% accuracy
uv run pytest                                   # fast checks, no data or account needed
uv run ruff check --fix && uv run ruff format   # code style
```

GitHub runs the tests and the style check on every pull request (`.github/workflows/checks.yml`).

## Run the agent

**With your Claude subscription** (headless Claude Code, Opus 5.6, the default). Install
[Claude Code](https://code.claude.com/docs/en/setup), run `claude` once to log in, then:

```bash
uv run jepa-loop --tag dec22 --experiments 10
```

On a machine without a browser, run `claude setup-token` elsewhere and set the result as
`CLAUDE_CODE_OAUTH_TOKEN`. `claude -p` with a plan login draws from your plan's usage limits
([details](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)).
The loop removes `ANTHROPIC_API_KEY` from the environment of this agent, because headless Claude
Code would otherwise bill the key instead of the plan.

**With an API key** (one Claude API call per experiment):

```bash
export ANTHROPIC_API_KEY=...      # or: ant auth login (https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)
uv run jepa-loop --tag dec22-api --agent api --experiments 10
```

**With your own edit**, through the same rules and decision:

```bash
uv run jepa-loop --tag dec22 --proposal experiment/my_train.py --title "wider stem"
```

## Train on a Modal GPU with a hard spending limit

The agent runs on your machine, only the training runs on [Modal](https://modal.com). There are two
independent brakes. Set the first one before the first run, it holds even if the code here is wrong:

1. **Modal's own cap.** Create an account, then set a Workspace budget at
   [Usage & Billing](https://modal.com/settings/usage). Modal calls it the
   [hard outer cap](https://modal.com/docs/guide/budgets) and counts usage before credits. The
   Starter plan includes $30 of credits a month, so a $30 budget should cost you nothing. Your
   workspace has to be used for nothing else for that to hold.
2. **The loop's limit**, `--max-usd`, required with `--modal`. It covers all tags of a calendar
   month. Every run is booked at its worst case before it starts and corrected to its real length
   afterwards. If the next step could pass the limit, the loop stops before asking the agent.

### First GPU runs

You need the [quick start](#quick-start) without the CIFAR-10 download, and Claude Code or an API key as described in
[Run the agent](#run-the-agent). `experiment/train_a10.py` is a baseline sized for an A10. The costs are estimates.

1. **Connect Modal.** The login stays on your machine.

   ```bash
   uv run modal setup
   ```

2. **Compare GPUs and model sizes** (optional, about $0.15). The A10 costs about 28% more per hour than the L4,
   so it has to be at least that much faster. Do not choose by the accuracy after 30 seconds, it is too short for large
   models: repeat the best sizes with `--budget 300 --only 1 2 3`. For other settings, change `WIDTH`, `STEM_STRIDE` and
   `BATCH_SIZE` in a copy of `train.py` and pass it as `--baseline` below.

   ```bash
   uv run tools/gpu_bench.py --max-usd 2
   ```

3. **Measure the noise**: ten runs of the baseline, about $1.

   ```bash
   uv run jepa-loop --tag gpu1 --modal --gpu A10 --max-usd 3 --experiments 0 --baseline experiment/train_a10.py
   uv run tools/simulate_keep_rule.py --tag gpu1      # what the keep rule finds and misses at this noise
   ```

4. **Try one experiment with the agent**, look at the result, then let it run.

   ```bash
   uv run jepa-loop --tag gpu1 --modal --gpu A10 --max-usd 5 --experiments 1 --resume
   uv run jepa-loop --tag gpu1 --modal --gpu A10 --max-usd 20 --experiments 10 --resume
   ```

5. **Save the record**, see [See what worked](#see-what-worked).

With 2 CPU cores and 8 GB of memory, an L4 costs about $0.90 per hour and an A10 about $1.15, so a 5-minute run is
roughly $0.10 on either, including startup and the probe. The worst case booked per run is $0.38 on an L4 and $0.48 on
an A10: every run has a hard time limit, no retries, one container at a time, and a container without work stops after
10 seconds. Waiting for a free GPU is not counted, except for the last seconds. If none is free for 25 minutes, the
command stops; try the other GPU type. Modal also bills for building the image, once per change of the dependencies. The
spending record is `runs/modal_spend.json`; deleting it resets the loop's limit, not Modal's.

### Getting the most out of the paid time

- **No GPU while the agent thinks.** A container only runs during training runs.
- **One start per experiment.** All seeds of one experiment share a container, so only the first pays
  for the start. The next experiment gets a fresh one and cannot find leftovers of the last.
- **No waiting for the CPU.** All images are in GPU memory and augmented there. The CPU queues up to two
  steps ahead, and losses are fetched every 50 steps or 5 seconds instead of after each step.
- **A model that fills the GPU.** `experiment/train.py` is sized for a CPU and leaves an A10 more than half idle.
  `experiment/train_a10.py` keeps it fully busy and reached 78.7% in 5 minutes (one seed).
- **Numbers for every run.** `gpu_util` is the share of time the GPU did anything, `gpu_power` its power
  draw as a share of the limit, which says more about how much of it was used. Both are in
  `results.tsv` for the agent. At the end the loop prints how much of the paid time was training.

Several runs at once on one GPU would also raise its use, but each would then get less training in its
5 minutes, and the result would depend on its neighbours. A larger model uses the GPU without that.

The container has no network and no credentials, so the agent's code is better isolated there than
on your own machine.

## How a run is stored

Everything is in `runs/<tag>/`. `runs.json` records every experiment: title, hypothesis, status and
the full result of each seed. `exp_NNN/` holds the code and logs, `best/train.py` is the current
best; to adopt it, copy it over `experiment/train.py`. `results.tsv` is a summary for reading, rewritten from
`runs.json`.

### Resume a stopped loop

```bash
uv run jepa-loop --tag dec22 --resume --experiments 10
```

The record is saved when the agent's proposal arrives and after every training run. So after Ctrl-C,
a crash, a usage limit or the spending limit, `--resume` first finishes the experiment that was
under way: its code is reused without asking the agent again, and finished seeds are not repeated.
Only the training run that was cut off starts over. `--experiments` counts new ones on top.

Without `--resume` an existing tag is refused. Use the same settings (`--modal`, `--budget`, ...) as
before, because scores would not be comparable otherwise. `--proposal` always adds to an existing tag.

## See what worked

**[`LEADERBOARD.md`](LEADERBOARD.md)** is rewritten after every experiment. It has the top 10, a table of
what worked with the gain of each change, a table of what did not (worse, no clear difference, gain
gone on recheck, crashed, rejected), and the progress of each run. Gains are measured against the best version at that time.
Only the baseline and ideas with all 4 confirmation seeds are ranked, and only against runs on the same hardware with the
same time budget.

**[`docs/results.html`](docs/results.html)** shows the same records, without the CPU dry run, as interactive charts: the best accuracy over time,
the gain of every idea with its uncertainty, and which types of change the gains came from. Select a dot or a bar for the
hypothesis and the code change. It is rewritten together with the leaderboard. The type and short name of each idea
are in `results/idea_notes.json`; add new ideas there by hand, until then they appear as "Not sorted yet". The error bars
use the spread between seeds of all versions with several seeds, not only the baseline's as the leaderboard does.

`runs/` is not in git, so to share a run, copy its record first:

```bash
uv run jepa-leaderboard                      # rebuild the leaderboard and the page
uv run jepa-leaderboard --publish dec22      # the same, and copy runs/dec22 to results/dec22, then commit
```

**MLflow**, optional and local, for loss curves, comparing runs and the code diff of each change:

```bash
uv run --extra mlflow jepa-loop --tag dec22 --mlflow       # log while the loop runs, also with --modal
uv run --extra mlflow jepa-mlflow --tag dec22            # or add an existing run afterwards
MLFLOW_DISABLE_TELEMETRY=true uv run --extra mlflow mlflow ui --backend-store-uri sqlite:///runs/mlflow.db
```

Then open http://127.0.0.1:5000 and switch to "Model training" at the top left. In the run table, add the columns `val_acc`, `gain` and `verdict`.
An experiment appears when it is finished. MLflow is only a view: if it fails, the loop goes on, and
the next upload fills the gaps.

## What is fixed and what is free

```
experiment/
├── train.py                 FREE: the model and its training, the only file the agent edits
├── train_a10.py             the same with settings for a Modal A10, to start from with --baseline
└── program.md               the agent's instructions, edited by you
src/auto_research_jepa/
├── benchmark/               FIXED: changing it makes old and new scores incomparable
│   ├── data.py              dataset and split
│   ├── preprocessing.py     normalization and random views
│   ├── task.py              what train.py gets: images, views, the clock
│   ├── probe.py             the score, a linear probe
│   ├── gpu_monitor.py       how busy the GPU was
│   └── run.py               trains and scores one version of train.py
├── research/                the loop around it
│   ├── cli.py               options of jepa-loop
│   ├── loop.py              what happens next: propose, train, keep or drop, recheck
│   ├── agents.py            the two ways to call Claude
│   ├── briefing.py          what the agent gets to see
│   ├── code_rules.py        what the agent's code may do
│   ├── keep_rule.py         when a change is kept, dropped or rechecked
│   ├── trainers.py          train one seed, on this machine or on Modal
│   └── record.py            runs.json, results.tsv, best/
├── cloud/                   GPU runs on Modal and the spending limit
└── reporting/               leaderboard, results page and local MLflow
tools/                       occasional studies: GPU choice, keep rule, loss as a score, explainer data
tests/                       one file per area
```

Start reading at `research/loop.py`. `benchmark/` does not use anything else in the package, and the agent
gets a copy of it to read.

- **Data.** 40k training images without labels, 10k validation images for all decisions. The 10k
  official test images are only touched by `jepa-run --split test`. Use that once, at the end.
- **Augmentation counts as preprocessing** and is fixed. The agent chooses how many global
  (32x32) and local (16x16) views it wants, not how they are drawn.
- **Probe.** Logistic regression on standardized features, solved with L-BFGS, no tuning and no
  seed. At most 512 features, so width alone cannot buy score.
- **Decision.** A change is kept if its average over fresh seeds is higher than that of the best, see below.
- **Wall clock is part of the task.** Scores are only comparable on the same hardware with
  nothing else running. The loop refuses to mix settings within one tag.
- **Safety.** The agent has file tools in a throwaway directory and no shell. The loop rejects
  code that imports other modules, reads files or reaches into the task object. That stops
  shortcuts, but it is not a sandbox: `train.py` runs with your user's rights.

## When a change is kept

New ideas and the current best are treated alike: the higher average wins. The rule is in
`src/auto_research_jepa/research/keep_rule.py`:

1. **Measure.** The baseline runs with 10 seeds (`--baseline-seeds`). Their standard deviation is the
   noise of one seed.
2. **Screen.** An idea gets one seed. It is dropped if that does not reach the average of the current best.
3. **Confirm.** Otherwise it gets 4 fresh seeds. If their average is above that of the best, it is the new
   best. It is dropped before that if the fresh seeds average more than half a standard error below. The first seed does not count, because it had to be high enough to get here.
4. **Recheck.** After every 5 further experiments (`--recheck-every`) the best gets 2 new seeds, at most
   twice. They count towards its average. If that is no longer above the average of the version it
   replaced, that version is the best again.

**Measured noise of one seed:** 0.18 points for `train_a10.py` on an A10 (ten seeds, average 78.8%, range 78.4% to
79.1%, 23 December 2026). Over all versions with several seeds in the run `gpu1` it is 0.27 points, so later versions seem
to vary more than the baseline. The loop still uses 0.18. For `train.py` on a CPU it was about 0.77 points, from only three runs.

The rule keeps some changes that do nothing, in return for finding more small gains. From
`uv run tools/simulate_keep_rule.py --sd 0.18` and `--sd 0.77`:

| True gain of an idea | Kept, A10 | Runs per idea, A10 | Kept, CPU | Runs per idea, CPU |
|---|---|---|---|---|
| -1 point | 0% | 1.0 | 1% | 1.2 |
| -0.5 points | 0% | 1.0 | 7% | 1.6 |
| none | 25% | 2.5 | 25% | 2.5 |
| +0.5 points | 99% | 5.0 | 56% | 3.5 |
| +1 point | 100% | 5.0 | 81% | 4.3 |

More seeds do not remove the error from the 10k validation images, about 0.4 points for a single score. A repeatable
gain of a few tenths can therefore still be specific to these images.

Two settings in `keep_rule.py` control how fast ideas are dropped: `SCREEN_SE` is how far below the best the
first seed may be, `STOP_SE` ends the confirmation early. A more patient rule finds more of the small
gains (78% at +0.5 points) but tries fewer ideas for the same money. Simulated true gain in points
after 200 training runs at the CPU noise, for three guesses at how good the agent's ideas are:

| Rule | Many good ideas | Some | Few |
|---|---|---|---|
| as set (`SCREEN_SE = 0`, `STOP_SE = 0.5`) | 20.3 | 7.2 | 2.0 |
| `SCREEN_SE = 1`, `STOP_SE = 1` | 16.8 | 5.9 | 1.7 |
| `SCREEN_SE = 1`, `STOP_SE = None` | 14.4 | 4.7 | 1.4 |

Compare the rows, not the absolute numbers: they rest on made-up ideas whose gains simply add up. If
asking the agent costs as much as several runs (`--idea-cost`), the rules come closer together. The
score of the best is too high by about 0.2 to 0.5 points in these simulations, because winners
are partly lucky. The test set gives the honest number at the end.

After the baseline of a real run, use `--tag gpu1` instead of `--sd` for the noise measured there.

## Why the probe and not the LeJEPA loss

LeJEPA reports that its training loss predicts probe accuracy, which would give a label-free score.
We checked this here with 16 configurations (lambda, learning rate, width; `tools/loss_vs_probe.py`),
Spearman correlation between low loss and high accuracy:

| Comparison | Correlation |
|---|---|
| all runs, raw loss | 0.53 |
| all runs, loss / lambda^0.4 as in the paper | 0.86 |
| same lambda, 4 runs each | 0.60 to 1.00 |

So the loss is a good guide while the objective stays the same. An agent that may change the
objective can lower it without learning anything better: the lowest losses in this sweep, at
lambda 0.005, were not the best encoders. Here the probe takes about a minute on CPU, so it is the
score and the loss is logged as a diagnostic. These were 100-second single-thread runs, so treat
the numbers as an indication. Data: [`results/loss_vs_probe.tsv`](results/loss_vs_probe.tsv).

## Results on the A10

As of 25 December 2026 the agent has tried 35 ideas in the run `gpu1`, with 5 minutes of training per run, and 11 were
kept. Validation accuracy rose from 78.76% (baseline, 10 seeds) to 88.49% (`exp_034`, 4 seeds). By type of change:

| Type of change | Ideas kept | Gain in points |
|---|---|---|
| Architecture | 5 of 11 | +3.54 |
| Optimizer | 1 of 5 | +2.68 |
| Views and resolution | 2 of 8 | +1.88 |
| BatchNorm recalibration | 1 of 1 | +0.91 |
| Objective and projector | 2 of 10 | +0.72 |

Each gain was measured on top of the earlier ones, over at least 4 seeds, so another order could split them differently.

- **Width alone does not explain the gain.** The baseline with `WIDTH=128` (4.9 million parameters, as many features as the
  winner) reaches 78.19% over 5 seeds, slightly below the normal baseline. Longer training is not tested for it.
- **Progress has slowed down.** The largest gain, Muon instead of AdamW (+2.68), was the fourth idea. Of the 15 ideas
  after `exp_021`, one was kept, with +0.25 ± 0.16 points (one standard error).
- **Many dropped ideas are undecided.** 23 of 24 were dropped after a single seed, and for 13 of the 24 a gain of
  zero is within one standard error.
- **The final score is probably a little too high,** because the winners were chosen on the same validation images.
  The test images have not been used for this run.

All ideas with their code are in [`docs/results.html`](docs/results.html).

## Dry run on CPU

One pass of the loop on 4 cores (Xeon 2.3 GHz with AMX), 5 minutes per run. This was
decided by an earlier rule: two seeds, both counted, and a gain of 0.01. The four changes were
written by Claude Opus 5.6 in the session that built this repository and went in through
`--proposal`, so this tests the harness and the decision rule. It is not yet an autonomous run.

| Experiment | val_acc | Decision |
|---|---|---|
| baseline | 0.6290 | |
| running average of the weights | 0.6199 | dropped after one seed |
| features from the last two stages | 0.6424 | kept |
| 4 views of 64 images instead of 2 of 128 | 0.6426 | dropped, no gain over 0.6424 |
| width 48 instead of 32 | 0.6548 | kept |

Final check on the test images, one seed each:

| | Test accuracy | Time to 60% |
|---|---|---|
| baseline | 0.6236 | 150 s |
| best of the dry run | 0.6584 | 120 s |

Time to target has a resolution of 30 seconds here, the interval between probes. An untrained
encoder of an earlier, similar shape scored about 0.42. `experiment/train.py` is still the baseline;
the best version is
[`results/dryrun-cpu/best_train.py`](results/dryrun-cpu/best_train.py).

For scale, EB-JEPA reports 91% on CIFAR-10 with a ResNet-18 after 300 epochs.

## Credits

Design from [karpathy/autoresearch](https://github.com/karpathy/autoresearch). Method from
[LeJEPA](https://arxiv.org/abs/2511.08544) by Balestriero and LeCun; SIGReg is implemented here from
the paper, because the reference code is licensed for non-commercial use only. Reference numbers from
[EB-JEPA](https://github.com/facebookresearch/eb_jepa).
