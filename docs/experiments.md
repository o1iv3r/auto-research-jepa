# Research questions and their evidence

Each question with the script that tests it, its settings, the result and what the result does not show. Scores are
linear-probe accuracy on frozen features. Unless it says otherwise: CIFAR-10, validation images, 300 seconds of training,
an NVIDIA A10 on Modal. ± is one standard error over seeds.

| # | Question | Answer so far | Evidence | Status |
|---|---|---|---|---|
| [1](#1-can-the-training-loss-replace-the-probe-as-the-score) | Can the training loss replace the probe as the score? | Only while the objective stays the same | 16 settings, 1 seed each | done |
| [2](#2-which-gpu-and-model-size-suit-a-five-minute-run) | Which GPU and model size suit a five-minute run? | A10, width 64, batch size 256 | 3 sizes, 1 seed each | done |
| [3](#3-how-noisy-is-one-run-and-which-gains-can-the-keep-rule-find) | How noisy is one run, and which gains can the keep rule find? | 0.18 points; gains of 0.5 points are found | 10 seeds, then simulation | done |
| [4](#4-can-an-agent-improve-the-baseline) | Can an agent improve the baseline? | Yes, from 78.76% to 88.49% | 35 ideas, 99 runs | done |
| [5](#5-are-the-changes-it-found-new) | Are the changes it found new? | No, earlier work exists for all 11 | literature search | done |
| [6](#6-why-does-recalibrating-batch-norm-help) | Why does recalibrating batch norm help? | Clean images matter, their size does not | 10 models, 5 seeds per size | done |
| [7](#7-is-the-winner-better-only-because-it-is-larger) | Is the winner better only because it is larger? | Not at five minutes: width alone gives 78.19% | 5 seeds | done |
| [8](#8-does-the-gain-hold-with-longer-training-and-on-the-test-images) | Does the gain hold with longer training and on the test images? | | 1 seed per version | running |
| [9](#9-does-the-gain-carry-over-to-cifar-100) | Does the gain carry over to CIFAR-100? | | | planned |

All commands run from the project folder. Those with `--max-usd` cost money.

## 1. Can the training loss replace the probe as the score?

- **Why it matters:** a score from the loss would need no labels at all.
- **Script:** [`tools/loss_vs_probe.py`](../tools/loss_vs_probe.py), which trains [`experiment/train.py`](../experiment/train.py)
- **Settings:** every combination of `LAMBDA` 0.005, 0.02, 0.08, 0.3, `LR` 2e-4, 2e-3 and `WIDTH` 16, 32. CPU, 100 seconds,
  one thread and one seed per run.
- **Command:** `uv run tools/loss_vs_probe.py --out runs/loss_vs_probe.tsv --jobs 4`
- **Data:** [`results/loss_vs_probe.tsv`](../results/loss_vs_probe.tsv)

| Spearman correlation of low loss with high accuracy | |
|---|---|
| all runs, raw loss | 0.53 |
| all runs, loss / λ^0.4 as in the LeJEPA paper | 0.86 |
| same λ, 4 runs each | 0.60 to 1.00 |

**Answer:** within one objective the loss is a good guide. An agent that may change the objective could lower the loss
without learning better features, so the probe is the score.

**Limits:** very short runs, and only four of them per λ.

## 2. Which GPU and model size suit a five-minute run?

- **Script:** [`tools/gpu_bench.py`](../tools/gpu_bench.py)
- **Settings:** `WIDTH`, `STEM_STRIDE` and `BATCH_SIZE` as in the table, 300 seconds, one seed
- **Command:** `uv run tools/gpu_bench.py --max-usd 2 --budget 300 --only 1 2 3`
- **Data:** the comment at the top of [`experiment/train_a10.py`](../experiment/train_a10.py)

| `WIDTH` | `STEM_STRIDE` | `BATCH_SIZE` | Images per second | Accuracy |
|---|---|---|---|---|
| 32 | 2 | 512 | 54,989 | 74.23% |
| **64** | **1** | **256** | **10,006** | **78.70%** |
| 64 | 1 | 512 | 10,264 | 75.75% |

**Answer:** the middle row became the baseline, `train_a10.py`.

**Limits:** width 128 was only tried for 30 seconds, too short to judge its accuracy. Question 7 makes up for that.

## 3. How noisy is one run, and which gains can the keep rule find?

- **Scripts:** [`jepa-loop`](../src/auto_research_jepa/research/loop.py) for the noise,
  [`tools/simulate_keep_rule.py`](../tools/simulate_keep_rule.py) for the rule in
  [`keep_rule.py`](../src/auto_research_jepa/research/keep_rule.py)
- **Settings:** ten seeds of `train_a10.py`. Rule: `SCREEN_SE = 0`, `STOP_SE = 0.5`, `CONFIRM_SEEDS = 4`.
- **Commands:** `uv run jepa-loop --tag gpu1 --modal --gpu A10 --max-usd 3 --experiments 0 --baseline experiment/train_a10.py`,
  then `uv run tools/simulate_keep_rule.py --sd 0.18`

One seed has a standard deviation of 0.18 points (range 78.4% to 79.1%). In the simulation at that noise:

| True gain of an idea | Kept |
|---|---|
| −0.5 points | 0% |
| none | 25% |
| +0.5 points | 99% |

**Answer:** gains of half a point are found reliably, but one in four useless ideas is kept as well.

**Limits:** over all versions with several seeds the noise is 0.27 points, larger than the rule assumes. More seeds do not remove
the error from always using the same 10,000 validation images.

## 4. Can an agent improve the baseline?

- **Script:** [`jepa-loop`](../src/auto_research_jepa/research/cli.py), with the instructions in
  [`experiment/program.md`](../experiment/program.md)
- **Settings:** run `gpu1`, 300 seconds per run, 10 baseline seeds, recheck every 5 experiments, start from `train_a10.py`
- **Command:** `uv run jepa-loop --tag gpu1 --modal --gpu A10 --max-usd <limit> --resume --experiments <number>`. The record
  keeps the settings above, not the limit, the number per session or the agent options.
- **Data:** [`LEADERBOARD.md`](../LEADERBOARD.md) and [`results.html`](results.html) have all 35 ideas with hypothesis, gain and
  code. The full record, `runs/gpu1/`, is not in git.

| | Accuracy | Seeds | Parameters |
|---|---|---|---|
| Baseline, `exp_000` | 78.76% | 10 | 1.2 million |
| Winner, `exp_034` | 88.49% | 4 | 8.4 million |

| Type of change | Ideas kept | Gain in points |
|---|---|---|
| Architecture | 5 of 11 | +3.54 |
| Optimizer | 1 of 5 | +2.68 |
| Views and resolution | 2 of 8 | +1.88 |
| Batch norm recalibration | 1 of 1 | +0.91 |
| Objective and projector | 2 of 10 | +0.72 |

**Answer:** yes, by 9.7 points. [Section 14 of the code walkthrough](implementation.html#winner) explains the winner.

**Limits:** one loop is one sample. The winners were chosen on the same images that score them, so 88.49% is probably a little too
high. There is no comparison with random search, so this does not show that the agent was needed. An earlier test of
the harness on a CPU, `dryrun-cpu`, used ideas that were prepared in advance and is not evidence here.

## 5. Are the changes it found new?

- **Method:** a targeted literature search on 1 January 2027, no script. Key passages were checked in the papers themselves for
  the sources marked *.

| Change | Gain | Earlier work |
|---|---|---|
| Muon instead of AdamW | +2.68 | Used [with SIGReg on video](https://arxiv.org/abs/2612.06223)*, and for [masked autoencoders](https://arxiv.org/abs/2605.24770)* |
| Train at 24 × 24, probe at 32 × 32 | +1.13 | [FixRes](https://arxiv.org/abs/1906.06423)* for supervised training, [S3L](https://arxiv.org/abs/2103.13559)* for low-resolution pretraining |
| Fourth stage, blocks moved to low resolution | +1.05, +0.96 | Standard ResNet design |
| Batch norm recalibration | +0.91 | FixRes* adapts batch norm too. [Two](https://arxiv.org/abs/2010.07810)* [papers](https://arxiv.org/abs/2105.07576)* report no benefit from clean images. |
| GELU | +0.82 | Widely used |
| Four views | +0.75 | [LeJEPA](https://arxiv.org/abs/2511.08544)* itself, [EMP-SSL](https://arxiv.org/abs/2304.03977)* |
| Smaller λ, twice | +0.56, +0.16 | Inside the range LeJEPA* tested |
| Pooled shortcut, later stride | +0.47, +0.25 | ResNet-D and, for another block type, ResNet-B in [Bag of Tricks](https://arxiv.org/abs/1812.01187) |

**Answer:** none is a new idea. For Muon, the change of resolution and the recalibration we found no test in exactly this
setting: a self-supervised convolutional network scored with a linear probe.

**Limits:** not finding something does not prove that it does not exist.

## 6. Why does recalibrating batch norm help?

- **Script:** [`tools/bn_recalibration.py`](../tools/bn_recalibration.py)
- **Settings:** the winner's code with `TRAIN_SIZE` 24 and 32, seeds 100 to 104. Every trained encoder is probed five times with
  the same weights and different batch norm statistics, from 40 batches of 500 images.
- **Command:** `uv run tools/bn_recalibration.py --max-usd 6.5 --seeds 5`
- **Data:** [`results/bn_recalibration.json`](../results/bn_recalibration.json)

| Statistics from | Trained at 24 × 24 | Trained at 32 × 32 |
|---|---|---|
| Training, unchanged | 87.95% | 86.30% |
| Augmented views, training size | −0.03 ± 0.03 | +0.03 ± 0.03 |
| Augmented views, 32 × 32 | +0.02 ± 0.06 | 0.00 ± 0.02 |
| Clean images, training size | **+0.76 ± 0.12** | −0.11 ± 0.12 |
| Clean images, 32 × 32, as in the winner | **+0.77 ± 0.13** | −0.11 ± 0.12 |

**Answer:** the gain comes from clean instead of augmented images. Their size makes no difference, which contradicts the first
explanation (FixRes). Only the encoder trained on small crops benefits. The winner stays as it is.

**Limits:** why the 32 × 32 encoder does not benefit is open. One dataset and one architecture.

## 7. Is the winner better only because it is larger?

- **Why it matters:** the winner has seven times the parameters of the baseline and gives the probe 512 features instead of 256.
- **Script:** [`tools/run_variant.py`](../tools/run_variant.py), which trains `train_a10.py`
- **Settings:** `WIDTH=128` instead of 64, nothing else changed: 4.9 million parameters, 512 features. Seeds 0 to 4, all counted.
- **Command:** `uv run tools/run_variant.py --max-usd 10 --name wide_baseline --set WIDTH=128`
- **Data:** [`results/wide_baseline.json`](../results/wide_baseline.json)

| | Accuracy | Seeds | Parameters | Steps | Passes over the images |
|---|---|---|---|---|---|
| Baseline | 78.76% ± 0.06 | 10 | 1.2 million | 11,700 | 75 |
| Baseline with `WIDTH=128` | 78.19% ± 0.15 | 5 | 4.9 million | 5,050 | 32 |
| Winner | 88.49% ± 0.04 | 4 | 8.4 million | 10,350 | 33 |

**Answer:** no, width alone does not explain it. Four times the parameters and the same number of features as the winner
do not help in five minutes. Too little training does not explain the gap to the winner either, which sees each image about
as often, although in four views instead of two.

**Limits:** larger models usually need longer training, so the wide baseline may still catch up in 80 minutes. Question 8 tests that.
It is also smaller than the winner, because the probe accepts no more than 512 features.

## 8. Does the gain hold with longer training and on the test images?

- **Script:** [`tools/confirm_winner.py`](../tools/confirm_winner.py)
- **Settings:** winner, baseline and the wide baseline of question 7, `--budget 4800` (80 minutes), `--probes 40`, `--patience 0.25`, `--seed 0`. Training stops after
  20 minutes without a better validation score. The best checkpoint on the validation images is scored once on the test images.
- **Commands:** `uv run tools/confirm_winner.py --max-usd 6.5`, then
  `uv run tools/confirm_winner.py --max-usd 10 --control wide_baseline --set WIDTH=128`
- **Data:** `results/confirm-80min/`, written by the script: scores, curves, code and weights of each encoder

**Running since 1 January 2027.** The wide baseline was added before any test score was known. The scores will also appear in [`results.html`](results.html).

**Limits:** one seed each, so only a large gap counts. No version was tuned for longer training.

## 9. Does the gain carry over to CIFAR-100?

**Planned, not decided yet.** The proposal: winner, baseline and, depending on question 7, the wide baseline. Fixed training
time instead of early stopping, because without validation images the stopping point would be chosen on the test images.

## Adding a question

Copy a section: question, script, settings, command, data, result, answer, limits. Say how many seeds a number comes from, and add
a row to the table at the top.
