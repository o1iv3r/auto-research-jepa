# auto-research-jepa

An AI agent improves a small JEPA, a network that learns to see without labels. It edits one training file, a fixed
harness trains it for five minutes and scores it, and the change is kept only if it is better. Then it starts over. This is
[autoresearch](https://github.com/karpathy/autoresearch) for a JEPA instead of a GPT.

## Result

The score is the accuracy of a linear probe on frozen features on CIFAR-10. The baseline is
[LeJEPA](https://arxiv.org/abs/2511.08544) on a small ResNet. The agent tried 35 ideas and 11 were kept.

| | Baseline | Best version |
|---|---|---|
| 5 minutes of training, validation images | 78.76% (10 seeds) | **88.49%** (4 seeds) |
| up to 80 minutes, test images | 86.06% (1 seed) | **91.18%** (1 seed) |

The changes themselves are known techniques. The agent found and combined them.

## Quick start

Needs [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/o1iv3r/auto-research-jepa
cd auto-research-jepa
uv sync
uv run jepa-prepare                             # download CIFAR-10, about 145 MB
uv run jepa-run                                 # train and score the baseline once, 5 minutes
uv run jepa-loop --tag first --experiments 10   # let the agent work, needs Claude Code
```

[Running it](docs/running.html) covers API keys, GPUs on Modal with a spending limit, and resuming.

## Documentation

The pages are in `docs/`. Open them in a browser, no server needed.

- [Explainer](docs/index.html): what a JEPA is and how the loop works, with interactive figures
- [Methodology](docs/methodology.html): data, score, rules for the agent, and when a change is kept
- [Experiments](docs/experiments.html): each research question with its script, settings and result
- [Results](docs/results.html): every idea of the agent with its gain and code, also as a [leaderboard](LEADERBOARD.md)
- [Code walkthrough](docs/implementation.html): the baseline line by line, then the best version
- [Running it](docs/running.html): setup, options, costs

## Development

```bash
uv run pytest
uv run ruff check --fix && uv run ruff format
```

## Credits

Design from [karpathy/autoresearch](https://github.com/karpathy/autoresearch). Method from
[LeJEPA](https://arxiv.org/abs/2511.08544) by Balestriero and LeCun; SIGReg is implemented here from the paper, because the
reference code is licensed for non-commercial use only.
