# auto-research-jepa

An agent improves a small JEPA by editing one training file. How it works and all commands: `README.md`.

## Checks

```bash
uv run pytest
uv run ruff check --fix && uv run ruff format
```

## Rules

- `src/auto_research_jepa/benchmark/` is fixed. Changing it makes old and new scores incomparable, so ask first.
- `experiment/program.md` is the research agent's prompt. The `train.py` it mentions is the agent's working copy,
  whichever file the loop started from.
- Modal runs cost money. Start one only when asked, always with `--max-usd`. Runs that do not depend on each other may
  go in parallel: each has its own container, and `runs/modal_spend.json` is locked while it is changed. Every open run is
  booked at its worst case, so the limit needs room for all of them. Never run two loops on the same tag.
- Do not edit or delete anything in `runs/`. It is not in git and holds the only copy of the results.
  `LEADERBOARD.md` is generated.
- Test images are for one final check, never for decisions.
- After new results or changed settings, commands or rules, update `docs/index.html` and `README.md`. Say how many
  seeds a number comes from.
- `docs/implementation.html` quotes `experiment/train_a10.py` with line numbers. Update it when that file changes.
- `TODO.md` is Oliver's personal list. Setup steps belong in the README.
