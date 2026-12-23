"""
How often does the keep rule in decide.py get it right? Simulates ideas with a known true gain.

    uv run tools/simulate_keep_rule.py --sd 0.77                  # noise in percentage points
    uv run tools/simulate_keep_rule.py --tag gpu1                 # noise measured in runs/gpu1

It assumes normally distributed scores, the same noise for every version, and a current best with
as many unselected seeds as the baseline.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import decide


def simulate(gain, sd, best_seeds, rng):
    """One idea. Returns (kept, still kept after all rechecks, training runs until the decision)."""
    draw = lambda center: rng.gauss(center, sd)
    best = [draw(0) for _ in range(best_seeds)]
    if not decide.passes_screen(draw(gain), best):
        return False, False, 1
    fresh = []
    while (action := decide.confirm(fresh, best, sd)) == "more":
        fresh.append(draw(gain))
    if action == "discard":
        return False, False, 1 + len(fresh)
    rechecks = []
    for _ in range(decide.RECHECK_ROUNDS):
        rechecks += [draw(gain) for _ in range(decide.RECHECK_SEEDS)]
        if not decide.survives_recheck(rechecks, best):
            return True, False, 1 + len(fresh)
    return True, True, 1 + len(fresh)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--sd", type=float, help="noise of one seed, in percentage points")
    source.add_argument("--tag", help="take the noise from this run")
    p.add_argument("--best-seeds", type=int, default=10)
    p.add_argument("--ideas", type=int, default=20_000, help="simulated ideas per line")
    args = p.parse_args()
    sd = args.sd or 100 * json.loads((ROOT / "runs" / args.tag / "runs.json").read_text())["noise_sd"]

    rng = random.Random(0)
    print(f"noise of one seed: {sd:.2f} points, best with {args.best_seeds} seeds")
    print("true gain   kept   after rechecks   runs per idea")
    for gain in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0):
        kept, final, runs = zip(*(simulate(gain, sd, args.best_seeds, rng) for _ in range(args.ideas)))
        print(f"{gain:+9.1f} {100 * decide.mean(kept):6.1f}% {100 * decide.mean(final):15.1f}% {decide.mean(runs):15.2f}")


if __name__ == "__main__":
    main()
