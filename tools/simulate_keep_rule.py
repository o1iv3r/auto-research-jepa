"""
What does the keep rule in decide.py keep, miss and cost? Simulates ideas with a known true gain.

    uv run tools/simulate_keep_rule.py --sd 0.77                  # noise in percentage points
    uv run tools/simulate_keep_rule.py --tag gpu1                 # noise measured in runs/gpu1
    uv run tools/simulate_keep_rule.py --sd 0.77 --screen-se 0 --stop-se 0.5    # another variant

First single ideas, then whole research runs with a fixed number of training runs. It assumes normally
distributed scores, the same noise for every version, and gains that add up. How good the agent's ideas
are is a guess (IDEAS), so compare rules with each other and do not read the progress as a forecast.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import decide

# share of ideas that help, their average gain, share without effect, average loss of the others
IDEAS = {
    "many good ideas": (0.30, 1.0, 0.30, 1.5),
    "some good ideas": (0.15, 0.7, 0.35, 1.0),
    "few good ideas": (0.10, 0.4, 0.40, 1.0),
}


def try_idea(gain, best, sd, rng):
    """gain: true level of the idea. Returns (kept, scores that count, training runs)."""
    if not decide.passes_screen(rng.gauss(gain, sd), best, sd):
        return False, [], 1
    fresh = []
    while (action := decide.confirm(fresh, best, sd)) == "more":
        fresh.append(rng.gauss(gain, sd))
    return action == "keep", fresh, 1 + len(fresh)


def draw_effect(kind, rng):
    good, gain, neutral, loss = IDEAS[kind]
    u = rng.random()
    if u < good:
        return rng.expovariate(1 / gain)
    return 0.0 if u < good + neutral else -rng.expovariate(1 / loss)


def research(kind, sd, runs, idea_cost, recheck_every, rng, baseline_seeds=10):
    """One research run. Returns the true gain of its final best, its score error, and the ideas tried."""
    best = {"level": 0.0, "scores": [rng.gauss(0, sd) for _ in range(baseline_seeds)], "parent": None}
    since = rounds = ideas = 0
    used = baseline_seeds
    while used < runs:
        if best["parent"] and rounds < decide.RECHECK_ROUNDS and since >= recheck_every:
            best["scores"] += [rng.gauss(best["level"], sd) for _ in range(decide.RECHECK_SEEDS)]
            used, rounds, since = used + decide.RECHECK_SEEDS, rounds + 1, 0
            if not decide.survives_recheck(best["scores"], best["parent"]["scores"]):
                best, rounds = best["parent"], decide.RECHECK_ROUNDS
        level = best["level"] + draw_effect(kind, rng)
        kept, fresh, cost = try_idea(level, best["scores"], sd, rng)
        used, since, ideas = used + cost + idea_cost, since + 1, ideas + 1
        if kept:
            best, since, rounds = {"level": level, "scores": fresh, "parent": best}, 0, 0
    return best["level"], decide.mean(best["scores"]) - best["level"], ideas


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--sd", type=float, help="noise of one seed, in percentage points")
    source.add_argument("--tag", help="take the noise from this run")
    p.add_argument("--best-seeds", type=int, default=decide.CONFIRM_SEEDS, help="seeds behind the best, for single ideas")
    p.add_argument("--runs", type=int, default=200, help="training runs per research run")
    p.add_argument("--idea-cost", type=float, default=0, help="what asking the agent costs, in training runs")
    p.add_argument("--recheck-every", type=int, default=5)
    p.add_argument("--screen-se", type=float, default=decide.SCREEN_SE)
    p.add_argument("--stop-se", type=float, default=decide.STOP_SE)
    p.add_argument("--repeats", type=int, default=3000, help="research runs simulated per line")
    args = p.parse_args()
    decide.SCREEN_SE, decide.STOP_SE = args.screen_se, args.stop_se
    sd = args.sd or 100 * json.loads((ROOT / "runs" / args.tag / "runs.json").read_text())["noise_sd"]

    rng = random.Random(0)
    print(f"noise of one seed: {sd:.2f} points, best with {args.best_seeds} seeds")
    print("true gain    kept   runs per idea")
    for gain in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
        ideas = [try_idea(gain, [rng.gauss(0, sd) for _ in range(args.best_seeds)], sd, rng) for _ in range(20_000)]
        print(f"{gain:+9.1f} {100 * decide.mean([i[0] for i in ideas]):6.1f}% {decide.mean([i[2] for i in ideas]):15.1f}")

    print(f"\n{args.runs} training runs, asking the agent costs {args.idea_cost:g} runs")
    print(f"{'':16s} true gain   worse than baseline   ideas tried   score too high by")
    for kind in IDEAS:
        level, error, ideas = zip(*(
            research(kind, sd, args.runs, args.idea_cost, args.recheck_every, rng) for _ in range(args.repeats)))
        print(f"{kind:16s} {decide.mean(level):+9.2f} {100 * decide.mean([v < 0 for v in level]):20.1f}% "
              f"{decide.mean(ideas):13.0f} {decide.mean(error):+19.2f}")


if __name__ == "__main__":
    main()
