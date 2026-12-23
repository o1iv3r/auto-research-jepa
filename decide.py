"""
The keep rule: when is a change better than the current best, and not just lucky?

All thresholds are multiples of the measured noise: the standard deviation of the baseline's
accuracy over its seeds. Three ideas:

1. Screen.  One seed. An idea that does not beat the current best is dropped at once, so only ideas
   that could reach the top cost more runs.
2. Confirm. Up to CONFIRM_SEEDS fresh seeds. The screening score is not used any more: it was
   picked for being high, so it is biased upwards. The idea is dropped as soon as the fresh seeds
   average no better than the best, and kept if after all of them the gain is clear of the noise.
3. Recheck. A kept change is run again later with new seeds. These were not selected for
   anything, so if they no longer show a gain, the change is dropped and its parent is the best again.

`tools/simulate_keep_rule.py` shows how often this keeps useless ideas and misses real gains.
"""

import math

CONFIRM_SEEDS = 4
KEEP_Z = 1.64          # keep if the gain is this many standard errors above zero
RECHECK_SEEDS = 2      # new seeds per recheck
RECHECK_ROUNDS = 2     # rechecks per kept change
MIN_SD = 0.001         # a handful of seeds can agree by accident


def mean(values):
    return sum(values) / len(values)


def noise_sd(scores):
    """Sample standard deviation of single-seed scores."""
    center = mean(scores)
    return max(MIN_SD, math.sqrt(sum((s - center) ** 2 for s in scores) / (len(scores) - 1)))


def threshold(sd, seeds, best_seeds):
    """Smallest gain that counts as real, given how many seeds stand behind each side."""
    return KEEP_Z * sd * math.sqrt(1 / seeds + 1 / best_seeds)


def passes_screen(score, best):
    """score: the first seed. best: list of the current best's unselected scores."""
    return score > mean(best)


def confirm(fresh, best, sd):
    """What to do after the fresh seeds so far: "more", "keep" or "discard"."""
    if fresh:
        gain = mean(fresh) - mean(best)
        if gain <= 0:
            return "discard"
        if len(fresh) >= CONFIRM_SEEDS:
            return "keep" if gain >= threshold(sd, len(fresh), len(best)) else "discard"
    return "more"


def survives_recheck(rechecks, parent):
    """rechecks: all scores from rechecks of a kept change. parent: scores of what it replaced."""
    return mean(rechecks) > mean(parent)
