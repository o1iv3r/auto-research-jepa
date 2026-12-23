"""
The keep rule: when does a change become the new best?

New ideas and the current best are treated alike: whoever has the higher average wins.

1. Screen.  One seed. An idea that does not reach the best's average is dropped (SCREEN_SE).
2. Confirm. CONFIRM_SEEDS fresh seeds, fewer if the idea falls clearly behind (STOP_SE). If their
   average is above the best's average, the idea is the new best. The screening score does not count: it had to be high enough to get here.
3. Recheck. The best is run again later with new seeds, which count towards its average. If that
   falls to the average of the version it replaced, that version is the best again.

Noise is the standard deviation of the baseline's accuracy over its seeds.
`tools/simulate_keep_rule.py` shows what the rule keeps, misses and costs.
"""

import math

SCREEN_SE = 0.0        # how far below the best the first seed may be, in standard errors of one seed
STOP_SE = 0.5          # stop confirming once the fresh average is this many standard errors below, None: never
CONFIRM_SEEDS = 4
RECHECK_SEEDS = 2      # new seeds per recheck
RECHECK_ROUNDS = 2     # rechecks per kept change
MIN_SD = 0.001         # a handful of seeds can agree by accident


def mean(values):
    return sum(values) / len(values)


def noise_sd(scores):
    """Sample standard deviation of single-seed scores."""
    center = mean(scores)
    return max(MIN_SD, math.sqrt(sum((s - center) ** 2 for s in scores) / (len(scores) - 1)))


def passes_screen(score, best, sd):
    """score: the first seed. best: the scores that count for the current best. sd: noise of one seed."""
    return score >= mean(best) - SCREEN_SE * sd


def confirm(fresh, best, sd):
    """What to do after the fresh seeds so far: "more", "keep" or "discard"."""
    if len(fresh) >= CONFIRM_SEEDS:
        return "keep" if mean(fresh) > mean(best) else "discard"
    if fresh and STOP_SE is not None and mean(fresh) < mean(best) - STOP_SE * sd / math.sqrt(len(fresh)):
        return "discard"
    return "more"


def survives_recheck(scores, parent):
    """scores: all that count for a kept change, rechecks included. parent: those of what it replaced."""
    return mean(scores) > mean(parent)
