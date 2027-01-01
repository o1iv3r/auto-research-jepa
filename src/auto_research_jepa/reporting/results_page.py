"""
Turn the run records into docs/results.html, an interactive page: the best accuracy over time, the
gain of every idea, and which types of change the gains came from.

`jepa-leaderboard` and the loop write it together with LEADERBOARD.md, from the same records. The type and
short name of an idea come from results/idea_notes.json, which is edited by hand. Ideas missing there
are shown as "Not sorted yet" under their full title.
"""

import difflib
import json
import math
from pathlib import Path

from auto_research_jepa.paths import ROOT
from auto_research_jepa.reporting import leaderboard
from auto_research_jepa.research.keep_rule import mean
from auto_research_jepa.research.record import scores

TEMPLATE = Path(__file__).with_name("results_page.html")
UNSORTED = "Not sorted yet"
LEFT_OUT = {"dryrun-cpu"}  # a test of the loop with ideas prepared in advance, still in LEADERBOARD.md


def pooled_sd(entries):
    """Spread between seeds of the same version, over all versions with several seeds. None without any."""
    squares = freedom = 0
    for values in map(scores, entries):
        if len(values) > 1:
            squares += sum((v - mean(values)) ** 2 for v in values)
            freedom += len(values) - 1
    return math.sqrt(squares / freedom) if freedom else None


def change(root, tag, entry):
    """The diff against the version the idea was built on, None if the code is not on this machine."""
    old, new = (root / "runs" / tag / str(e) / "train.py" for e in (entry["parent"], entry["exp"]))
    if not (old.exists() and new.exists()):
        return None
    lines = difflib.unified_diff(old.read_text().splitlines(), new.read_text().splitlines(), lineterm="", n=2)
    return "\n".join(list(lines)[2:])  # without the two lines of file names


def describe(tag, state, notes, root):
    """What the page needs to know about one run, None if its baseline is not finished."""
    judged = {e["exp"]: e for e in leaderboard.judge(state)}
    everything = state["experiments"]
    kept = [e["exp"] for e in judged.values() if e["status"] in ("baseline", "keep")]
    if not kept:
        return None
    best = state.get("best") or kept[-1]
    # The next idea was built on the best of its time, which also accounts for a best that was dropped later.
    best_after = {e["exp"]: following["parent"] for e, following in zip(everything, everything[1:])}
    path = []  # the versions that lead to the best one
    step = best
    while step:
        path.append(step)
        step = judged[step]["parent"]

    sd = pooled_sd(judged.values())
    average = lambda e, key: mean([r[key] for r in e["runs"]]) if e["runs"] else None
    entries = []
    for exp, e in judged.items():
        parent = judged.get(e["parent"])
        note = notes.get(tag, {}).get(exp, {})
        counted = len(scores(e)) or len(e["runs"])  # an idea dropped at once has only its screening seed
        known = sd and parent and e["gain"] is not None
        entries.append(
            {
                "exp": exp,
                "n": int(exp.removeprefix("exp_")),
                "title": e["title"],
                "short": note.get("short", e["title"]),
                "type": note.get("type", UNSORTED),
                "hypothesis": e["hypothesis"],
                "status": e["status"],
                "parent": e["parent"],
                "score": e["score"],
                "counted": counted,
                "gain": e["gain"],
                "gain_error": sd * math.sqrt(1 / counted + 1 / len(scores(parent))) if known else None,
                "seeds": [r["val_acc"] for r in e["runs"]],
                "steps": average(e, "num_steps"),
                "params_k": average(e, "encoder_params_k"),
                "best_after": best_after.get(exp) or best,
                "contribution": e["score"] - parent["score"] if parent and exp in path else None,
                "diff": change(root, tag, e) if parent else None,
            }
        )
    return {
        "tag": tag,
        "hardware": state["hardware"],
        "budget": state["config"]["budget"],
        "best": best,
        "sd": sd,
        "screened": any(r["role"] == "screen" for e in judged.values() for r in e["runs"]),
        "entries": entries,
    }


def final_checks(root):
    """Results of tools/confirm_winner.py: winner and baseline trained for longer, scored once on the test images."""
    checks = []
    for path in sorted((root / "results").glob("*/winner.json")):
        baseline = path.with_name("baseline.json")
        if baseline.exists():
            sides = {"winner": json.loads(path.read_text()), "baseline": json.loads(baseline.read_text())}
            wide = path.with_name("wide_baseline.json")
            if wide.exists():
                sides["wide_baseline"] = json.loads(wide.read_text())
            checks.append({"name": path.parent.name, **sides})
    return checks


def render(records, notes, root=ROOT):
    shown = {tag: state for tag, state in records.items() if tag not in LEFT_OUT}
    runs = [run for tag, state in shown.items() if (run := describe(tag, state, notes, root))]
    runs.sort(key=lambda run: -len(run["entries"]))
    data = json.dumps({"runs": runs, "final": final_checks(root), "unsorted": UNSORTED}).replace(
        "<", "\\u003c"
    )  # cannot end the script element
    return TEMPLATE.read_text().replace("__DATA__", data)


def write(root=ROOT):
    path = root / "results" / "idea_notes.json"
    page = render(leaderboard.load_records(root), json.loads(path.read_text()) if path.exists() else {}, root)
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "results.html").write_text(page)
