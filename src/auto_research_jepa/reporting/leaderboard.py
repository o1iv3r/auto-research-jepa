"""
Turn the run records into LEADERBOARD.md: the top 10, what worked and what did not.

    uv run jepa-leaderboard                       # rebuild LEADERBOARD.md and docs/results.html
    uv run jepa-leaderboard --publish dec22       # copy a run to results/, so it can be committed

The loop calls this after every experiment. It reads results/*/runs.json (committed) and
runs/*/runs.json (local); for a tag in both places the local one counts.
"""

import argparse
import json
import math
import shutil

from auto_research_jepa.paths import ROOT
from auto_research_jepa.research.keep_rule import CONFIRM_SEEDS, mean

TOP = 10


def upgrade(state):
    """Records from before the keep rule used measured noise lack a few fields. Fill them in."""
    best = None
    for e in state["experiments"]:
        if "score" in e:
            return state
        e["score"] = mean([r["val_acc"] for r in e["runs"]]) if e["runs"] else None
        e["parent"] = best["exp"] if best else None
        e["gain"] = e["score"] - best["score"] if best and e["runs"] else None
        for r in e["runs"]:
            r["role"] = "confirm"  # the old rule used all seeds alike
        if e["status"] in ("baseline", "keep"):
            best = e
    return state


def verdict(state, entry):
    """The status in words."""
    if entry["status"] == "discard":
        noise = state.get("noise_sd") or state["config"].get("min_delta", 0)
        return "no clear difference" if entry["gain"] > -noise else "worse"
    return {
        "baseline": "baseline",
        "keep": "kept",
        "dropped": "gain gone on recheck",
        "crash": "crashed",
        "rejected": "rejected before training",
    }[entry["status"]]


def judge(state):
    """
    All finished experiments with a verdict, the uncertainty of the score, and whether they had
    enough seeds to be ranked.
    """
    full = state["config"].get("seeds", CONFIRM_SEEDS)
    sd = state.get("noise_sd")
    judged = []
    for e in upgrade(state)["experiments"]:
        if e["status"] == "running":
            continue
        fresh = sum(r["role"] != "screen" for r in e["runs"])
        judged.append(
            {
                **e,
                "verdict": verdict(state, e),
                "fresh": fresh,
                "complete": fresh >= full or e["status"] == "baseline",
                "error": sd / math.sqrt(fresh) if sd and fresh else None,
            }
        )
    return judged


def load_records(root):
    records = {}
    for folder in ("results", "runs"):
        for path in sorted((root / folder).glob("*/runs.json")):
            records[path.parent.name] = json.loads(path.read_text())
    return records


def table(header, rows):
    clean = lambda cell: " ".join(str(cell).split()).replace("|", "\\|")
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(clean(c) for c in line) + " |" for line in lines)


def pct(value, sign=False):
    return "" if value is None else f"{100 * value:{'+' if sign else ''}.2f}"


def section(title, records):
    """One leaderboard for all runs with the same hardware and time budget."""
    entries = [dict(e, tag=tag) for tag, state in records.items() for e in judge(state)]
    # Ideas that were dropped early have too few seeds for a fair rank.
    ranked = sorted((e for e in entries if e["complete"] and e["status"] != "crash"), key=lambda e: -e["score"])
    average = lambda e, key: mean([r[key] for r in e["runs"]])
    out = [
        f"## {title}",
        "",
        f"### Top {TOP}",
        "",
        table(
            ["#", "Accuracy %", "±", "Seeds", "Change", "Params (k)", "Steps", "Status", "Run"],
            [
                [
                    i,
                    pct(e["score"]),
                    pct(e["error"]),
                    e["fresh"],
                    e["title"],
                    f"{average(e, 'encoder_params_k'):.0f}",
                    f"{average(e, 'num_steps'):.0f}",
                    e["verdict"],
                    f"{e['tag']}/{e['exp']}",
                ]
                for i, e in enumerate(ranked[:TOP], 1)
            ],
        ),
    ]

    kept = [e for e in entries if e["status"] == "keep"]
    out += ["", "### What worked", ""]
    if kept:
        out.append(
            table(
                ["Gain", "Change", "Hypothesis", "Built on", "Run"],
                [
                    [pct(e["gain"], True), e["title"], e["hypothesis"], e["parent"], f"{e['tag']}/{e['exp']}"]
                    for e in sorted(kept, key=lambda e: -e["gain"])
                ],
            )
        )
    else:
        out.append("Nothing was kept yet.")

    dropped = [e for e in entries if e["status"] in ("discard", "dropped", "crash", "rejected")]
    out += ["", "### What did not work", ""]
    if dropped:
        out.append(
            table(
                ["Gain", "Seeds run", "Verdict", "Change", "Hypothesis", "Compared with", "Run"],
                [
                    [
                        pct(e["gain"], True),
                        len(e["runs"]),
                        e["verdict"],
                        e["title"],
                        e["hypothesis"],
                        e["parent"],
                        f"{e['tag']}/{e['exp']}",
                    ]
                    for e in sorted(dropped, key=lambda e: (e["gain"] is None, -(e["gain"] or 0)))
                ],
            )
        )
    else:
        out.append("Nothing was dropped yet.")

    out += ["", "### Progress per run", ""]
    rows = []
    for tag, state in records.items():
        judged = judge(state)
        steps = [e for e in judged if e["status"] in ("baseline", "keep")]
        noise = state.get("noise_sd")
        if steps:
            count = len(judged) - 1
            rows.append(
                [
                    tag,
                    count,
                    f"{sum(e['status'] == 'keep' for e in judged)} of {count}",
                    pct(noise),
                    " → ".join(pct(e["score"]) for e in steps),
                ]
            )
    out.append(table(["Run", "Experiments", "Kept", "Noise of one seed", "Best accuracy % over time"], rows))
    return "\n".join(out)


def render(records):
    groups = {}
    for tag, state in records.items():
        key = f"{state['hardware']}, {state['config']['budget']:.0f} s of training"
        groups.setdefault(key, {})[tag] = state
    intro = (
        "# Leaderboard\n\n"
        "Generated by `jepa-leaderboard`, do not edit. Scores are linear-probe accuracy on the validation "
        "images. They leave out the first seed of an idea, which only decides whether it gets more seeds. "
        "**±** is the standard error. **Gain** is in percentage points against the version the change was "
        "built on, the best at that time. Runs are only ranked together if hardware and time budget match."
    )
    if any(not s.get("noise_sd") for s in records.values()):
        intro += (
            " Runs without a noise figure were decided by an older rule: two seeds, both counted, "
            "and a fixed threshold."
        )
    return "\n\n".join([intro, *(section(k, v) for k, v in sorted(groups.items()))]) + "\n"


def write(root=ROOT):
    records = {t: s for t, s in load_records(root).items() if any(e["status"] != "running" for e in s["experiments"])}
    if records:
        (root / "LEADERBOARD.md").write_text(render(records))


def publish(tag, root=ROOT):
    source, target = root / "runs" / tag, root / "results" / tag
    if not (source / "runs.json").exists():
        raise SystemExit(f"No record in {source}")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(source / "runs.json", target)
    if (source / "best" / "train.py").exists():
        shutil.copy(source / "best" / "train.py", target / "best_train.py")
    print(f"Copied to {target}")


def main():
    from auto_research_jepa.reporting import results_page  # which itself uses this module

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--publish", metavar="TAG", help="copy runs/TAG to results/TAG first")
    args = p.parse_args()
    if args.publish:
        publish(args.publish)
    write()
    results_page.write()
    print(f"Wrote {ROOT / 'LEADERBOARD.md'} and {ROOT / 'docs' / 'results.html'}")


if __name__ == "__main__":
    main()
