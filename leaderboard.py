"""
Turn the run records into LEADERBOARD.md: the top 10, what worked and what did not.

    uv run leaderboard.py                       # rebuild LEADERBOARD.md
    uv run leaderboard.py --publish dec22       # copy a run to results/, so it can be committed

The loop calls this after every experiment. It reads results/*/runs.json (committed) and
runs/*/runs.json (local); for a tag in both places the local one counts.
"""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOP = 10


def mean(values):
    return sum(values) / len(values)


def judge(state):
    """
    Add to each finished experiment what it was up against at the time:
    score, gain over the best version it was derived from, and a verdict in words.
    """
    seeds, min_delta = state["config"]["seeds"], state["config"]["min_delta"]
    best = None   # (experiment name, score)
    judged = []
    for e in state["experiments"]:
        if e["status"] == "running":
            continue
        score = mean([r["val_acc"] for r in e["runs"]]) if e["runs"] else None
        gain = score - best[1] if best and score is not None else None
        if e["status"] == "rejected":
            verdict = "rejected before training"
        elif e["status"] == "crash":
            verdict = "crashed"
        elif e["status"] == "baseline":
            verdict = "baseline"
        elif e["status"] == "keep":
            verdict = "kept"
        elif abs(gain) < min_delta:
            verdict = "no clear difference"
        else:
            verdict = "worse"
        judged.append({**e, "score": score, "gain": gain, "verdict": verdict,
                       "parent": best[0] if best else None, "complete": len(e["runs"]) == seeds})
        if e["status"] in ("baseline", "keep"):
            best = e["exp"], score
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
    # An experiment dropped after one seed has too noisy a score to be ranked.
    ranked = sorted((e for e in entries if e["complete"] and e["status"] != "crash"), key=lambda e: -e["score"])
    average = lambda e, key: mean([r[key] for r in e["runs"]])
    out = [f"## {title}", "", f"### Top {TOP}", "", table(
        ["#", "Accuracy %", "Seeds", "Change", "Params (k)", "Steps", "Status", "Run"],
        [[i, pct(e["score"]), " / ".join(pct(r["val_acc"]) for r in e["runs"]), e["title"],
          f"{average(e, 'encoder_params_k'):.0f}", f"{average(e, 'num_steps'):.0f}", e["verdict"],
          f"{e['tag']}/{e['exp']}"] for i, e in enumerate(ranked[:TOP], 1)],
    )]

    kept = [e for e in entries if e["status"] == "keep"]
    out += ["", "### What worked", ""]
    if kept:
        out.append(table(
            ["Gain", "Change", "Hypothesis", "Built on", "Run"],
            [[pct(e["gain"], True), e["title"], e["hypothesis"], e["parent"], f"{e['tag']}/{e['exp']}"]
             for e in sorted(kept, key=lambda e: -e["gain"])],
        ))
    else:
        out.append("Nothing was kept yet.")

    dropped = [e for e in entries if e["status"] in ("discard", "crash", "rejected")]
    out += ["", "### What did not work", ""]
    if dropped:
        out.append(table(
            ["Gain", "Seeds run", "Verdict", "Change", "Hypothesis", "Compared with", "Run"],
            [[pct(e["gain"], True), len(e["runs"]), e["verdict"], e["title"], e["hypothesis"], e["parent"],
              f"{e['tag']}/{e['exp']}"]
             for e in sorted(dropped, key=lambda e: (e["gain"] is None, -(e["gain"] or 0)))],
        ))
    else:
        out.append("Nothing was dropped yet.")

    out += ["", "### Progress per run", ""]
    rows = []
    for tag, state in records.items():
        judged = judge(state)
        steps = [e for e in judged if e["status"] in ("baseline", "keep")]
        if steps:
            count = len(judged) - 1
            rows.append([tag, count, f"{sum(e['status'] == 'keep' for e in judged)} of {count}",
                         " → ".join(pct(e["score"]) for e in steps)])
    out.append(table(["Run", "Experiments", "Kept", "Best accuracy % over time"], rows))
    return "\n".join(out)


def render(records):
    groups = {}
    for tag, state in records.items():
        key = f"{state['hardware']}, {state['config']['budget']:.0f} s of training"
        groups.setdefault(key, {})[tag] = state
    intro = (
        "# Leaderboard\n\n"
        "Generated by `leaderboard.py`, do not edit. Scores are linear-probe accuracy on the validation "
        "images, averaged over seeds. **Gain** is in percentage points against the best version at that "
        "time, which the change was built on. Runs are only ranked together if hardware and time budget match."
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--publish", metavar="TAG", help="copy runs/TAG to results/TAG first")
    args = p.parse_args()
    if args.publish:
        publish(args.publish)
    write()
    print(f"Wrote {ROOT / 'LEADERBOARD.md'}")


if __name__ == "__main__":
    main()
