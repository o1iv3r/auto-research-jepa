"""The record of what was spent on GPUs this month, and the limit that is checked before every run."""

import json
from datetime import datetime, timezone
from pathlib import Path

from auto_research_jepa.paths import ROOT

LEDGER_PATH = ROOT / "runs" / "modal_spend.json"


class RunnerError(RuntimeError):
    """The run could not be carried out for a reason unrelated to the candidate."""


class Ledger:
    """
    Spending of the current calendar month (UTC) across all tags, in one JSON file.

    A run is booked at its worst case before it starts and corrected afterwards, so a crash or
    Ctrl-C in between counts too much, never too little.
    """

    def __init__(self, path, max_usd):
        self.path, self.max_usd = Path(path), max_usd

    def _entries(self):
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def spent(self):
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        return sum(e["usd"] for e in self._entries() if e["time"].startswith(month))

    def check(self, usd):
        if self.spent() + usd > self.max_usd:
            raise RunnerError(
                f"spending limit: ${self.spent():.2f} of ${self.max_usd:.2f} used this month, "
                f"and the next step could cost up to ${usd:.2f}"
            )

    def book(self, usd, note):
        self.check(usd)
        entries = self._entries()
        entries.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "usd": usd, "note": note})
        self._write(entries)
        return len(entries) - 1

    def correct(self, index, usd):
        entries = self._entries()
        entries[index]["usd"] = round(usd, 5)
        self._write(entries)

    def _write(self, entries):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, indent=1) + "\n")
        tmp.replace(self.path)
