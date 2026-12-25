"""
The research loop: get a proposal, train it, keep it or drop it, repeat.

This file only decides what happens next. The parts it puts together:

    agents.py       ask Claude for a proposal
    briefing.py     what the agent gets to see
    code_rules.py   what the agent's code may do
    trainers.py     train one seed, here or on Modal
    keep_rule.py    when a change becomes the new best
    record.py       runs.json and the files derived from it
"""

import shutil
import time

from auto_research_jepa.paths import ROOT
from auto_research_jepa.reporting import leaderboard, mlflow_log, results_page
from auto_research_jepa.research import agents, briefing, keep_rule
from auto_research_jepa.research.code_rules import check_code
from auto_research_jepa.research.record import RunRecord, scores, summary

MAX_AGENT_FAILURES = 3  # in a row


class LoopError(RuntimeError):
    """The loop cannot go on. The record is complete up to this point."""


class Loop:
    def __init__(self, args, trainer, root=ROOT):
        """args: the options of cli.py. root: the directory with runs/ and LEADERBOARD.md."""
        self.args, self.trainer, self.root = args, trainer, root
        config = {k: getattr(args, k) for k in ("budget", "baseline_seeds", "recheck_every", "device")}
        self.record = RunRecord(root / "runs" / args.tag, config, trainer.hardware())

    def run(self):
        record, args = self.record, self.args
        record.load(may_continue=args.resume or args.proposal)
        if not record.experiments:
            record.add(agents.Proposal(args.baseline.read_text(), f"unmodified {args.baseline.name}", ""))
        if record.experiments[-1]["status"] == "running":  # the baseline, or one that was interrupted
            self.finish()

        failures = done = 0
        while done < (1 if args.proposal else args.experiments):
            self.recheck()
            if self.step():
                done, failures = done + 1, 0
                continue
            failures += 1
            if args.proposal or failures == MAX_AGENT_FAILURES:
                raise LoopError("Stopping: no usable proposal from the agent. Continue later with --resume.")
            time.sleep(60 * failures)
        print(
            f"\nBest: {record.best}, val_acc {keep_rule.mean(record.best_scores()):.4f}, "
            f"code in {record.best_dir / 'train.py'}"
        )

    def step(self):
        """One experiment. Returns False if the agent gave nothing usable."""
        # Do not ask the agent for an experiment there is no money to finish.
        self.trainer.check_funds(1 + keep_rule.CONFIRM_SEEDS)
        try:
            proposal = self.propose()
        except agents.AgentError as e:
            print(f"[{self.record.next_name()}] agent failed: {e}", flush=True)
            return False

        problem = check_code(proposal.code)
        if proposal.code == (self.record.best_dir / "train.py").read_text():
            problem = "train.py is unchanged"
        if problem:
            proposal.hypothesis += f" [rejected: {problem}]"
        self.record.add(proposal, "rejected" if problem else "running")
        self.finish()
        return True

    def propose(self):
        args = self.args
        if args.proposal:
            return agents.Proposal(args.proposal.read_text(), args.title, args.hypothesis)
        workspace = self.record.dir / self.record.next_name() / "workspace"
        try:
            briefing.make_workspace(self.record, workspace)
            situation = briefing.situation(self.record, args.budget)
            return agents.AGENTS[args.agent](workspace, situation, args.model, args.effort)
        finally:
            shutil.rmtree(workspace, ignore_errors=True)

    def finish(self):
        """Run the last experiment on record to its decision, from wherever it stands."""
        entry = self.record.experiments[-1]
        if entry["status"] == "running":
            if entry["parent"] is None:
                self.finish_baseline(entry)
            else:
                with self.trainer.series():
                    entry["status"] = self.evaluate(entry)
            self.record.rate(entry)
            if entry["status"] in ("baseline", "keep"):
                self.record.best = entry["exp"]
            self.record.save()
        self.report(entry)

    def finish_baseline(self, entry):
        """Its seeds also measure the noise."""
        print(f"Baseline: {self.args.baseline_seeds} seeds, {self.args.budget:.0f}s each", flush=True)
        with self.trainer.series():
            while len(entry["runs"]) < self.args.baseline_seeds:
                if not self.train(entry, "baseline"):
                    self.record.experiments.pop()  # so that a fixed train.py is used next time
                    self.record.save()
                    raise LoopError(f"The baseline crashed, see {self.record.dir / entry['exp']}")
        entry["status"] = "baseline"
        self.record.noise_sd = keep_rule.noise_sd(scores(entry))
        print(f"Noise: one seed has a standard deviation of {self.record.noise_sd:.4f}", flush=True)

    def evaluate(self, entry):
        """
        Apply the keep rule. It only looks at the seeds on record, so an interrupted experiment
        goes on where it stopped. Returns the new status.
        """
        best, sd = scores(self.record.entry(entry["parent"])), self.record.noise_sd
        if not entry["runs"] and not self.train(entry, "screen"):
            return "crash"
        if not keep_rule.passes_screen(entry["runs"][0]["val_acc"], best, sd):
            return "discard"
        while (action := keep_rule.confirm(scores(entry), best, sd)) == "more":
            if not self.train(entry, "confirm"):
                return "crash"
        return action

    def recheck(self):
        """Every few experiments, give the best new seeds, which count. Go back to its parent if the gain is gone."""
        record = self.record
        entry = record.entry(record.best)
        if entry["parent"] is None:
            return
        rounds = entry["recheck_at"]
        if len(rounds) == entry["rechecks_done"]:  # none under way: is one due?
            since = rounds[-1] if rounds else record.experiments.index(entry) + 1
            if len(rounds) == keep_rule.RECHECK_ROUNDS or len(record.experiments) - since < self.args.recheck_every:
                return
            rounds.append(len(record.experiments))
            record.save()
        print(f"Rechecking {entry['exp']} with new seeds", flush=True)
        fresh = sum(r["role"] == "recheck" for r in entry["runs"])
        crashed = False
        with self.trainer.series():
            while not crashed and fresh < len(rounds) * keep_rule.RECHECK_SEEDS:
                # It ran before, so give a failure that has nothing to do with the code a second chance.
                crashed = not self.train(entry, "recheck") and not self.train(entry, "recheck")
                fresh += 1
        entry["rechecks_done"] = len(rounds)
        record.rate(entry)
        if crashed or not keep_rule.survives_recheck(scores(entry), scores(record.entry(entry["parent"]))):
            entry["status"] = "dropped"
            record.best = entry["parent"]
        record.save()
        self.report(entry)

    def train(self, entry, role):
        """One more seed for an experiment, saved at once. Returns False if it crashed."""
        result = self.trainer.train(self.record.dir / entry["exp"], len(entry["runs"]))
        if result is None:
            return False
        entry["runs"].append({**result, "role": role})
        self.record.save()
        return True

    def report(self, entry):
        row = summary(entry)
        print(
            f"[{row['exp']}] {row['status']:8s} {row['val_acc'] or '-':7s} {row['gain']:8s} {row['title']}", flush=True
        )
        leaderboard.write(self.root)
        try:
            results_page.write(self.root)
        except Exception as e:  # a page must never stop the research
            print(f"docs/results.html was not updated: {type(e).__name__}: {e}", flush=True)
        if self.args.mlflow:
            try:
                mlflow_log.sync(self.args.tag, self.root)
            except Exception as e:  # tracking must never stop the research
                print(f"MLflow logging failed, runs.json is complete: {type(e).__name__}: {e}", flush=True)
