"""When a change is kept."""

from auto_research_jepa.research import keep_rule


def test_the_higher_average_wins_without_a_margin(monkeypatch):
    best = [0.5] * 10
    assert keep_rule.passes_screen(0.501, best, sd=0.01) and not keep_rule.passes_screen(0.499, best, sd=0.01)
    assert keep_rule.confirm([0.501] * 4, best, sd=0.01) == "keep"
    assert keep_rule.confirm([0.5] * 4, best, sd=0.01) == "discard"
    assert keep_rule.confirm([0.496], best, sd=0.01) == "more"
    assert keep_rule.confirm([0.494], best, sd=0.01) == "discard"          # clearly behind
    assert keep_rule.confirm([0.496] * 2, best, sd=0.01) == "discard"      # more seeds, less doubt
    monkeypatch.setattr(keep_rule, "STOP_SE", None)
    assert keep_rule.confirm([0.3] * 3, best, sd=0.01) == "more"
