"""Phase 1 Regression Contract: Shared Daily Market Outlook and Risk-Stage Routing.

Addresses the defect where individual analysts ran ad-hoc, hallucinated macro queries,
treated missing news as adverse market sentiment, and crowded out ticker-specific theses
before risk debates.
"""

from tests.phase_regression_fixtures import _decision_state, snapshot
from tradingagents.agents.utils.agent_utils import get_analyst_context
from tradingagents.agents.utils.market_outlook import (
    MarketOutlookDecision,
    assess_market_outlook,
    get_market_outlook_instruction,
    validate_market_outlook,
)


class _FakeStructured:
    def __init__(self, result):
        self.result = result
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.result


class _FakeModel:
    def __init__(self, result):
        self.structured = _FakeStructured(result)

    def with_structured_output(self, schema):
        assert schema is MarketOutlookDecision
        return self.structured


def test_phase1_market_outlook_module_and_schema():
    """Verify that MarketOutlookDecision exists and produces a structured 2-3 session stance."""
    model = _FakeModel(
        MarketOutlookDecision(
            stance="MIXED",
            summary="Breadth is mixed; two-session direction is unresolved.",
            supporting_evidence=["Mean five-session return is -3%."],
            opposing_evidence=["Near-term momentum is slowing."],
            uncertainties=["Market news is unavailable."],
        )
    )
    result = assess_market_outlook(snapshot(), "2026-08-19", model, news_text="")

    assert result["stance"] == "MIXED"
    assert result["news_status"] == "UNAVAILABLE"
    assert result["data_date"] == "2026-08-18"
    assert result["horizon_exchange_sessions"] == 3
    issues = validate_market_outlook(result, "2026-08-19", "2026-08-18")
    assert issues == []


def test_phase1_missing_news_is_not_treated_as_adverse_sentiment():
    """Verify that missing news does not become negative market sentiment."""
    model = _FakeModel(
        MarketOutlookDecision(
            stance="MIXED",
            summary="A rebound is possible, but direction is unresolved.",
            supporting_evidence=["Mean five-session return is -3%."],
            opposing_evidence=["Short-term volatility is elevated."],
            uncertainties=["Market news is unavailable."],
        )
    )
    result = assess_market_outlook(snapshot(), "2026-08-19", model, news_text="")

    assert len(model.structured.prompts) > 0
    assert "news unavailable is not bearish" in model.structured.prompts[0].lower()
    assert result["stance"] == "MIXED"
    assert result["news_status"] == "UNAVAILABLE"


def test_phase1_risk_stage_isolation_excludes_analysts():
    """Verify that ticker technical/fundamental analysts do not receive market outlook in prompt context."""
    state = _decision_state()
    state["market_outlook_context"] = {
        "stance": "MIXED",
        "data_date": "2026-08-18",
        "news_status": "UNAVAILABLE",
        "summary": "Advisory Market Outlook: MIXED breadth.",
        "supporting_evidence": ["Mean five-session return is -3%."],
        "opposing_evidence": ["Volatility is high."],
        "uncertainties": ["News unavailable."],
    }

    # Analyst context for Market/Fundamental/Sentiment/News analysts
    analyst_ctx = get_analyst_context(state)
    assert "Advisory Market Outlook" not in analyst_ctx

    # Risk instruction is isolated and explicitly provided to Risk debators / PM
    instruction = get_market_outlook_instruction(state)
    assert "Advisory Market Outlook" in instruction


def test_phase1_string_serialized_market_outlook_handled_gracefully():
    """Verify that string-serialized market outlook (e.g. from legacy states or mocks) does not crash and degrades to UNKNOWN."""
    state = _decision_state()
    state["market_outlook_context"] = "Advisory Market Outlook: MIXED breadth."

    instruction = get_market_outlook_instruction(state)
    assert "MARKET OUTLOOK: UNKNOWN" in instruction
