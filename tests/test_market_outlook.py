from copy import deepcopy

import pytest

from tradingagents.agents.utils.agent_utils import get_analyst_context, get_data_quality_instruction
from tradingagents.agents.utils.market_outlook import (
    MarketOutlookDecision,
    assess_market_outlook,
    get_market_outlook_instruction,
    validate_market_outlook,
)
from tradingagents.graph.propagation import Propagator
from tests.test_market_regime_context import snapshot


class FakeStructured:
    def __init__(self, result):
        self.result = result
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.result, list):
            value = self.result.pop(0)
            if isinstance(value, Exception):
                raise value
            return value
        return self.result


class FakeModel:
    def __init__(self, result):
        self.structured = FakeStructured(result)

    def with_structured_output(self, schema):
        assert schema is MarketOutlookDecision
        return self.structured


def outlook():
    return {
        "schema_version": 1,
        "run_date": "2026-08-19",
        "data_date": "2026-08-18",
        "horizon_exchange_sessions": 3,
        "stance": "MIXED",
        "summary": "Recent breadth is weak but a short rebound is unresolved.",
        "supporting_evidence": ["Universe mean_return_5d: -3%."],
        "opposing_evidence": ["No confirmed two-session direction."],
        "uncertainties": ["Market news unavailable."],
        "news_status": "UNAVAILABLE",
        "news_text": "",
        "market_regime_context": snapshot(),
    }


def test_one_outlook_uses_dated_facts_and_missing_news_is_not_bearish():
    model = FakeModel(MarketOutlookDecision(
        stance="MIXED", summary="A rebound is possible, but not established.",
        supporting_evidence=["Mean five-session return is -3%."],
        opposing_evidence=["Short-term direction is unresolved."],
        uncertainties=["No usable market headlines."],
    ))
    result = assess_market_outlook(snapshot(), "2026-08-19", model, news_text="")
    assert result["stance"] == "MIXED"
    assert result["news_status"] == "UNAVAILABLE"
    assert "news unavailable is not bearish" in model.structured.prompts[0].lower()
    assert validate_market_outlook(result, "2026-08-19", "2026-08-18") == []


@pytest.mark.parametrize("run_date,data_date,returns,breadth,stance", [
    ("2026-08-28", "2026-08-27", (0.003, 0.011), 0.532, "SUPPORTIVE"),
    ("2026-09-24", "2026-09-23", (0.0217, -0.0315), 0.321, "MIXED"),
    ("2026-10-26", "2026-10-23", (-0.0425, -0.0671), 0.121, "ADVERSE"),
])
def test_dated_market_conditions_support_all_directional_outlook_responses(
    run_date, data_date, returns, breadth, stance,
):
    # Rounded facts from the dated full-universe LSTM artifacts; the LLM is mocked.
    source = snapshot()
    source["run_date"] = run_date
    source["data_date"] = data_date
    source["values"].update({
        "mean_return_5d": returns[0],
        "mean_return_20d": returns[1],
        "above_sma50_fraction": breadth,
    })
    model = FakeModel(MarketOutlookDecision(
        stance=stance,
        summary=f"The next sessions have a {stance.lower()} market backdrop, not a ticker action.",
        supporting_evidence=["Dated five- and twenty-session universe returns were reviewed."],
        opposing_evidence=["A near-term reversal remains possible."],
        uncertainties=["Historical breadth cannot establish the next three sessions."],
    ))
    result = assess_market_outlook(source, run_date, model)
    assert result["stance"] == stance
    assert result["market_regime_context"] == source
    assert validate_market_outlook(result, run_date, data_date) == []
    prompt = model.structured.prompts[0]
    assert f"{returns[0]:.2%}" in prompt
    assert f"{breadth:.2%}" in prompt
    state = Propagator().create_initial_state(
        "EXAMPLE.NS", run_date, market_regime_context=source,
        market_outlook_context=result,
    )
    assert stance in get_market_outlook_instruction(state)
    assert "MARKET_OUTLOOK_UNAVAILABLE" not in state["data_quality_tags"]


@pytest.mark.parametrize("change", [
    {"run_date": "2026-08-20"},
    {"data_date": "2026-08-17"},
    {"horizon_exchange_sessions": 7},
    {"stance": "BULL"},
])
def test_mismatched_outlook_is_rejected(change):
    value = outlook()
    value.update(change)
    assert validate_market_outlook(value, "2026-08-19", "2026-08-18")


def test_outlook_replaces_direct_regime_prompt_and_is_downstream_only():
    value = outlook()
    state = Propagator().create_initial_state(
        "EXAMPLE.NS", "2026-08-19",
        market_regime_context=deepcopy(value["market_regime_context"]),
        market_outlook_context=value,
    )
    assert "mean_return_20d" not in get_analyst_context(state)
    assert "MARKET REGIME CONTEXT" not in get_data_quality_instruction(state)
    note = get_market_outlook_instruction(state)
    assert "MIXED" in note
    assert "2-3 exchange sessions" in note
    assert "not an automatic HOLD" in note
    assert state["market_outlook_context"] == value


def test_unavailable_snapshot_never_becomes_adverse():
    source = snapshot()
    source["status"] = "UNAVAILABLE"
    model = FakeModel(MarketOutlookDecision(
        stance="ADVERSE", summary="Should not be invoked.",
        supporting_evidence=[], opposing_evidence=[], uncertainties=[],
    ))
    result = assess_market_outlook(source, "2026-08-19", model)
    assert result["stance"] == "UNKNOWN"
    assert not model.structured.prompts


def test_valid_unavailable_snapshot_allows_only_unknown_outlook():
    source = snapshot()
    source["status"] = "UNAVAILABLE"
    value = outlook()
    value["market_regime_context"] = source
    value["stance"] = "UNKNOWN"
    assert validate_market_outlook(value, "2026-08-19") == []
    value["stance"] = "ADVERSE"
    assert validate_market_outlook(value, "2026-08-19")


def test_malformed_outlook_is_audited_without_crashing():
    state = Propagator().create_initial_state(
        "EXAMPLE.NS", "2026-08-19", market_regime_context=snapshot(),
        market_outlook_context="invalid",
    )
    assert "MARKET_OUTLOOK_UNAVAILABLE" in state["data_quality_tags"]
    assert "UNKNOWN" in get_market_outlook_instruction(state)


def test_outlook_with_conflicting_market_metric_is_not_delivered_as_adverse():
    model = FakeModel(MarketOutlookDecision(
        stance="ADVERSE", summary="Universe mean_return_20d: +7%.",
        supporting_evidence=["Broad market is rising."],
        opposing_evidence=[], uncertainties=[],
    ))
    result = assess_market_outlook(snapshot(), "2026-08-19", model)
    assert result["stance"] == "UNKNOWN"
    assert "conflicts with dated market metrics" in result["uncertainties"][0]


def test_directional_outlook_requires_counterevidence_and_uncertainty():
    value = outlook()
    value["stance"] = "ADVERSE"
    value["opposing_evidence"] = []
    value["uncertainties"] = []
    assert "directional outlook requires supporting and opposing evidence" in validate_market_outlook(value, "2026-08-19")
    assert "directional outlook must state forecast uncertainty" in validate_market_outlook(value, "2026-08-19")


def test_missing_news_cannot_be_presented_as_absence_of_catalysts():
    value = outlook()
    value["stance"] = "ADVERSE"
    value["summary"] = "In the absence of incoming news or fundamental catalysts, weakness will persist."
    assert "unavailable news cannot support a directional market claim" in validate_market_outlook(value, "2026-08-19")


def test_missing_news_vacuum_is_not_directional_evidence():
    value = outlook()
    value["summary"] = "A vacuum of news-driven catalysts prevents a sustained rally."
    assert "unavailable news cannot support a directional market claim" in validate_market_outlook(value, "2026-08-19")


def test_missing_news_uncertainty_is_not_a_bearish_claim():
    value = outlook()
    value["uncertainties"] = ["Market news was unavailable; a catalyst could reverse weakness."]
    assert validate_market_outlook(value, "2026-08-19") == []


def test_assessment_degrades_to_unknown_when_missing_news_is_used_as_bearish_evidence():
    model = FakeModel(MarketOutlookDecision(
        stance="ADVERSE", summary="No incoming news or catalysts can reverse the weakness.",
        supporting_evidence=["Breadth is weak."],
        opposing_evidence=["A rebound could still occur."],
        uncertainties=["The next sessions are uncertain."],
    ))
    result = assess_market_outlook(snapshot(), "2026-08-19", model)
    assert result["stance"] == "UNKNOWN"
    assert "failed validation" in result["uncertainties"][0]


def test_invalid_news_claim_gets_one_bounded_evidence_repair():
    invalid = MarketOutlookDecision(
        stance="ADVERSE", summary="No catalysts can reverse the weakness.",
        supporting_evidence=["Breadth is weak."],
        opposing_evidence=["A rebound could still occur."],
        uncertainties=["The next sessions are uncertain."],
    )
    corrected = MarketOutlookDecision(
        stance="MIXED", summary="Breadth is weak but a rebound remains plausible.",
        supporting_evidence=["Five-session universe return is negative."],
        opposing_evidence=["The near-term direction is not established."],
        uncertainties=["Market news is unavailable."],
    )
    model = FakeModel([invalid, corrected])
    result = assess_market_outlook(snapshot(), "2026-08-19", model)
    assert result["stance"] == "MIXED"
    assert len(model.structured.prompts) == 2
    assert "unavailable news cannot support a directional market claim" in model.structured.prompts[1]


def test_outlook_source_mismatch_is_audited_and_not_used():
    value = outlook()
    source = snapshot()
    source["values"]["mean_return_20d"] = -.08
    state = Propagator().create_initial_state(
        "EXAMPLE.NS", "2026-08-19", market_regime_context=source,
        market_outlook_context=value,
    )
    assert "MARKET_OUTLOOK_UNAVAILABLE" in state["data_quality_tags"]
    assert "UNKNOWN" in get_market_outlook_instruction(state)


def test_invalid_outlook_is_not_rendered_as_directional_in_cli_report(tmp_path):
    from cli.main import save_report_to_disk

    value = outlook()
    value["stance"] = "ADVERSE"
    source = snapshot()
    source["values"]["mean_return_20d"] = -.08
    state = Propagator().create_initial_state(
        "EXAMPLE.NS", "2026-08-19", market_regime_context=source,
        market_outlook_context=value,
    )
    save_report_to_disk(state, "EXAMPLE.NS", tmp_path)
    report = (tmp_path / "market_outlook.md").read_text()
    assert "UNKNOWN" in report
    assert "ADVERSE" not in report
