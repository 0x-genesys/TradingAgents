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
