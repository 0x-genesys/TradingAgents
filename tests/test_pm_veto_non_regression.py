"""Cross-branch invariants for unsupported Portfolio Manager veto repair."""

from unittest.mock import Mock

from langchain_core.messages import AIMessage

from tests.test_lstm_signal_context import _decision_state
from tradingagents.agents.utils.grounding import repair_decision_grounding
from tradingagents.agents.utils.rating import parse_rating


def _hold(reason: str) -> str:
    return (
        "Rating: Hold\n"
        "LSTM Thesis Assessment: INSUFFICIENT_EVIDENCE\n"
        "Candidate Rank: 2\n"
        f"Trader Disagreement Reason: {reason}"
    )


def _buy(supporting_evidence: str = "Dated target-path evidence supports entry.") -> str:
    return (
        "Rating: Buy\n"
        "LSTM Thesis Assessment: SUPPORTED\n"
        "Candidate Rank: 2\n"
        f"Supporting Evidence: {supporting_evidence}\n"
        "Contradicting Evidence: Short-term weakness remains a forecast risk.\n"
        "Model Disagreement Reason: None"
    )


def test_grounded_pm_hold_with_trader_buy_remains_unchanged():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy"
    draft = _hold(
        "The dated close broke the supplied structural support, which is adverse "
        "within the horizon."
    )
    llm = Mock()

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert result == draft
    assert tags == []
    llm.invoke.assert_not_called()


def test_veto_wording_without_trader_buy_remains_unchanged():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Hold"
    draft = _hold("The liquidity vacuum (0.47x average volume) undermines the rebound.")
    llm = Mock()

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert result == draft
    assert tags == []
    llm.invoke.assert_not_called()


def test_valid_pm_buy_does_not_invoke_repair():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy"
    draft = _buy()
    llm = Mock()

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert result == draft
    assert tags == []
    llm.invoke.assert_not_called()


def test_invalid_rewrite_never_publishes_an_action_change():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy"
    draft = _hold("Target-first resolution requires confirmed bid absorption.")
    dirty_buy = _buy("Volume confirms institutional absorption.")
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=dirty_buy)

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert parse_rating(result) == "Hold"
    assert tags == ["INVALID_FINAL_GROUNDING"]
    assert "Unresolved evidence issues" in result
