from unittest.mock import Mock

from langchain_core.messages import AIMessage

from tests.test_lstm_signal_context import _decision_state
from tradingagents.agents.utils.grounding import repair_decision_grounding
from tradingagents.agents.utils.rating import parse_rating


def pm_hold(reason: str) -> str:
    return (
        "Rating: Hold\n"
        "LSTM Thesis Assessment: INSUFFICIENT_EVIDENCE\n"
        "Candidate Rank: 2\n"
        f"Trader Disagreement Reason: {reason}"
    )


def pm_buy() -> str:
    return (
        "Rating: Buy\n"
        "LSTM Thesis Assessment: SUPPORTED\n"
        "Candidate Rank: 2\n"
        "Supporting Evidence: The supplied dated target-path evidence supports entry.\n"
        "Contradicting Evidence: Short-term weakness remains a forecast risk.\n"
        "Model Disagreement Reason: None"
    )


def test_invalid_pm_veto_may_resolve_to_upstream_trader_buy():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy"
    draft = pm_hold("The liquidity vacuum (0.47x average volume) undermines the rebound.")
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=pm_buy())

    result, tags = repair_decision_grounding(
        draft, state, "ORIGINAL_PROMPT_SENTINEL", None, llm, str, "Portfolio Manager"
    )

    assert parse_rating(result) == "Buy"
    assert tags == ["REPAIRED_INVALID_PM_VETO_TO_BUY"]
    correction_prompt = llm.invoke.call_args.args[0]
    assert "cannot override the upstream Trader BUY" in correction_prompt
    assert "ORIGINAL_PROMPT_SENTINEL" not in correction_prompt
    assert "Upstream Trader BUY" in correction_prompt


def test_veto_wording_without_trader_buy_does_not_invoke_repair():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Hold"
    draft = pm_hold("The liquidity vacuum (0.47x average volume) undermines the rebound.")
    llm = Mock()

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert result == draft
    assert tags == []
    llm.invoke.assert_not_called()


def test_grounded_pm_hold_does_not_invoke_repair():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy"
    draft = pm_hold(
        "The dated close broke the supplied structural support, which is adverse within the horizon."
    )
    llm = Mock()

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert result == draft
    assert tags == []
    llm.invoke.assert_not_called()


def test_invalid_pm_veto_rejects_a_nonbuy_rewrite():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy"
    draft = pm_hold("Target-first resolution requires confirmed bid absorption.")
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=pm_hold("Forecast uncertainty remains."))

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert parse_rating(result) == "Hold"
    assert tags == ["INVALID_FINAL_GROUNDING"]
    assert "INVALID_VETO_OVERRIDE" in result


def test_invalid_pm_veto_does_not_publish_a_buy_with_remaining_issues():
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy"
    draft = pm_hold("Target-first resolution requires confirmed bid absorption.")
    dirty_buy = pm_buy().replace(
        "The supplied dated target-path evidence supports entry.",
        "Volume confirms institutional absorption.",
    )
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=dirty_buy)

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )

    assert parse_rating(result) == "Hold"
    assert tags == ["INVALID_FINAL_GROUNDING"]
    assert "UNVERIFIED_ORDER_FLOW" in result
