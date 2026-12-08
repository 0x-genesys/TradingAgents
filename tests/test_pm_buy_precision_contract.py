"""Regression fixtures for Portfolio Manager false-positive BUY synthesis."""

from unittest.mock import Mock

import pytest

from tests.test_lstm_signal_context import _decision_state
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.schemas import (
    PMBuyReassessment,
    PortfolioDecision,
    PortfolioRating,
    TraderAction,
)
from tradingagents.agents.utils.grounding import (
    decision_grounding_issues,
    find_current_evidence_issues,
    find_target_path_issues,
    repair_decision_grounding,
)
from tradingagents.agents.utils.rating import parse_rating


@pytest.mark.parametrize(
    "claim",
    [
        "ATR-weighted path asymmetry favors the closer upside target over the deeper stop.",
        "The ATR geometry is mathematically favorable to upside touches before a deep flush.",
        "The ATR geometry tilts the path toward target precedence.",
        "The combination of trend integrity, ATR geometry, and the LSTM prior supports a measurable edge above the payoff threshold.",
        "The geometric asymmetry (1.05 ATR to target vs 1.58 ATR to stop) combined with intact MA hierarchy and stabilizing short-term returns tilts the probability distribution toward target-first resolution.",
    ],
)
def test_target_distance_cannot_be_promoted_to_directional_edge(claim):
    issues = find_target_path_issues(claim, _decision_state())

    assert any(issue.startswith("DISTANCE_NOT_EDGE") for issue in issues)


@pytest.mark.parametrize(
    "claim",
    [
        "The LSTM prior further validates this upward resolution bias.",
        "The LSTM rank affirms an intact uptrend and target-first outcome.",
    ],
)
def test_model_prior_cannot_validate_directional_market_outcome(claim):
    issues = find_current_evidence_issues(claim, _decision_state())

    assert any(issue.startswith("MODEL_INFLUENCE_NOT_MARKET_PROOF") for issue in issues)


@pytest.mark.parametrize(
    "claim",
    [
        "Thin volume reflects expected profit-taking and supply exhaustion.",
        "Subaverage volume is characteristic of healthy digestion rather than distribution.",
    ],
)
def test_volume_cannot_establish_bullish_participant_behavior(claim):
    issues = decision_grounding_issues(claim, _decision_state())

    assert any(issue.startswith("UNVERIFIED_ORDER_FLOW") for issue in issues)


@pytest.mark.parametrize(
    "claim",
    [
        "Thin volume may reflect selling exhaustion, but it can also mean weak demand.",
        "The nearer target is arithmetic, not evidence that price will move upward first.",
        "The LSTM is an uncalibrated prior and does not validate an upward outcome.",
        "Volume at 0.79× the 20-day average is noted as an observed ratio without any inference about liquidity, absorption, or participant identity.",
    ],
)
def test_qualified_uncertainty_and_distance_arithmetic_remain_valid(claim):
    assert not decision_grounding_issues(claim, _decision_state())


@pytest.mark.parametrize(
    "claim",
    [
        "The pullback-within-momentum setup is supported by intact trend structure.",
        "The entry exploits a mild, stabilising pullback within a structurally intact uptrend.",
        "The stock has effectively stopped falling, constituting a current stabilisation observation.",
    ],
)
def test_near_high_consolidation_cannot_be_promoted_to_pullback_setup(claim):
    state = _decision_state()
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["range_position_20d"] = 0.88
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["return_5d"] = -0.0001
    issues = decision_grounding_issues(claim, state)

    assert any(issue.startswith("UNGROUNDED_PULLBACK_SETUP") for issue in issues)


def test_real_pullback_is_not_flagged_as_ungrounded():
    state = _decision_state()
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["range_position_20d"] = 0.50
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["return_5d"] = -0.03
    claim = "The pullback-within-momentum setup is supported by intact trend structure."
    issues = decision_grounding_issues(claim, state)

    assert not any(issue.startswith("UNGROUNDED_PULLBACK_SETUP") for issue in issues)


def test_hold_decision_rejecting_pullback_is_not_flagged():
    state = _decision_state()
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["range_position_20d"] = 0.88
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["return_5d"] = -0.0001
    draft = _pm_decision(
        "Hold",
        "After removing every flagged premise, the core setup hypothesis—pullback within established momentum—collapses.",
    )
    issues = decision_grounding_issues(draft, state)

    assert not any(issue.startswith("UNGROUNDED_PULLBACK_SETUP") for issue in issues)


def test_portfolio_prompt_requires_a_real_setup_and_symmetric_evidence_weighting():
    state = _decision_state()
    state["risk_debate_state"]["history"] = "Bull case. Conservative case."
    decision = PortfolioDecision(
        rating=PortfolioRating.HOLD,
        executive_summary="Stay flat while the path remains unresolved.",
        investment_thesis="Current dated evidence does not establish target-first resolution.",
        risk_reconciliation="The positive and adverse dated observations remain balanced.",
        lstm_thesis_assessment="INSUFFICIENT_EVIDENCE",
        candidate_rank=2,
        supporting_evidence=["The supplied trend remains above SMA50."],
        contradicting_evidence=["No current turn is visible in the supplied session."],
        model_disagreement_reason="The model prior is not a directional outcome.",
        evidence_limitation="FORECAST_UNCERTAINTY",
        forecast_uncertainty=["Whether a reversal begins inside the horizon."],
    )
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = decision

    create_portfolio_manager(llm)(state)

    prompt = llm.with_structured_output.return_value.invoke.call_args.args[0]
    assert "verify that the claimed pullback setup exists" in prompt.lower()
    assert "near-high consolidation" in prompt.lower()
    assert "zero directional weight" in prompt.lower()
    assert "do not require volume expansion" in prompt.lower()


def test_risk_reconciliation_schema_rejects_convenient_proxy_evidence():
    description = PortfolioDecision.model_fields["risk_reconciliation"].description.lower()

    assert "zero directional weight" in description
    assert "near-high consolidation" in description
    assert "improving momentum" in description


def _pm_decision(action: str, thesis: str) -> str:
    assessment = "SUPPORTED" if action == "Buy" else "INSUFFICIENT_EVIDENCE"
    return (
        f"Rating: {action}\n"
        f"Investment Thesis: {thesis}\n"
        f"LSTM Thesis Assessment: {assessment}\n"
        "Candidate Rank: 2\n"
        "Supporting Evidence: The dated MACD histogram is improving.\n"
        "Contradicting Evidence: Near-term direction remains uncertain.\n"
        "Model Disagreement Reason: None\n"
        "Evidence Limitation: FORECAST_UNCERTAINTY\n"
        "Missing Inputs: None\n"
        "Forecast Uncertainty: Whether the turn begins within the horizon."
    )


def test_invalid_pm_buy_basis_can_be_reconsidered_to_hold():
    state = _decision_state()
    draft = _pm_decision(
        "Buy",
        "ATR-weighted path asymmetry favors the closer upside target.",
    )
    llm = Mock()
    reassessment_llm = Mock()
    reassessment_llm.invoke.return_value = PMBuyReassessment(
        action=TraderAction.HOLD,
        rationale="After removing distance arithmetic, dated evidence does not resolve the path.",
        supporting_evidence=["The dated MACD histogram is improving."],
        contradicting_evidence=["Near-term direction remains uncertain."],
        forecast_uncertainty=["Whether the turn begins within the horizon."],
    )

    result, tags = repair_decision_grounding(
        draft,
        state,
        "ORIGINAL_PROMPT_SENTINEL",
        None,
        llm,
        str,
        "Portfolio Manager",
        reassessment_llm,
    )

    assert parse_rating(result) == "Hold"
    assert tags == ["REPAIRED_INVALID_PM_BUY_BASIS"]
    correction_prompt = reassessment_llm.invoke.call_args.args[0]
    assert "ORIGINAL_PROMPT_SENTINEL" not in correction_prompt
    assert "independently choose BUY, HOLD, or SELL" in correction_prompt


def test_invalid_pm_buy_basis_can_remain_buy_when_clean_evidence_survives():
    state = _decision_state()
    draft = _pm_decision(
        "Buy",
        "The LSTM prior validates upward resolution within seven sessions.",
    )
    llm = Mock()
    reassessment_llm = Mock()
    reassessment_llm.invoke.return_value = PMBuyReassessment(
        action=TraderAction.BUY,
        rationale="The dated MACD histogram is improving while price holds supplied support.",
        supporting_evidence=["The dated MACD histogram is improving."],
        contradicting_evidence=["Near-term direction remains uncertain."],
        forecast_uncertainty=["Whether the turn begins within the horizon."],
    )

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager", reassessment_llm
    )

    assert parse_rating(result) == "Buy"
    assert "The dated MACD histogram is improving" in result
    assert tags == ["REPAIRED_FINAL_GROUNDING"]


def test_invalid_pm_buy_reconsideration_fails_closed_when_rewrite_is_invalid():
    state = _decision_state()
    draft = _pm_decision(
        "Buy",
        "Thin volume reflects supply exhaustion and supports entry.",
    )
    llm = Mock()
    reassessment_llm = Mock()
    reassessment_llm.invoke.return_value = PMBuyReassessment(
        action=TraderAction.HOLD,
        rationale="The LSTM rank affirms an intact uptrend but the forecast remains uncertain.",
        supporting_evidence=["The model rank affirms an intact uptrend."],
        contradicting_evidence=["Near-term direction remains uncertain."],
        forecast_uncertainty=["Whether the turn begins within the horizon."],
    )

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager", reassessment_llm
    )

    assert parse_rating(result) == "Hold"
    assert tags == ["INVALID_FINAL_GROUNDING"]
    assert "Unresolved evidence issues" in result


def test_tiered_buy_reconsideration_preserves_buy_when_only_cosmetic_warning():
    state = _decision_state()
    draft = _pm_decision(
        "Buy",
        "Thin volume reflects supply exhaustion and supports entry.",
    )
    llm = Mock()
    reassessment_llm = Mock()
    # Reassessment chooses BUY with clean directional thesis, but slight indicator conflict in prose
    reassessment_llm.invoke.return_value = PMBuyReassessment(
        action=TraderAction.BUY,
        rationale="The dated price action has stabilized at support while RSI14 is 45.0.",
        supporting_evidence=["Price holds key support above moving averages."],
        contradicting_evidence=["Near-term volatility remains active."],
        forecast_uncertainty=["Whether the reversal begins in the early sessions."],
    )

    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager", reassessment_llm
    )

    # Reassessment chosen BUY with no material directional violations is preserved
    assert parse_rating(result) == "Buy"
    assert "REPAIRED_WITH_WARNING" in tags or "REPAIRED_FINAL_GROUNDING" in tags


def test_order_flow_disclaimer_not_flagged_as_unverified_order_flow():
    state = _decision_state()
    disclaimer = (
        "No direct order-flow, depth, or absorption data exists to confirm that "
        "the 21× volume close represents institutional accumulation rather than distribution."
    )
    issues = decision_grounding_issues(disclaimer, state)
    assert not any("UNVERIFIED_ORDER_FLOW" in i for i in issues)


def test_microstructure_open_question_not_flagged_as_microstructure_inference():
    state = _decision_state()
    uncertainty = (
        "Whether the 42%-of-average volume represents genuine seller exhaustion "
        "(low supply, easy for buyers to reclaim) or a liquidity vacuum that allows "
        "price to drift lower before buyers re-engage, creating whipsaw risk near the stop."
    )
    issues = decision_grounding_issues(uncertainty, state)
    assert not any("MICROSTRUCTURE_INFERENCE" in i for i in issues)


def test_macro_liquidity_sensitivity_not_flagged_as_microstructure_inference():
    state = _decision_state()
    macro_text = (
        "The Nepal flood event produced a dated ~4% single-day dip, "
        "demonstrating observed macro/liquidity sensitivity."
    )
    issues = decision_grounding_issues(macro_text, state)
    assert not any("MICROSTRUCTURE_INFERENCE" in i for i in issues)


def test_rsi_transition_not_flagged_as_numeric_conflict():
    state = _decision_state()
    # In _decision_state(), expected RSI14 is 42.0.
    # Verify that the transition 'RSI 72→42.0' extracts current 42.0 instead of flagging prior 72.
    transition_text = (
        "The pullback itself is verified (RSI 72→42.0, price resting above SMA20)."
    )
    issues = decision_grounding_issues(transition_text, state)
    assert not any("NUMERIC_CONFLICT" in i for i in issues)


def test_shallow_pullback_near_high_not_flagged_as_ungrounded_pullback():
    state = _decision_state()
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["range_position_20d"] = 0.89
    state["lstm_signal_context"]["signal"]["technical_snapshot"]["values"]["return_5d"] = -0.0102
    claim = "The pullback-within-momentum setup is supported by dated positive momentum."
    issues = decision_grounding_issues(claim, state)
    assert not any(issue.startswith("UNGROUNDED_PULLBACK_SETUP") for issue in issues)


def test_fn_recovery_prompts_allow_positive_momentum_pullback_and_guard_selling_volume():
    from tradingagents.agents.utils.entry_decision import get_entry_decision_instruction

    state = _decision_state()
    state["risk_debate_state"]["history"] = "Bull case. Conservative case."
    entry_inst = get_entry_decision_instruction(state).lower()
    assert "positive macd" in entry_inst
    assert "rsi14 >= 52" in entry_inst
    assert "close_strength <= -0.5" in entry_inst

    decision = PortfolioDecision(
        rating=PortfolioRating.BUY,
        executive_summary="Enter on shallow pullback.",
        investment_thesis="Intact positive momentum pullback.",
        risk_reconciliation="Positive MACD and RSI>=52 support entry.",
        lstm_thesis_assessment="SUPPORTED",
        candidate_rank=2,
        supporting_evidence=["Positive MACD histogram."],
        contradicting_evidence=["Near-term drift possible."],
        model_disagreement_reason="None.",
        evidence_limitation="FORECAST_UNCERTAINTY",
        forecast_uncertainty=["Whether target hits within 7 sessions."],
    )
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = decision
    create_portfolio_manager(llm)(state)
    pm_prompt = llm.with_structured_output.return_value.invoke.call_args.args[0].lower()
    assert "close_strength <= -0.5" in pm_prompt
    assert "rsi14 >= 52" in pm_prompt
    assert "do not veto to hold solely" in pm_prompt

    schema_desc = PortfolioDecision.model_fields["risk_reconciliation"].description.lower()
    assert "close_strength <= -0.5" in schema_desc
    assert "rsi14 < 52" in schema_desc


def test_rejected_model_proof_hypothesis_not_flagged():
    state = _decision_state()
    text = "The aggressive analyst's claim that the LSTM feature weights prove institutional absorption is also a hypothesis."
    issues = decision_grounding_issues(text, state)
    assert not any("MODEL_INFLUENCE_NOT_MARKET_PROOF" in i for i in issues)


def test_reassessment_prompt_allows_quiet_pullback_when_macd_above_minus_one():
    state = _decision_state()
    draft = _pm_decision("Buy", "The LSTM prior validates upward resolution.")
    llm = Mock()
    reassessment_llm = Mock()
    reassessment_llm.invoke.return_value = PMBuyReassessment(
        action=TraderAction.BUY,
        rationale="Real 5d pullback inside +13% 20d uptrend on quiet 0.47x volume with MACD histogram -0.81.",
        supporting_evidence=["Real 5d pullback on quiet 0.47x volume inside intact 20d uptrend."],
        contradicting_evidence=["MACD histogram mildly negative at -0.81."],
        forecast_uncertainty=["Whether target hits within 7 sessions."],
    )
    result, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager", reassessment_llm
    )
    assert parse_rating(result) == "Buy"
    reassess_prompt = reassessment_llm.invoke.call_args.args[0].lower()
    assert "quiet volume <= 1.0x when macd histogram > -1.0" in reassess_prompt


def test_buy_precision_benchmark_defaults_to_deep_model():
    """Verify that the BUY precision benchmark defaults to qwen3.8:27b-mlx.

    NOTE FOR CHATGPT CODEX / MODEL SELECTION:
    We employ a split quick vs. deep model architecture for local Ollama execution:
      - quick_think_llm: 'qwen3.6:35b-mlx' (MoE) is kept for fast (~121 tok/s) multi-round
        analyst debates (Bull/Bear/Risk) to maintain high pipeline throughput.
      - deep_think_llm: 'qwen3.8:27b-mlx' (Dense) is used for the Portfolio Manager
        decision node and BUY precision synthesis benchmark.
    Rationale:
    Empirical tests on historical hard false positives (e.g. WIPRO.NS 2026-11-12) showed
    that qwen3.6:35b-mlx (MoE) leaked invalid directional premises and retained an FP BUY with
    3 grounding/contract issues, whereas qwen3.8:27b-mlx (Dense) strictly adhered to negative
    constraints, removed the flagged score/distance premises, and cleanly downgraded BUY -> HOLD
    with 0 contract/grounding violations (REPAIRED_INVALID_PM_BUY_BASIS).
    """
    from benchmarks.buy_precision_synthesis import build_parser

    parser = build_parser()
    args = parser.parse_args(["--output", "/tmp/dummy_test.json"])
    assert args.model == "qwen3.8:27b-mlx"

