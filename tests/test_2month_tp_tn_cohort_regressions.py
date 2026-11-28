"""Regression suite verifying that 2-month True Positive (TP) and True Negative (TN) cohorts are preserved.

Invariants:
1. True Negatives (TN): Genuine non-target/stopped setups (e.g. GNFC, TRENT, TCS, TECHM, IPCALAB, ADANIENSOL)
   must NOT trigger UNSUPPORTED_VETO_BASIS and must NOT be upgraded to BUY.
2. True Positives (TP): Legitimate target winners (e.g. DIVISLAB, KALYANKJIL, PERSISTENT, ADANIENT, IPCALAB)
   must preserve their BUY rating under valid evidence without false-positive violation alarms.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock
from langchain_core.messages import AIMessage

from tests.phase_regression_fixtures import _decision_state
from tradingagents.agents.utils.grounding import (
    _veto_basis_issue,
    decision_contract_issues,
    decision_grounding_issues,
    repair_decision_grounding,
)
from tradingagents.agents.utils.rating import parse_rating

REPORTS_ROOT = Path("/Users/karanahuja/AI_Workload/TradingAgents/tradingagents/reports")

# Curated 2-Month True Negative Cohort (Stopped out or failed to reach target)
TN_CASES = (
    ("2026-10-15", "GNFC.NS", -4.50, "STOP"),
    ("2026-10-22", "TRENT.NS", -4.50, "STOP"),
    ("2026-11-06", "TCS.NS", -3.63, "HORIZON"),
    ("2026-11-11", "TECHM.NS", -52.18, "GAP_STOP"),
    ("2026-11-17", "IPCALAB.NS", -3.49, "HORIZON"),
    ("2026-11-26", "ADANIENSOL.NS", -4.50, "STOP"),
)

# Curated 2-Month True Positive Cohort (Hit +3.0% Profit Target)
TP_CASES = (
    ("2026-10-15", "DIVISLAB.NS", 3.00, "PROFIT_TARGET"),
    ("2026-10-27", "KALYANKJIL.NS", 3.00, "PROFIT_TARGET"),
    ("2026-11-12", "PERSISTENT.NS", 3.00, "PROFIT_TARGET"),
    ("2026-11-17", "ADANIENT.NS", 3.00, "PROFIT_TARGET"),
    ("2026-11-18", "IPCALAB.NS", 3.00, "PROFIT_TARGET"),
)


def _load_historical_state(date: str, ticker: str) -> tuple[dict, str]:
    matches = list((REPORTS_ROOT / date).glob(f"{ticker}_*/full_state.json"))
    assert matches, f"State missing for {date} {ticker}"
    state = json.loads(matches[0].read_text())
    decision = state.get("final_trade_decision", "")
    return state, decision


def test_2month_tn_cohort_no_unsupported_veto():
    """Verify that every historical TN case has zero UNSUPPORTED_VETO_BASIS triggers.

    Ensures grounded HOLD/SELL decisions that avoided severe losses (such as TECHM -52.18%)
    are never erroneously flagged for veto reconsideration.
    """
    for date, ticker, return_pct, exit_reason in TN_CASES:
        state, decision = _load_historical_state(date, ticker)
        action = parse_rating(decision, default="Hold").upper()
        assert action in ("HOLD", "SELL"), f"TN {ticker} expected non-BUY, got {action}"

        all_issues = decision_grounding_issues(decision, state) + decision_contract_issues(
            decision, state, "Portfolio Manager"
        )
        unsupported_vetoes = [iss for iss in all_issues if iss.startswith("UNSUPPORTED_VETO_BASIS")]
        assert (
            len(unsupported_vetoes) == 0
        ), f"TN {date} {ticker} erroneously triggered unsupported veto: {unsupported_vetoes}"


def test_2month_tn_cohort_action_preservation():
    """Verify that passing TN decisions through repair preserves their HOLD/SELL action."""
    for date, ticker, _, _ in TN_CASES:
        state, decision = _load_historical_state(date, ticker)
        original_action = parse_rating(decision, default="Hold").upper()
        llm = Mock()
        llm.invoke.return_value = AIMessage(content=decision)

        repaired, tags = repair_decision_grounding(
            decision, state, "prompt", None, llm, str, "Portfolio Manager"
        )
        repaired_action = parse_rating(repaired, default="Hold").upper()

        assert repaired_action == original_action, f"Action changed on TN {ticker}: {original_action} -> {repaired_action}"
        assert "REPAIRED_INVALID_PM_VETO_TO_BUY" not in tags


def test_2month_tp_cohort_action_is_buy():
    """Verify that all historical TP cases have an original action of BUY."""
    for date, ticker, return_pct, exit_reason in TP_CASES:
        state, decision = _load_historical_state(date, ticker)
        action = parse_rating(decision, default="Hold").upper()
        assert action == "BUY", f"TP {ticker} expected BUY, got {action}"


def test_2month_tp_genuine_pullback_not_flagged_as_ungrounded():
    """Verify that genuine pullbacks in TP cases are not falsely penalized by UNGROUNDED_PULLBACK_SETUP."""
    from tradingagents.agents.utils.grounding import find_target_path_issues

    for date, ticker, _, _ in TP_CASES:
        state, decision = _load_historical_state(date, ticker)
        issues = find_target_path_issues(decision, state)
        ungrounded = [iss for iss in issues if iss.startswith("UNGROUNDED_PULLBACK_SETUP")]
        assert len(ungrounded) == 0, f"TP {date} {ticker} falsely flagged as ungrounded pullback: {ungrounded}"


def test_grounded_hold_against_trader_buy_never_converts_to_buy():
    """Synthetic invariant: Grounded PM HOLD with dated technical opposition must not convert to BUY."""
    state = _decision_state()
    state["trader_investment_plan"] = "Action: Buy\nPrice Target: 520\nRationale: Uptrend intact."
    draft = (
        "Rating: Hold\n"
        "LSTM Thesis Assessment: INSUFFICIENT_EVIDENCE\n"
        "Candidate Rank: 2\n"
        "Trader Disagreement Reason: Daily close broke below SMA50 support at 498.20 on expanding volume, "
        "signaling active technical distribution.\n"
        "Risk Reconciliation: Opposing evidence: Broken SMA50 outweighs upside momentum.\n"
    )
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=draft)

    repaired, tags = repair_decision_grounding(
        draft, state, "prompt", None, llm, str, "Portfolio Manager"
    )
    repaired_action = parse_rating(repaired, default="Hold").upper()

    assert repaired_action == "HOLD"
    assert tags == []
    llm.invoke.assert_not_called()
