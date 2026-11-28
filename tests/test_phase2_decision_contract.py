"""Phase 2 Regression Contract: Evidence Discipline and Decision Contracts.

Addresses the defects where daily volume was promoted into institutional flow facts,
decision fields were missing or inconsistent, PM vetoes lacked explicit disagreement
reasons, and resistance beyond target was treated as a required crossing.
"""

import pytest

from tests.phase_regression_fixtures import _decision_state
from tradingagents.agents.utils.grounding import (
    decision_contract_issues,
    decision_grounding_issues,
    find_microstructure_claims,
    find_target_path_issues,
)


@pytest.mark.parametrize(
    "claim",
    [
        "Thin volume confirms institutional distribution and adverse microstructure.",
        "Thin bid defense creates severe execution risk and order-book friction.",
    ],
)
def test_phase2_unverified_microstructure_claims_are_flagged(claim):
    """Verify that daily volume or order-book hypotheses cannot be asserted as facts."""
    state = _decision_state()
    issues = decision_grounding_issues(claim, state)

    assert any(issue.startswith("MICROSTRUCTURE_INFERENCE") for issue in issues)


def test_phase2_decision_contract_enforces_mandatory_fields():
    """Verify that LSTM decision contract requires Thesis Assessment and Candidate Rank."""
    state = _decision_state()
    incomplete_decision = (
        "Rating: Buy\n"
        "Executive Summary: Enter long.\n"
        "Investment Thesis: Setup is sound.\n"
    )
    issues = decision_contract_issues(incomplete_decision, state, "Portfolio Manager")

    assert any(issue.startswith("MISSING_THESIS_ASSESSMENT") for issue in issues)
    assert any(issue.startswith("MISSING_CANDIDATE_RANK") for issue in issues)


def test_phase2_pm_veto_requires_trader_disagreement_reason():
    """Verify that PM overriding Trader BUY to HOLD/SELL requires Trader Disagreement Reason."""
    state = _decision_state()
    state["trader_investment_plan"] = "Rating: Buy\nEnter long on setup."
    state["risk_debate_state"]["history"] = "Debate text."

    pm_veto = (
        "Rating: Hold\n"
        "Executive Summary: Stay flat.\n"
        "Investment Thesis: Path is unresolved.\n"
        "LSTM Thesis Assessment: INSUFFICIENT_EVIDENCE\n"
        "Candidate Rank: 2\n"
        "Risk Reconciliation: Balanced evidence.\n"
        "Trader Disagreement Reason: None\n"
    )
    issues = decision_contract_issues(pm_veto, state, "Portfolio Manager")

    assert any(issue.startswith("MISSING_TRADER_DISAGREEMENT") for issue in issues)


def test_phase2_resistance_beyond_target_is_flagged():
    """Verify that requiring crossing of resistance beyond the fixed target is flagged."""
    state = _decision_state()
    # fixed target is 103.0 in _decision_state
    claim = "Entry requires crossing major overhead resistance at Rs 150 before target can be booked."
    issues = find_target_path_issues(claim, state)

    assert any(issue.startswith("RESISTANCE_BEYOND_TARGET") for issue in issues)
