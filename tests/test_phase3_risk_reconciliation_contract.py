"""Phase 3 Regression Contract: BUY Evidence Reconciliation and Symmetric Risk Weighting.

Addresses the defects where PMs selectively cited aggressive arguments without reconciling
opposing risk evidence, target distance was substituted for directional edge, and uncalibrated
model scores were claimed as measured historical win rates.
"""

import pytest

from tests.phase_regression_fixtures import _decision_state
from tradingagents.agents.schemas import PortfolioDecision
from tradingagents.agents.utils.grounding import (
    decision_contract_issues,
    find_target_path_issues,
)


def test_phase3_portfolio_decision_schema_has_risk_reconciliation():
    """Verify that PortfolioDecision schema includes the symmetric risk_reconciliation field."""
    assert "risk_reconciliation" in PortfolioDecision.model_fields
    description = PortfolioDecision.model_fields["risk_reconciliation"].description.lower()
    assert "required for lstm decisions with a risk debate" in description
    assert "buy, hold and sell alike" in description


def test_phase3_missing_risk_reconciliation_is_flagged():
    """Verify that omitting Risk Reconciliation when a risk debate exists is flagged."""
    state = _decision_state()
    state["risk_debate_state"]["history"] = "Bull argument. Bear argument."

    pm_decision = (
        "Rating: Buy\n"
        "Executive Summary: Enter long.\n"
        "Investment Thesis: Setup is sound.\n"
        "LSTM Thesis Assessment: SUPPORTED\n"
        "Candidate Rank: 2\n"
        "Risk Reconciliation: None\n"
    )
    issues = decision_contract_issues(pm_decision, state, "Portfolio Manager")

    assert any(issue.startswith("MISSING_RISK_RECONCILIATION") for issue in issues)


@pytest.mark.parametrize(
    "claim",
    [
        "ATR-weighted path asymmetry favors the closer upside target over the deeper stop.",
        "The ATR geometry is mathematically favorable to upside touches before a deep flush.",
    ],
)
def test_phase3_distance_cannot_be_promoted_to_directional_edge(claim):
    """Verify that target distance geometry alone cannot establish directional edge."""
    state = _decision_state()
    issues = find_target_path_issues(claim, state)

    assert any(issue.startswith("DISTANCE_NOT_EDGE") for issue in issues)


def test_phase3_model_score_cannot_claim_measured_historical_win_rate():
    """Verify that uncalibrated model score/rank cannot be cited as empirical historical hit rate."""
    state = _decision_state()
    claim = "The LSTM score of 0.7879 historically validates a 75% target-hit win rate."
    issues = find_target_path_issues(claim, state)

    assert any(issue.startswith("UNSUPPORTED_HISTORICAL_EDGE") for issue in issues)
