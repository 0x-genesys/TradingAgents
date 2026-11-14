"""Regression excerpts from the November 13 cached reports; no live providers."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from tests.test_lstm_signal_context import _decision_state
from tradingagents.agents.utils.grounding import (
    decision_grounding_issues, find_entry_evidence_issues, repair_decision_grounding,
)


@pytest.mark.parametrize('rank', ['2', '#2', '#2 of 190 scored tickers', '2/190'])
def test_numeric_rank_display_variants(rank):
    assert not find_entry_evidence_issues(f'Candidate Rank: {rank}', _decision_state())


def test_universe_size_is_checked_separately():
    issues = find_entry_evidence_issues('Candidate Rank: #2 of 189 scored tickers', _decision_state())
    assert any('CANDIDATE_UNIVERSE' in x for x in issues)
    assert not any('CANDIDATE_RANK:' in x for x in issues)


@pytest.mark.parametrize('text', [
    'The probability of reaching +3% before -4.5% is unknown.',
    'It fails to calibrate the probability of reaching +3% before -4.5% within seven sessions.',
    'Volume participation measures 0.73x indicating unverified liquidity and potential bid friction rather than proven absorption.',
    'Volume does not establish absorption.',
    'The target requires 1.50 ATR versus a deeper 2.25 ATR drop to trigger the stop.',
])
def test_denials_uncertainty_and_distinct_atr_distances(text):
    issues = decision_grounding_issues(text, _decision_state())
    assert not any(x.startswith(('UNSOURCED_HIT_PROBABILITY', 'UNVERIFIED_ORDER_FLOW', 'ATR_DISTANCE_CONFLICT')) for x in issues)


@pytest.mark.parametrize('text', [
    'Volume of 0.73x indicates thin bid defense and increases slippage risk.',
    'Volume at 1.67x indicates trapped liquidity creating microstructural friction.',
    'Verified adverse microstructure compresses the bullish path.',
    'Volume indicates unverified liquidity that increases execution slippage risk.',
])
def test_liquidity_claims_cannot_be_inferred_from_daily_bars(text):
    assert any('MICROSTRUCTURE_INFERENCE' in x for x in find_entry_evidence_issues(text, _decision_state()))


def test_hypothesis_is_not_asserted_market_fact():
    assert not find_entry_evidence_issues(
        'Thin bids are a hypothesis, not an observation; order-book evidence is unavailable.', _decision_state())


def complete(action='Hold'):
    return (f'**Rating**: {action}\n**LSTM Thesis Assessment**: INSUFFICIENT_EVIDENCE\n'
            '**Candidate Rank**: #2 of 190 scored tickers\n')


@pytest.mark.parametrize('agent', ['Trader', 'Portfolio Manager'])
def test_missing_assessment_repairs_once(agent):
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=complete())
    result, tags = repair_decision_grounding('**Rating**: Hold', _decision_state(), 'prompt', None, llm, str, agent)
    assert 'INSUFFICIENT_EVIDENCE' in result
    assert any(x.startswith('REPAIRED_') for x in tags)
    llm.invoke.assert_called_once()


def test_unresolved_contract_is_flagged_not_invented():
    llm = Mock()
    llm.invoke.return_value = AIMessage(content='**Rating**: Hold')
    result, tags = repair_decision_grounding('**Rating**: Hold', _decision_state(), 'prompt', None, llm, str, 'Portfolio Manager')
    assert 'INVALID_FINAL_GROUNDING' in tags
    assert 'MISSING_THESIS_ASSESSMENT' in result
    assert 'INSUFFICIENT_EVIDENCE' not in result.split('Unresolved evidence issues')[0]
    llm.invoke.assert_called_once()


def test_factual_repair_cannot_change_action():
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=complete('Buy'))
    result, tags = repair_decision_grounding('**Rating**: Hold', _decision_state(), 'prompt', None, llm, str, 'Portfolio Manager')
    assert result.startswith('**Rating**: Hold')
    assert 'ACTION_CHANGE_REJECTED' in result
    assert 'INVALID_FINAL_GROUNDING' in tags


def test_standalone_missing_lstm_assessment_does_not_invoke_llm():
    llm = Mock()
    result, tags = repair_decision_grounding('**Rating**: Hold', {}, 'prompt', None, llm, str, 'Portfolio Manager')
    assert not tags
    llm.invoke.assert_not_called()


@pytest.mark.parametrize('role', ['Trader', 'Portfolio Manager'])
@pytest.mark.parametrize('fallback', [False, True])
def test_agent_structured_and_free_text_missing_assessment(role, fallback):
    from tradingagents.agents.schemas import PortfolioDecision, TraderProposal
    from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
    from tradingagents.agents.trader.trader import create_trader
    is_pm = role == 'Portfolio Manager'
    schema = PortfolioDecision if is_pm else TraderProposal
    args = dict(rating='Hold', executive_summary='Stay flat.', investment_thesis='Path uncertain.') if is_pm else dict(action='Hold', reasoning='Path uncertain.')
    missing = schema(**args)
    corrected = schema(**args, candidate_rank=2, lstm_thesis_assessment='INSUFFICIENT_EVIDENCE')
    llm = Mock()
    if fallback:
        llm.with_structured_output.return_value.invoke.side_effect = [ValueError('malformed JSON'), ValueError('malformed JSON')]
        action = '**Rating**: Hold' if is_pm else '**Action**: Hold'
        llm.invoke.side_effect = [AIMessage(content=action), AIMessage(content=action + '\nLSTM Thesis Assessment: INSUFFICIENT_EVIDENCE\nCandidate Rank: 2')]
    else:
        llm.with_structured_output.return_value.invoke.side_effect = [missing, corrected]
    node = create_portfolio_manager(llm) if is_pm else create_trader(llm)
    result = node(_decision_state())
    field = 'final_trade_decision' if is_pm else 'trader_investment_plan'
    assert 'INSUFFICIENT_EVIDENCE' in result[field]
    assert ('REPAIRED_FINAL_GROUNDING' if is_pm else 'REPAIRED_TRADER_GROUNDING') in result['data_quality_tags']
    assert llm.with_structured_output.return_value.invoke.call_count == 2
    assert llm.invoke.call_count == (2 if fallback else 0)


def test_post_sanitizer_missing_field_is_degraded_without_extra_call():
    from tradingagents.agents.utils.grounding import flag_incomplete_decision
    text, tags = flag_incomplete_decision('Rating: Hold\nCandidate Rank: 2', _decision_state(), 'Portfolio Manager')
    assert 'degraded; action unchanged' in text
    assert tags == ['INVALID_FINAL_GROUNDING']


@pytest.mark.parametrize('text', ['The target-hit probability is 80%.', 'Win rate of 75% supports entry.'])
def test_actual_numeric_probability_claim_still_fails(text):
    assert any('UNSOURCED_HIT_PROBABILITY' in x for x in decision_grounding_issues(text, _decision_state()))
