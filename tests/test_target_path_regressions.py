from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from tests.test_lstm_signal_context import _context, _decision_state
from tradingagents.agents.utils.grounding import decision_grounding_issues, decision_contract_issues, repair_decision_grounding
from tradingagents.agents.utils.rating import parse_rating
from tradingagents.agents.utils.lstm_context import render_technical_snapshot


@pytest.mark.parametrize('heading', ['Final Decision', 'FINAL TRADING DECISION', 'Decision Rating', 'FINAL TRANSACTION PROPOSAL', 'Action', 'Rating'])
def test_actual_report_headings_preserve_action(heading):
    draft = f'**{heading}**: **SELL**\nCandidate Rank: 2'
    llm = Mock()
    llm.invoke.return_value = AIMessage(content='Rating: Buy\nCandidate Rank: 2\nLSTM Thesis Assessment: SUPPORTED')
    result, tags = repair_decision_grounding(draft, _decision_state(), 'prompt', None, llm, str, 'Portfolio Manager')
    assert result.startswith(draft)
    assert 'ACTION_CHANGE_REJECTED' in result
    assert 'INVALID_FINAL_GROUNDING' in tags


def test_final_heading_wins_over_earlier_prose_and_trader_quote():
    assert parse_rating('Trader Action: Buy\n**FINAL TRADING DECISION**: HOLD') == 'Hold'


@pytest.mark.parametrize('level,invalid', [('604-607', True), ('580-585', False), ('589.263', False)])
def test_suntv_resistance_relative_to_fixed_target(level, invalid):
    state = _decision_state()
    state['lstm_signal_context']['signal']['entry_price'] = 572.10
    text = f'Hitting the +3% target requires overcoming supply near Rs {level}.'
    assert any('RESISTANCE_BEYOND_TARGET' in x for x in decision_grounding_issues(text, state)) == invalid


def test_beyond_target_resistance_is_allowed_as_context_not_prerequisite():
    text = 'Resistance at Rs 110 is beyond the target; it may affect sentiment but need not be crossed.'
    assert not any('RESISTANCE_BEYOND_TARGET' in x for x in decision_grounding_issues(text, _decision_state()))


def test_feature_definitions_reach_independent_analysts_without_model_bias():
    text = render_technical_snapshot(_context())
    for fragment in ['(close - prior_high20) / prior_high20', '(close - open) / (high - low)', 'not a support break', 'not a percentile']:
        assert fragment in text
    assert 'LSTM QUANTITATIVE EVIDENCE' not in text


@pytest.mark.parametrize('text,bad', [
    ('Negative breakout strength confirms structural breakdown.', True),
    ('Negative breakout strength means below the prior high, not structural breakdown.', False),
    ('Entry requires a verified 60% target-hit probability.', True),
    ('60% is target/stop-only break-even arithmetic, not a verified probability.', False),
])
def test_semantic_misuse_is_reviewed(text, bad):
    issues = decision_grounding_issues(text, _decision_state())
    assert any(x.startswith(('BREAKOUT_SEMANTICS', 'FORECAST_PROOF_REQUIREMENT')) for x in issues) == bad


@pytest.mark.parametrize('action', ['Hold', 'Sell'])
def test_pm_veto_requires_specific_disagreement_field(action):
    state = _decision_state()
    state['trader_investment_plan'] = 'FINAL TRANSACTION PROPOSAL: **BUY**'
    draft = f'Rating: {action}\nCandidate Rank: 2\nLSTM Thesis Assessment: INSUFFICIENT_EVIDENCE'
    assert any('MISSING_TRADER_DISAGREEMENT' in x for x in decision_contract_issues(draft, state, 'Portfolio Manager'))
    draft += '\nTrader Disagreement Reason: The trader weights support more heavily; the dated close below support changes my target/stop assessment.'
    assert not decision_contract_issues(draft, state, 'Portfolio Manager')


def test_no_veto_field_required_when_agreeing_or_standalone():
    state = _decision_state()
    state['trader_investment_plan'] = 'Action: Buy'
    draft = 'Rating: Buy\nCandidate Rank: 2\nLSTM Thesis Assessment: SUPPORTED'
    assert not decision_contract_issues(draft, state, 'Portfolio Manager')
    assert not decision_contract_issues('Rating: Sell', {}, 'Portfolio Manager')


def test_quoted_upstream_action_does_not_block_same_final_action_repair():
    draft = 'Trader Action: Buy\nFinal Decision: HOLD'
    llm = Mock()
    llm.invoke.return_value = AIMessage(content='Final Decision: HOLD\nCandidate Rank: 2\nLSTM Thesis Assessment: INSUFFICIENT_EVIDENCE')
    result, tags = repair_decision_grounding(draft, _decision_state(), 'prompt', None, llm, str, 'Portfolio Manager')
    assert tags == ['REPAIRED_FINAL_GROUNDING']
    assert 'ACTION_CHANGE_REJECTED' not in result


def test_conflicting_final_headings_are_not_silently_accepted():
    text = 'Final Decision: Buy\nFINAL TRADING DECISION: Sell\nCandidate Rank: 2\nLSTM Thesis Assessment: REJECTED'
    assert any('CONFLICTING_ACTIONS' in x for x in decision_contract_issues(text, _decision_state(), 'Portfolio Manager'))


@pytest.mark.parametrize('action', ['Hold', 'Sell'])
@pytest.mark.parametrize('fallback', [False, True])
def test_pm_veto_repair_preserves_action_in_both_output_paths(action, fallback):
    from tradingagents.agents.schemas import PortfolioDecision
    from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
    state = _decision_state()
    state['trader_investment_plan'] = 'Action: Buy'
    assessment = 'INSUFFICIENT_EVIDENCE' if action == 'Hold' else 'REJECTED'
    fields = dict(rating=action, executive_summary='Stay flat.', investment_thesis='The support test is adverse.',
                  candidate_rank=2, lstm_thesis_assessment=assessment, model_disagreement_reason='Support test argues against entry.')
    reason = 'The Trader weights support more heavily; the dated close below support outweighs it for me.'
    llm = Mock()
    if fallback:
        llm.with_structured_output.return_value.invoke.side_effect = [ValueError('Malformed JSON'), ValueError('Malformed JSON')]
        draft = f'Rating: {action}\nCandidate Rank: 2\nLSTM Thesis Assessment: {assessment}\nModel Disagreement Reason: Support test argues against entry.'
        llm.invoke.side_effect = [AIMessage(content=draft), AIMessage(content=draft + '\nTrader Disagreement Reason: ' + reason)]
    else:
        llm.with_structured_output.return_value.invoke.side_effect = [PortfolioDecision(**fields), PortfolioDecision(**fields, trader_disagreement_reason=reason)]
    result = create_portfolio_manager(llm)(state)
    assert parse_rating(result['final_trade_decision']) == action
    assert reason in result['final_trade_decision']
    assert 'REPAIRED_FINAL_GROUNDING' in result['data_quality_tags']
    assert llm.with_structured_output.return_value.invoke.call_count == 2
    assert llm.invoke.call_count == (2 if fallback else 0)


def test_risk_agents_receive_macro_transmission_instruction():
    from tradingagents.agents.utils.market_outlook import get_market_outlook_instruction
    from tests.test_market_outlook import outlook
    text = get_market_outlook_instruction({'market_outlook_context': outlook()})
    assert 'dated event/source' in text
    assert 'transmission as a hypothesis' in text


def test_probability_arithmetic_and_evidence_reference_are_explicit():
    from tradingagents.agents.utils.entry_decision import get_entry_decision_instruction
    from tradingagents.agents.utils.lstm_context import render_lstm_compact_context
    from tradingagents.agents.schemas import TraderProposal, PortfolioDecision
    assert 'not a required measured forecast' in render_lstm_compact_context(_context())
    assert 'Supporting Evidence always means evidence for the upward LSTM thesis' in get_entry_decision_instruction(_decision_state())
    for schema in [TraderProposal, PortfolioDecision]:
        assert 'FOR the upward LSTM thesis' in schema.model_fields['supporting_evidence'].description
        assert 'AGAINST the upward LSTM thesis' in schema.model_fields['contradicting_evidence'].description
