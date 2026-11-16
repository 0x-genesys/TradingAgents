from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from tests.test_lstm_signal_context import _decision_state
from tradingagents.agents.utils.grounding import decision_contract_issues, decision_grounding_issues, repair_decision_grounding


@pytest.mark.parametrize('text,flag', [
    ('The closer target mathematically favors upside resolution.', True),
    ('Payoff geometry ensures the target is more probable than the stop.', True),
    ('The closer target does not prove a directional edge.', False),
    ('Target distance is 1 ATR and stop distance is 1.5 ATR.', False),
    ('Support held on the dated close; the target is reachable within recent ranges.', False),
])
def test_distance_is_not_directional_evidence(text, flag):
    issues = decision_grounding_issues(text, _decision_state())
    assert any('DISTANCE_NOT_EDGE' in x for x in issues) == flag


@pytest.mark.parametrize('text,flag', [
    ('The LSTM rank validates historically positive target-before-stop analogues.', True),
    ('LSTM score identifies this setup as historically resolving into target hits.', True),
    ('The model rank does not establish historical success.', False),
    ('The LSTM score is an uncalibrated prior, not a measured win probability.', False),
    ('The model was trained on historical prices.', False),
])
def test_historical_success_requires_supplied_evidence(text, flag):
    assert any('UNSUPPORTED_HISTORICAL_EDGE' in x for x in decision_grounding_issues(text, _decision_state())) == flag


@pytest.mark.parametrize('action', ['Buy', 'Hold', 'Sell'])
def test_risk_reconciliation_is_symmetric(action):
    state = _decision_state()
    state['risk_debate_state'] = {'history': 'Conservative: momentum decay threatens the support test.'}
    draft = f'Rating: {action}\nCandidate Rank: 2\nLSTM Thesis Assessment: SUPPORTED'
    assert any('MISSING_RISK_RECONCILIATION' in x for x in decision_contract_issues(draft, state, 'Portfolio Manager'))
    draft += '\nRisk Reconciliation: Momentum decay threatens support; the dated support rejection receives more weight, with continued downside a forecast risk.'
    assert not any('MISSING_RISK_RECONCILIATION' in x for x in decision_contract_issues(draft, state, 'Portfolio Manager'))
    assert not decision_contract_issues('Rating: Buy', {}, 'Portfolio Manager')


def test_mocked_repair_retains_buy_and_reconciles_risk():
    state = _decision_state()
    state['risk_debate_state'] = {'history': 'Conservative: momentum decay threatens support.'}
    draft = 'Rating: Buy\nCandidate Rank: 2\nLSTM Thesis Assessment: SUPPORTED'
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=draft + '\nRisk Reconciliation: The dated support rejection outweighs momentum decay, but a support failure remains a downside risk.')
    result, tags = repair_decision_grounding(draft, state, 'prompt', None, llm, str, 'Portfolio Manager')
    assert 'Risk Reconciliation:' in result
    assert tags == ['REPAIRED_FINAL_GROUNDING']
    assert result.startswith('Rating: Buy')


@pytest.mark.parametrize('fallback', [False, True])
def test_pm_node_repairs_and_renders_risk_reconciliation(fallback):
    from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
    from tradingagents.agents.schemas import PortfolioDecision
    state = _decision_state()
    state['risk_debate_state']['history'] = 'Conservative: momentum decay threatens support.'
    fields = dict(rating='Buy', executive_summary='Enter on the support test.',
                  investment_thesis='The dated support rejection favors the target path.',
                  candidate_rank=2, lstm_thesis_assessment='SUPPORTED')
    reason = 'Momentum decay threatens support, but the dated rejection at support receives more weight; failure remains a risk.'
    llm = Mock()
    if fallback:
        llm.with_structured_output.return_value.invoke.side_effect = [ValueError('Malformed JSON'), ValueError('Malformed JSON')]
        draft = 'Rating: Buy\nCandidate Rank: 2\nLSTM Thesis Assessment: SUPPORTED'
        llm.invoke.side_effect = [AIMessage(content=draft), AIMessage(content=draft + '\nRisk Reconciliation: ' + reason)]
    else:
        llm.with_structured_output.return_value.invoke.side_effect = [PortfolioDecision(**fields), PortfolioDecision(**fields, risk_reconciliation=reason)]
    result = create_portfolio_manager(llm)(state)
    assert reason in result['final_trade_decision']
    assert 'REPAIRED_FINAL_GROUNDING' in result['data_quality_tags']
    assert llm.with_structured_output.return_value.invoke.call_count == 2
    assert llm.invoke.call_count == (2 if fallback else 0)


def test_failed_reconciliation_repair_is_bounded_and_cannot_flip_buy():
    state = _decision_state()
    state['risk_debate_state'] = {'history': 'Conservative: momentum decay threatens support.'}
    draft = 'Rating: Buy\nCandidate Rank: 2\nLSTM Thesis Assessment: SUPPORTED'
    llm = Mock()
    llm.invoke.return_value = AIMessage(content='Rating: Hold\nRisk Reconciliation: Downside dominates.')
    result, tags = repair_decision_grounding(draft, state, 'prompt', None, llm, str, 'Portfolio Manager')
    assert result.startswith(draft)
    assert 'INVALID_FINAL_GROUNDING' in tags
    llm.invoke.assert_called_once()
