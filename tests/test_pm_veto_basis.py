from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from tests.test_lstm_signal_context import _decision_state
from tradingagents.agents.utils.grounding import decision_contract_issues, repair_decision_grounding


def veto(reason, action='Hold'):
    return (f'Rating: {action}\nCandidate Rank: 2\nLSTM Thesis Assessment: INSUFFICIENT_EVIDENCE'
            f'\nTrader Disagreement Reason: {reason}')


@pytest.mark.parametrize('reason,bad', [
    ('The liquidity vacuum (0.47x average volume) undermines the rebound.', True),
    ('Target-first resolution requires confirmed bid absorption.', True),
    ('The close near the low on 2.35x volume outweighs the support test.', False),
    ('Volume was 0.47x. A liquidity vacuum is unverified; the forecast remains uncertain.', False),
    ('The absence of order-flow data does not prove thin bids.', False),
])
def test_veto_evidence(reason, bad):
    state = _decision_state()
    state['trader_investment_plan'] = 'Action: Buy'
    issues = decision_contract_issues(veto(reason), state, 'Portfolio Manager')
    assert any(i.startswith('UNSUPPORTED_VETO_BASIS') for i in issues) == bad
    assert not decision_contract_issues(veto(reason, 'Buy'), state, 'Portfolio Manager')


def test_buy_veto_repair_can_retain_hold_on_uncertainty():
    state = _decision_state()
    state['trader_investment_plan'] = 'Action: Buy'
    draft = veto('The liquidity vacuum (0.47x average volume) undermines the rebound.')
    corrected = veto('Participation was below average. Bid depth is unknown; I remain flat on forecast uncertainty.')
    llm = Mock()
    llm.invoke.return_value = AIMessage(content=corrected)
    result, tags = repair_decision_grounding(draft, state, 'prompt', None, llm, str, 'Portfolio Manager')
    assert result == corrected
    assert tags == ['REPAIRED_FINAL_GROUNDING']
    llm.invoke.assert_called_once()
