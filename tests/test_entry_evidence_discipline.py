from tradingagents.agents.utils.grounding import find_entry_evidence_issues


def test_daily_volume_is_not_institutional_flow():
    issues = find_entry_evidence_issues(
        'Low volume proves institutional distribution.', {'lstm_signal_context': {}}
    )
    assert any('MICROSTRUCTURE_INFERENCE' in issue for issue in issues)


def test_qualified_volume_hypothesis_is_allowed():
    assert not find_entry_evidence_issues(
        'Low volume may indicate distribution, but this is a hypothesis.',
        {'lstm_signal_context': {}},
    )


def test_standalone_is_unchanged():
    assert not find_entry_evidence_issues('Low volume proves institutional distribution.', {})


def test_rejected_thesis_needs_disagreement():
    issues = find_entry_evidence_issues(
        '**LSTM Thesis Assessment**: REJECTED\n**Model Disagreement Reason**: None',
        {'lstm_signal_context': {}},
    )
    assert any('MISSING_DISAGREEMENT' in issue for issue in issues)


def test_rank_is_checked_against_supplied_fact():
    state = {'lstm_signal_context': {'signal': {'rank': 4}}}
    assert any('CANDIDATE_RANK' in x for x in find_entry_evidence_issues('**Candidate Rank**: N/A', state))
    assert not find_entry_evidence_issues('**Candidate Rank**: 4', state)


def test_universal_confirmation_requirement_is_reviewed():
    assert any('CONFIRMATION_REQUIREMENT' in x for x in find_entry_evidence_issues(
        'A BUY always requires volume expansion.', {'lstm_signal_context': {}}))
    assert not find_entry_evidence_issues(
        'Volume expansion would strengthen the setup; failure of support argues against entry.',
        {'lstm_signal_context': {}})


def test_empty_evidence_fields_conflict_with_technical_narrative():
    text = ('RSI14 is 48.87 and price is below SMA20.\n'
            '**Supporting Evidence**: None verified\n'
            '**Contradicting Evidence**: None verified')
    assert any('EMPTY_EVIDENCE_FIELDS' in x for x in find_entry_evidence_issues(
        text, {'lstm_signal_context': {}}))


def test_missing_data_is_not_forced_into_evidence():
    assert not find_entry_evidence_issues(
        '**Supporting Evidence**: None verified\n**Contradicting Evidence**: None verified',
        {'lstm_signal_context': {}})


def test_prefixed_atr_distance_does_not_falsely_conflict():
    state = {
        'lstm_signal_context': {
            'trade': {'target_price': 925.97, 'stop_loss_price': 858.55},
            'signal': {'close': 899.00, 'atr14': 29.63},
        }
    }
    # 26.97 / 29.63 = 0.9102 ATR target, 40.45 / 29.63 = 1.3652 ATR stop.
    text = "The ATR path asymmetry (0.91 ATR target vs 1.37 ATR stop) is a range observation."
    issues = find_entry_evidence_issues(text, state)
    assert not any('ATR_DISTANCE_CONFLICT' in issue for issue in issues)
