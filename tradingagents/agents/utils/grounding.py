"""Bounded evidence checks for decision synthesis, never an action policy.

These checks recognize explicit claims about supplied facts. They do not certify
all natural-language reasoning or estimate the probability of a winning trade.
"""

from __future__ import annotations

import math
import re

from tradingagents.agents.schemas import (
    EvidenceLimitation,
    LSTMThesisAssessment,
    PMBuyReassessment,
    PortfolioDecision,
    PortfolioRating,
    TraderAction,
    render_pm_decision,
)
from tradingagents.agents.utils.agent_utils import (
    find_trade_arithmetic_issues,
    find_unsupported_optional_source_claims,
    find_unsupported_upstream_claims,
)
from tradingagents.agents.utils.structured import invoke_structured_or_freetext
from tradingagents.agents.utils.lstm_context import fixed_trade_facts
from tradingagents.agents.utils.rating import primary_decisions


def _clauses(text: str) -> list[str]:
    normalized = text.translate(str.maketrans({"\u2212": "-", "\u2013": "-"}))
    normalized = re.sub(r"[*`]", "", normalized)
    return [s.strip() for s in re.split(
        r"(?<=[.!?])\s+|\n+|;|\b(?:but|yet|however)\b", normalized,
        flags=re.IGNORECASE,
    ) if s.strip()]


def find_current_evidence_issues(text: str, state: dict) -> list[str]:
    context = state.get("lstm_signal_context")
    if not context:
        return []
    signal = context["signal"]
    values = signal["technical_snapshot"]["values"]
    facts_date = signal["technical_snapshot"]["data_timestamp"]
    levels = fixed_trade_facts(context)
    issues = []
    model = r"\b(?:lstm|model|score|rank(?:ing)?|feature|geometry|quantitative prior)\b"
    proof = r"\b(?:affirms?|confirms?|validates?|proves?|guarantees?|establishes?)\b"
    market_truth = r"intact|exhaustion|institutional|absorption|structural failure|non-destructive|uptrend|not occurring|trend breakdown|upward resolution|target.first|upside outcome"
    negation = r"\b(?:cannot|can't|doesn't|does not|not|no evidence to|insufficient evidence to|no direct|without confirmed|no confirmed|without|neither)\s+(?:(?:by itself|itself|alone|necessarily|data exists to|order-flow data exists to|order flow data exists to)\s+)?(?:confirm|validate|prove|guarantee|establish)\b"
    aliases = [
        (r"(?:five[- ](?:day|session)|5[- ]?(?:d|day|session)) return", "return_5d", 100),
        (r"(?:twenty[- ](?:day|session)|20[- ]?(?:d|day|session)) return", "return_20d", 100),
        (r"RSI(?:14)?", "rsi14", 1),
        (r"MACD histogram", "macd_histogram", 1),
        (r"(?:price|close)\s*/\s*(?:SMA|MA)20", "price_vs_ma20", 1),
        (r"(?:price|close)\s*/\s*(?:SMA|MA)50", "price_vs_ma50", 1),
        (r"SMA200", "sma200", 1),
        (r"SMA20", "sma20", 1),
        (r"SMA50", "sma50", 1),
    ]
    for clause in _clauses(text):
        # The 14 in RSI-14 names the indicator period, not its measured value.
        clause = re.sub(r"\bRSI(?:-\s*14|\s+14|\s*\(14\))(?!\d)", "RSI14", clause, flags=re.I)
        # Conditional scenarios and explicit denials are not asserted observations.
        hypothetical = bool(re.match(r"(?:if|suppose|assuming|hypothetically)\b", clause, re.I))
        if not hypothetical:
            for part in re.split(r",\s*(?:but|yet|and)\s*", clause, flags=re.I):
                if (re.search(model, part, re.I) and re.search(proof, part, re.I)
                        and re.search(market_truth, part, re.I)
                        and not re.search(negation, part, re.I)
                        and not re.search(r"\bis\s+(?:also\s+|simply\s+|merely\s+)?(?:a\s+)?(?:hypothes|unproven|unverified)", part, re.I)):
                    issues.append("MODEL_INFLUENCE_NOT_MARKET_PROOF: " + part)
            if re.search(model + r".{0,180}\bexceeds?\b.{0,100}(?:hit rate|win rate|probability)", clause, re.I):
                issues.append("RANK_IS_NOT_HIT_PROBABILITY: " + clause)
            probability = re.search(
                r"(?:probability|win rate|hit rate|hit-rate)\s*"
                r"(?:(?:is|of|near|at|above|below|exceeds?|hovers near|baseline)\s*)?"
                r"(?:approximately\s*|about\s*|~)?\d+(?:\.\d+)?\s*%",
                clause, re.I,
            )
            if (probability and not re.search(r"requir|break.?even|threshold|hypothetical|subjective|uncalibrated estimate", clause, re.I)):
                issues.append("UNSOURCED_HIT_PROBABILITY: label this as subjective judgment, not a measured rate: " + clause)

        for alias, key, scale in aliases:
            expected = values.get(key)
            if expected is None or hypothetical:
                continue
            transition = re.search(rf"\b{alias}\b\s*(?:(?:cooled|normalized|retreated|fell|dropped|fell from|from)\s+)?\d+(?:\.\d+)?\s*(?:->|→|to)\s*([+-]?\d[\d,]*(?:\.\d+)?)", clause, re.I)
            if transition:
                matches = [transition]
            else:
                pattern = rf"(?<!/)\b{alias}\b\s*(?:(?:is|at|of|=|:|reading of)\s*)?([+-]?\d[\d,]*(?:\.\d+)?)"
                matches = list(re.finditer(pattern, clause, re.I))
            for match in matches:
                if state.get("market_regime_validation") and re.search(
                    r"(?:universe|market[- ]regime|mean)\s+(?:mean\s+)?$", clause[:match.start()], re.I,
                ):
                    continue
                if key in {"sma20", "sma50", "sma200", "ema10", "vwma20"} and re.match(r"\s*(?:[x×%]|times\b)", clause[match.end():], re.I):
                    continue
                actual = float(match.group(1).replace(",", ""))
                num_str = match.group(1)
                decimals = len(num_str.split(".")[1]) if "." in num_str else 0
                tol = max(0.06, 0.5 * 10 ** (-decimals))
                if key == "rsi14":
                    tol = max(0.25, tol)
                if not math.isclose(actual, float(expected) * scale, abs_tol=tol, rel_tol=0.005):
                    issues.append(f"NUMERIC_CONFLICT: {key}={float(expected) * scale:.6f} as of {facts_date}; reconcile dated sources: {clause}")
            if key in {"return_5d", "return_20d", "macd_histogram"}:
                sign = re.search(rf"\b{alias}\b\s+(?:is|remains)\s+(?:deeply |firmly )?(positive|negative)\b", clause, re.I)
                if sign and ((sign[1].lower() == "positive" and expected < 0) or (sign[1].lower() == "negative" and expected > 0)):
                    issues.append(f"SIGN_CONFLICT: {key}={expected} as of {facts_date}: {clause}")

        if (re.search(r"(?:volume|participation).{0,100}(?:confirms?|proves?|indicat(?:es|ing)|reflects?|represents?|is characteristic of).{0,80}(?:absorption|supply exhaustion|seller exhaustion|healthy digestion|profit.taking|institutional)", clause, re.I)
                and not re.search(negation, clause, re.I)
                and not re.search(r"\b(?:may|might|could|unverified|unknown|uncertain|unclear|unproven|whether|no|without|none|unavailable|neither)\b|hypothes|cannot be determined|to be determined|open question", clause, re.I)
                and not re.search(r"rather than (?:proven |verified )?(?:absorption|supply exhaustion|seller exhaustion|healthy digestion|institutional)", clause, re.I)
                and not re.search(r"\b(?:no|without)\b.{0,60}\b(?:confirm|validate|prove|establish|absorption|institutional|order[- ]flow|data exists|evidence exists)\b", clause, re.I)):
            issues.append("UNVERIFIED_ORDER_FLOW: volume alone does not establish absorption or participant identity: " + clause)
        for name in ("target", "stop"):
            price = re.search(rf"\b{name}(?: loss)?(?: price)?\s*(?:is|at|of|:|=)?\s*[\u20b9$]\s*([\d,]+(?:\.\d+)?)", clause, re.I)
            # Respect the precision the author reported (e.g. 520 rounds 520.15) with minimum 1 paisa (0.01) tolerance.
            tolerance = max(0.01, 0.5 * 10 ** (-len(price[1].split(".")[1]) if price and "." in price[1] else 0))
            if price and not math.isclose(float(price[1].replace(",", "")), levels[name + "_price"], abs_tol=tolerance + 1e-8):
                issues.append(f"FIXED_LEVEL_CONFLICT: {name} price={levels[name + '_price']:.4f}: {clause}")
            # Do not associate a stop mention with a later target's ATR value (or vice versa).
            other = "stop" if name == "target" else "target"
            p1 = (
                rf"\b{name}(?: distance)?\b(?:(?!\b(?:target|stop)\b).){{0,65}}?"
                rf"(\d+(?:\.\d+)?)\s*ATRs?(?!\s*(?:to\s+|for\s+)?{other}\b)"
            )
            p2 = rf"(\d+(?:\.\d+)?)\s*ATRs?\s*(?:to\s+|for\s+)?\b{name}\b"
            matched_distances = [
                float(m) for m in re.findall(p1, clause, re.I) + re.findall(p2, clause, re.I)
            ]
            for distance in matched_distances:
                if not math.isclose(distance, levels[name + "_distance_atr"], abs_tol=0.06):
                    issues.append(f"ATR_DISTANCE_CONFLICT: {name}={levels[name + '_distance_atr']:.4f} ATR: {clause}")
        if re.search(r"target.{0,100}(?:maps? directly|mapped directly|coincides|equals).{0,50}MA20/MA50", clause, re.I):
            ma20, ma50 = values["sma20"], values["sma50"]
            if all(abs(levels["target_price"] / value - 1) > 0.01 for value in (ma20, ma50) if value > 0):
                issues.append(f"TARGET_MA_CONFLICT: target={levels['target_price']:.4f}, SMA20={ma20:.4f}, SMA50={ma50:.4f}: {clause}")
    return list(dict.fromkeys(issues))


def find_regime_evidence_issues(text: str, state: dict) -> list[str]:
    """Check explicitly named supplied universe metrics, not arbitrary forecasts."""
    validation = state.get("market_regime_validation") or {}
    if validation.get("status") not in ("COMPLETE", "PARTIAL"):
        return []
    context = state["market_regime_context"]
    aliases = {
        "mean_return_5d": r"mean_return_5d|(?:universe|market[- ]regime)\s+mean\s+(?:5[- ]day|five[- ]session)\s+return",
        "mean_return_20d": r"mean_return_20d|(?:universe|market[- ]regime)\s+mean\s+(?:20[- ]day|twenty[- ]session)\s+return",
        "above_sma50_fraction": r"above_sma50_fraction|(?:universe|market[- ]regime)\s+(?:fraction|breadth)\s+above\s+SMA50",
        "above_sma200_fraction": r"above_sma200_fraction|(?:universe|market[- ]regime)\s+(?:fraction|breadth)\s+above\s+SMA200",
    }
    issues = []
    for clause in _clauses(text):
        if re.match(r"(?:if|suppose|assuming|hypothetically)\b", clause, re.I):
            continue
        for key, alias in aliases.items():
            expected = context["values"].get(key)
            if expected is None:
                continue
            pattern = rf"\b(?:{alias})\b\s*(?:(?:is|at|of|=|:)\s*)?([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)(\s*%)?"
            for match in re.finditer(pattern, clause, re.I):
                actual = float(match[1])
                scale = 100 if match[2] else 1
                decimals = len(match[1].split(".")[1]) if "." in match[1] and "e" not in match[1].lower() else 0
                tolerance = 0.5 * 10 ** -decimals if match[2] else 1e-8
                if not math.isclose(actual, expected * scale, abs_tol=tolerance + 1e-8):
                    issues.append(
                        f"REGIME_NUMERIC_CONFLICT: {key}={expected} (fraction) as of "
                        f"{context['data_date']}; reconcile dated universe sources: {clause}"
                    )
    return list(dict.fromkeys(issues))


def _explicit_actions(text: str) -> set[str]:
    return {action.lower() for action in primary_decisions(text)}


def find_entry_evidence_issues(text: str, state: dict) -> list[str]:
    """Flag explicit evidence overclaims without deciding the trade action."""
    if 'lstm_signal_context' not in state:
        return []
    issues = []
    for clause in _clauses(text):
        if re.search(r'\b(?:buy|entry)\b.{0,40}\balways requires?\b.{0,50}(?:volume expansion|confirmation|positive MACD|catalyst)', clause, re.I):
            issues.append('CONFIRMATION_REQUIREMENT: Do not impose universal breakout confirmation on a pullback entry. Explain ticker-specific target/stop evidence and distinguish forecast uncertainty from missing facts: ' + clause)
        if (re.search(r'\bvolume\b', clause, re.I)
                and re.search(r'\b(proves?|establishes?|denotes?|confirms?)\b', clause, re.I)
                and re.search(r'institutional|liquidity vacuum|order.book depth', clause, re.I)
                and not re.search(r'cannot|does not|hypothes|may|might|could|\bno\b|\bwithout\b|\bnone\b|\bunavailable\b|\bnot\b|neither', clause, re.I)
                and not re.search(r'\b(?:no|without)\b.{0,60}\b(?:confirm|validate|prove|establish|absorption|institutional|order[- ]flow|data exists|evidence exists)\b', clause, re.I)):
            issues.append('MICROSTRUCTURE_INFERENCE: Daily volume alone cannot establish institutional flows or order-book liquidity; qualify the inference or cite direct dated evidence: ' + clause)
    normalized = re.sub(r'[*`]', '', text)
    empty_evidence = all(re.search(
        rf'{label} Evidence\s*:\s*(?:None(?: verified)?|N/A)\s*(?:\n|$)', normalized, re.I
    ) for label in ('Supporting', 'Contradicting'))
    if empty_evidence and re.search(r'\b(?:RSI14|SMA20|SMA50|SMA200|MACD|ATR)\b', normalized, re.I):
        issues.append('EMPTY_EVIDENCE_FIELDS: The narrative discusses technical evidence but both evidence lists are empty. Reconcile the lists with supplied facts, or explain why these observations are unverified; do not invent evidence.')
    expected_rank = ((state.get('lstm_signal_context') or {}).get('signal') or {}).get('rank')
    rank = re.search(r'Candidate Rank\s*:\s*([^\n]+)', normalized, re.I)
    if expected_rank is not None and rank:
        parsed = re.fullmatch(r'#?(\d+)(?:\s*(?:of|/)\s*(\d+)(?:\s+scored)?(?:\s+tickers)?)?', rank[1].strip(), re.I)
        if not parsed or int(parsed[1]) != expected_rank:
            issues.append(f'CANDIDATE_RANK: Use supplied candidate rank {expected_rank}, not {rank[1].strip()}.')
        count = ((state.get('lstm_signal_context') or {}).get('universe') or {}).get('scored_count')
        if parsed and parsed[2] and count is not None and int(parsed[2]) != count:
            issues.append(f'CANDIDATE_UNIVERSE: Use supplied scored count {count}, not {parsed[2]}.')
    assessment = re.search(r'LSTM Thesis Assessment\s*:\s*(SUPPORTED|REJECTED|INSUFFICIENT_EVIDENCE)', normalized, re.I)
    disagreement = re.search(r'Model Disagreement Reason\s*:\s*([^\n]+)', normalized, re.I)
    if assessment and assessment[1].upper() == 'REJECTED' and (
            not disagreement or disagreement[1].strip().lower() in {'none', 'n/a', 'null'}):
        issues.append('MISSING_DISAGREEMENT: A rejected thesis requires the specific evidence supporting disagreement; do not invent a reason or change action automatically.')
    return issues + find_microstructure_claims(text, state)


def find_microstructure_claims(text: str, state: dict) -> list[str]:
    """Detect explicit flow/depth assertions, not hypothetical scenario discussion."""
    issues = []
    for clause in _clauses(text):
        concept = r'thin bid(?:s| defense)?|trapped liquidity|(?<!macro/)(?<!macro\s)(?<!market[- ])(?:unverified )?liquidity(?! shocks?)|order.book depth|institutional (?:selling|distribution|flows?)|adverse microstructure|microstructural friction'
        if not re.search(concept, clause, re.I):
            continue
        promoted_to_fact = re.search(r'(?:unverified liquidity|thin bid defense).{0,60}\b(?:increases?|creates?|causes?)\b', clause, re.I)
        if promoted_to_fact:
            issues.append('MICROSTRUCTURE_INFERENCE: An unverified liquidity hypothesis cannot establish execution risk: ' + clause)
            continue
        if re.search(r'hypothes|unknown|unverified|not verified|unavailable|rather than|cannot|does not|may|might|could|\bwithout\b|\bno\b|\bnot\b|\bwhether\b|\buncertain\b|\bunclear\b|\bunproven\b|\bneither\b|open question', clause, re.I):
            continue
        assertion = re.search(r'\b(?:indicates?|indicating|creates?|creating|confirms?|proves?|verified|observed|demonstrates?)\b', clause, re.I)
        if assertion:
            issues.append('MICROSTRUCTURE_INFERENCE: Supply direct dated flow/depth evidence, not daily OHLC or volume, or label this as an unverified hypothesis and do not use it as established entry risk: ' + clause)
    return issues


def _veto_basis_issue(reason: str, state: dict) -> str | None:
    """Only challenge an asserted veto premise, not an uncertain forecast."""
    for clause in _clauses(reason):
        unsupported = find_microstructure_claims(clause, state) or find_unsupported_optional_source_claims(clause, state)
        if not unsupported:
            if re.search(r"\b(?:unknown|unverified|hypothetical|could|might|may|not|without|no)\b", clause, re.I):
                continue
            volume_as_depth = re.search(r"liquidity vacuum|thin bids?", clause, re.I) and re.search(r"\bvolume\b", clause, re.I)
            requires_flow = re.search(r"\brequires? (?:confirmed|verified) (?:bid absorption|order.flow confirmation)", clause, re.I)
            if not (volume_as_depth or requires_flow):
                continue
        return ("UNSUPPORTED_VETO_BASIS: Remove the unsupported premise from the Trader "
                "Disagreement Reason. Explain which remaining dated observation outweighs "
                "the BUY case, or acknowledge forecast uncertainty. Do not change action: " + clause)
    return None


def decision_contract_issues(text: str, state: dict, agent_name: str) -> list[str]:
    """Require LSTM decision fields on both rendered structured and free-text paths."""
    if not state.get('lstm_signal_context') or agent_name not in {'Trader', 'Portfolio Manager'}:
        return []
    normalized = re.sub(r'[*`]', '', text)
    issues = []
    if len(_explicit_actions(text)) > 1:
        issues.append('CONFLICTING_ACTIONS: Multiple final actions are present; provide one unambiguous decision.')
    if not re.search(r'LSTM Thesis Assessment\s*:\s*(?:SUPPORTED|REJECTED|INSUFFICIENT_EVIDENCE)\s*(?:\n|$)', normalized, re.I):
        issues.append('MISSING_THESIS_ASSESSMENT: Include LSTM Thesis Assessment with one valid enum value; do not infer it from the action.')
    if not re.search(r'Candidate Rank\s*:', normalized, re.I):
        issues.append('MISSING_CANDIDATE_RANK: Include the supplied numeric Candidate Rank.')
    trader_actions = _explicit_actions(state.get('trader_investment_plan', ''))
    if agent_name == 'Portfolio Manager' and state.get('risk_debate_state', {}).get('history', '').strip():
        reconciliation = re.search(r'Risk Reconciliation\s*:\s*([^\n]+)', normalized, re.I)
        if not reconciliation or reconciliation[1].strip().lower() in {'none', 'n/a', 'null'}:
            issues.append('MISSING_RISK_RECONCILIATION: Address the strongest material opposing dated evidence for the final action, including BUY. Explain its weighting without inventing facts or changing action to agree.')
    if agent_name == 'Portfolio Manager' and trader_actions == {'buy'} and _explicit_actions(text) & {'hold', 'sell'}:
        section = re.search(r'^\s*Trader Disagreement Reason[^\S\n]*:(.*?)(?=\n[ \t]*(?:\n|[A-Za-z][^:\n]{1,50}:)|\Z)', normalized, re.I | re.M | re.S)
        reason = section[1].strip() if section else ''
        if reason.lower() in {'', 'none', 'n/a', 'null'}:
            issues.append('MISSING_TRADER_DISAGREEMENT: Explain the specific fact or different weighting that outweighs the Trader BUY case. New data is not required; do not change action to agree.')
        elif issue := _veto_basis_issue(reason, state):
            issues.append(issue)
    return issues


def find_target_path_issues(text: str, state: dict) -> list[str]:
    context = state.get('lstm_signal_context')
    if not context:
        return []
    target = fixed_trade_facts(context)['target_price']
    issues = []
    for clause in _clauses(text):
        if re.search(r'\b(?:not|need not|does not|cannot|hypothetical)\b', clause, re.I):
            continue
        if re.match(r'(?:if|suppose|assuming|hypothetically)\b', clause, re.I):
            continue
        if (re.search(r'(?:closer target|target distance|(?:atr|payoff|geometric|spatial|distance) (?:geometry|arithmetic|path|advantage|edge)|(?:atr[- ]weighted )?(?:path|payoff|geometric|spatial|distance) asymmetry|geometric path)', clause, re.I)
                and re.search(r'(?:favors?|favoring|favorable|mathematically favors?|ensures?|guarantees?|proves?|inherently favors|tilts?|biases?|skews?|supports?|requires? less)', clause, re.I)
                and re.search(r'(?:upside|probab|edge|advantage|target[- ](?:first|precedence|priority|before[- ]stop)|target capture|entry|buy|long|volatility)', clause, re.I)):
            issues.append('DISTANCE_NOT_EDGE: A nearer target alone does not establish directional edge or positive expectancy. Explain dated ticker-specific evidence, preserving valid distance arithmetic: ' + clause)
        if (re.search(r'\b(?:lstm|model|score|rank)\b', clause, re.I)
                and re.search(r'\bhistoric(?:al|ally)\b', clause, re.I)
                and re.search(r'(?:validates?|identifies|confirms?|proves?|guarantees?)', clause, re.I)
                and re.search(r'(?:success|target.hit|target hits|target.before.stop|win rate)', clause, re.I)):
            issues.append('UNSUPPORTED_HISTORICAL_EDGE: Score/rank is not measured historical success. Cite supplied outcome/calibration evidence, if available, or remove the empirical claim; retain an explicitly uncalibrated prior: ' + clause)
        if re.search(r'(?:target|entry).{0,70}(?:requires?|must|needs?)', clause, re.I):
            level = re.search(r'(?:resistance|supply|confirmation).{0,35}?(?:Rs\.?|INR|\u20b9|\$)\s*([\d,]+(?:\.\d+)?)', clause, re.I)
            if level and float(level[1].replace(',', '')) > target + 0.01:
                issues.append(f'RESISTANCE_BEYOND_TARGET: Fixed target is {target:.4f}; crossing {level[1]} is not necessary to book it. Separate contextual resistance from required target-path crossings: ' + clause)
        if re.search(r'negative breakout.{0,55}(?:confirms?|proves?|means|establishes?).{0,30}(?:breakdown|support break)', clause, re.I):
            issues.append('BREAKOUT_SEMANTICS: Negative breakout strength means below the prior high, not a support break by itself: ' + clause)
        if re.search(r'(?:entry|buy).{0,35}(?:requires?|needs?).{0,25}(?:verified|proven|measured).{0,20}\d+(?:\.\d+)?%.{0,25}(?:probability|hit rate)', clause, re.I):
            issues.append('FORECAST_PROOF_REQUIREMENT: Binary payoff arithmetic is not a mandatory measured forecast. Assess dated target/stop/horizon evidence without inventing a win rate: ' + clause)
    return issues


def find_pullback_grounding_issues(text: str, state: dict) -> list[str]:
    context = state.get("lstm_signal_context")
    if not context:
        return []
    signal = context.get("signal") or {}
    values = signal.get("technical_snapshot", {}).get("values", {})
    rp20 = values.get("range_position_20d")
    r5 = values.get("return_5d")
    if rp20 is None or r5 is None:
        return []
    if rp20 < 0.80 or r5 <= -0.01:
        return []
    if bool(_explicit_actions(text) & {"hold", "sell"}):
        return []
    issues = []
    pullback_claim = r"(?:pullback|digestion|stopped falling|stabilis(?:ing|ation)|stabiliz(?:ing|ation))"
    negation = r"\b(?:not|never|cannot|neither|no|without|unresolved|hypothetical|collapses?|fails?|absent|lacking|unsupported|invalid|reject(?:ed|s)?|disproved)\b"
    for clause in _clauses(text):
        if re.search(negation, clause, re.I):
            continue
        if re.search(pullback_claim, clause, re.I) and re.search(r"\b(?:setup|entry|opportunity|resumption|phase|observation|support(?:ing|s)?)\b", clause, re.I):
            issues.append(
                f"UNGROUNDED_PULLBACK_SETUP: Price at range position {rp20:.2f} (>= 0.80) with 5d return {r5 * 100:+.2f}% (> -1.0%) "
                f"is near-high consolidation, not an established pullback or healthy digestion: {clause}"
            )
    return issues


def decision_grounding_issues(text: str, state: dict) -> list[str]:
    return list(dict.fromkeys(
        find_unsupported_optional_source_claims(text, state)
        + find_unsupported_upstream_claims(text, state)
        + find_trade_arithmetic_issues(text, state)
        + find_current_evidence_issues(text, state)
        + find_regime_evidence_issues(text, state)
        + find_entry_evidence_issues(text, state)
        + find_target_path_issues(text, state)
        + find_pullback_grounding_issues(text, state)
    ))


def flag_incomplete_decision(text: str, state: dict, agent_name: str):
    """Validate after sanitization too, without making another model call."""
    issues = decision_contract_issues(text.split('**Unresolved evidence issues**')[0], state, agent_name)
    if not issues:
        return text, []
    prefix = 'FINAL' if agent_name == 'Portfolio Manager' else 'TRADER'
    if '**Incomplete decision fields**' not in text:
        text += '\n\n**Incomplete decision fields** (degraded; action unchanged):\n- ' + '\n- '.join(issues)
    return text, [f'INVALID_{prefix}_GROUNDING']


def _render_pm_buy_reassessment(result: PMBuyReassessment, state: dict) -> str:
    if result.action == TraderAction.BUY and not result.supporting_evidence:
        raise ValueError("BUY reassessment requires surviving positive evidence")
    rank = ((state.get("lstm_signal_context") or {}).get("signal") or {}).get("rank")
    assessment = {
        TraderAction.BUY: LSTMThesisAssessment.SUPPORTED,
        TraderAction.HOLD: LSTMThesisAssessment.INSUFFICIENT_EVIDENCE,
        TraderAction.SELL: LSTMThesisAssessment.REJECTED,
    }[result.action]
    summary = {
        TraderAction.BUY: "Enter the supplied long trade.",
        TraderAction.HOLD: "Stay flat while the target-before-stop path remains unresolved.",
        TraderAction.SELL: "Avoid the supplied long trade because dated evidence is adverse.",
    }[result.action]
    supporting = "; ".join(result.supporting_evidence) or "None verified"
    opposing = "; ".join(result.contradicting_evidence) or "None verified"
    decision = PortfolioDecision(
        rating=PortfolioRating(result.action.value),
        executive_summary=summary + " " + result.rationale,
        investment_thesis=result.rationale,
        risk_reconciliation=(
            f"Evidence for the upward thesis: {supporting}. "
            f"Evidence against it: {opposing}. Weighting: {result.rationale}"
        ),
        trader_disagreement_reason=(
            result.rationale if result.action != TraderAction.BUY else None
        ),
        lstm_thesis_assessment=assessment,
        candidate_rank=rank,
        supporting_evidence=result.supporting_evidence,
        contradicting_evidence=result.contradicting_evidence,
        model_disagreement_reason=(
            result.rationale if result.action != TraderAction.BUY else None
        ),
        evidence_limitation=(
            EvidenceLimitation.FORECAST_UNCERTAINTY
            if result.forecast_uncertainty
            else EvidenceLimitation.NONE
        ),
        missing_inputs=[],
        forecast_uncertainty=result.forecast_uncertainty,
    )
    return render_pm_decision(decision)


def repair_decision_grounding(
    draft,
    state,
    prompt,
    structured_llm,
    llm,
    render,
    agent_name,
    pm_buy_reassessment_llm=None,
):
    """Request at most one complete correction with bounded action handling."""
    if not state.get("lstm_signal_context") and not state.get("market_regime_validation") and agent_name != "Portfolio Manager":
        return draft, []
    issues = decision_grounding_issues(draft, state) + decision_contract_issues(draft, state, agent_name)
    if not issues:
        return draft, []
    unsupported_veto = [issue for issue in issues if issue.startswith("UNSUPPORTED_VETO_BASIS")]
    invalid_pm_veto = (
        agent_name == "Portfolio Manager"
        and unsupported_veto
        and _explicit_actions(state.get("trader_investment_plan", "")) == {"buy"}
        and bool(_explicit_actions(draft) & {"hold", "sell"})
    )
    material_buy_issue_prefixes = (
        "DISTANCE_NOT_EDGE",
        "MICROSTRUCTURE_INFERENCE",
        "MODEL_INFLUENCE_NOT_MARKET_PROOF",
        "RANK_IS_NOT_HIT_PROBABILITY",
        "UNSOURCED_HIT_PROBABILITY",
        "UNSUPPORTED_HISTORICAL_EDGE",
        "UNVERIFIED_ORDER_FLOW",
        "UNGROUNDED_PULLBACK_SETUP",
    )
    invalid_pm_buy_basis = (
        agent_name == "Portfolio Manager"
        and _explicit_actions(draft) == {"buy"}
        and any(issue.startswith(material_buy_issue_prefixes) for issue in issues)
    )
    instruction = (
        "Your draft has evidence-validation issues. Rewrite the complete decision once. "
        "Use supplied numerical facts or explicitly reconcile a conflict with a dated source. "
        "Model rank and sensitivity are not measured win rates or proof of institutional "
        "activity, an intact trend, or an observed reversal. Separate observations from "
        "hypotheses and future confirmation. Mark unsupported probability estimates as "
        "subjective judgments. This is a factual correction, not a new trading decision.\nIssues:\n- "
        + "\n- ".join(issues) + "\n\nPrevious draft:\n" + draft
    )
    if invalid_pm_veto:
        instruction += (
            "\nThe Portfolio Manager's only explicit override basis is unsupported, so it "
            "cannot override the upstream Trader BUY. Rewrite the complete Portfolio "
            "Manager decision with a BUY rating, remove the unsupported veto premise, "
            "and reconcile the strongest surviving dated adverse evidence. Remove every "
            "flagged claim instead of paraphrasing it. State volume only as an observed "
            "ratio without inferring liquidity, absorption, participant identity, or order "
            "flow. Treat the LSTM score only as an uncalibrated prior and never say it "
            "confirms, validates, proves, or quantifies a market outcome. Do not repeat "
            "issue codes. Do not use or infer later outcomes."
        )
    if invalid_pm_buy_basis:
        instruction += (
            "\nThe BUY draft uses at least one invalid directional premise. Remove every "
            "flagged premise, then independently choose BUY, HOLD, or SELL from the surviving "
            "frozen evidence. Do not preserve BUY merely because it was the original action. "
            "A BUY needs dated positive target-path evidence beyond model score/rank, target "
            "distance, moving-average membership, or an unsupported volume interpretation—for "
            "example: a real 5d pullback (<= -1.0%) inside a strong 20d uptrend (>= +7%) with "
            "RSI14 >= 52 and non-distribution volume (<= 1.7x when MACD histogram > 0, or quiet "
            "volume <= 1.0x when MACD histogram > -1.0), OR other dated stabilization/turning, "
            "lower-band mean-reversion, or catalyst evidence (these are examples, not a rigid "
            "checklist requiring MACD > 0 when volume is quiet and MACD histogram > -1.0). "
            "Near-high consolidation (5d return > -1.0% near highs) is not an "
            "established pullback or healthy digestion. Conversely, negative MACD histogram (<= -1.0) "
            "or elevated volume (>= 1.3x) paired with negative MACD histogram (< 0), "
            "close_strength <= -0.5, or RSI14 < 52 is active momentum/selling "
            "risk favoring HOLD rather than early BUY. "
            "A HOLD must reflect unresolved forecast evidence, not a universal demand for "
            "volume expansion or a completed reversal. Do not use or infer later outcomes."
        )
    preserve_action = bool(
        (state.get('lstm_signal_context') or state.get('market_regime_validation'))
        and not invalid_pm_veto
        and not invalid_pm_buy_basis
    )
    if preserve_action:
        instruction += (
            "\nFor this bounded factual repair, preserve the original action/rating exactly. "
            "Correct facts, decision fields and uncertainty only; do not make a new trading decision."
        )
    if invalid_pm_veto or invalid_pm_buy_basis:
        risk_history = (state.get("risk_debate_state") or {}).get("history", "")
        task = (
            "Correct one frozen Portfolio Manager decision."
            if invalid_pm_veto
            else "Re-evaluate one frozen Portfolio Manager BUY after removing invalid premises."
        )
        repair_prompt = (
            task + " Do not fetch data, use "
            "current information, or infer later outcomes. Use only the evidence below.\n\n"
            "Trade context:\n" + str(state.get("trade_context_note", ""))[:2_000]
            + "\n\nFrozen LSTM context:\n" + str(state.get("lstm_context_note", ""))[:6_000]
            + "\n\nFrozen market outlook:\n" + str(state.get("market_outlook_context", ""))[:3_000]
            + "\n\nResearch Manager plan:\n" + str(state.get("investment_plan", ""))[:6_000]
            + ("\n\nUpstream Trader BUY:\n" if invalid_pm_veto else "\n\nUpstream Trader decision:\n")
            + str(state.get("trader_investment_plan", ""))[:8_000]
            + "\n\nRisk debate:\n" + str(risk_history)[:8_000]
            + "\n\nCorrection requirements:\n" + instruction
        )
    else:
        repair_prompt = (
            prompt + [{"role": "user", "content": instruction}]
            if isinstance(prompt, list) else prompt + "\n\n" + instruction
        )
    if invalid_pm_buy_basis and pm_buy_reassessment_llm is not None:
        try:
            reassessment = pm_buy_reassessment_llm.invoke(repair_prompt)
            repaired = _render_pm_buy_reassessment(reassessment, state)
        except Exception:
            repaired = draft
    else:
        repaired = invoke_structured_or_freetext(
            structured_llm, llm, repair_prompt, render, agent_name + " grounding repair",
        )
    original_actions = _explicit_actions(draft)
    action_changed = preserve_action and bool(original_actions) and original_actions != _explicit_actions(repaired)
    if action_changed:
        repaired = draft
    remaining = decision_grounding_issues(repaired, state) + decision_contract_issues(repaired, state, agent_name)
    if invalid_pm_veto and _explicit_actions(repaired) != {"buy"}:
        remaining.append(
            "INVALID_VETO_OVERRIDE: Unsupported PM veto did not resolve to the upstream Trader BUY"
        )
    if invalid_pm_buy_basis and len(_explicit_actions(repaired)) != 1:
        remaining.append(
            "INVALID_BUY_RECONSIDERATION: Corrected PM decision must contain exactly one action"
        )
    if action_changed:
        remaining.append("ACTION_CHANGE_REJECTED: factual repair changed the original decision; original draft retained")
    prefix = "FINAL" if agent_name == "Portfolio Manager" else agent_name.upper().replace(" ", "_")
    if remaining:
        if invalid_pm_veto:
            repaired = draft
        elif invalid_pm_buy_basis and pm_buy_reassessment_llm is not None:
            repaired_actions = _explicit_actions(repaired)
            if repaired_actions in ({"hold"}, {"sell"}):
                # Tier 1: Reassessment independently chose HOLD or SELL.
                # NEVER revert to the draft BUY! Honor the model's HOLD/SELL decision.
                pass
            else:
                # Reassessment still proposed BUY. Check if material directional issues remain.
                has_material_buy_issue = any(
                    any(issue.startswith(p) for p in material_buy_issue_prefixes)
                    for issue in remaining
                )
                if has_material_buy_issue or len(repaired_actions) != 1:
                    # Tier 2A: The BUY thesis still relies on ungrounded directional claims.
                    # Fail closed to HOLD (never buy an ungrounded trade).
                    repaired = _render_pm_buy_reassessment(
                        PMBuyReassessment(
                            action=TraderAction.HOLD,
                            rationale=(
                                "The proposed BUY cannot be grounded: surviving evidence contains unresolved "
                                "directional issues and does not establish positive target expectancy."
                            ),
                            supporting_evidence=["Surviving trend metrics noted."],
                            contradicting_evidence=["Unresolved directional validation issues prevent entry."],
                            forecast_uncertainty=["Target-first resolution remains unverified."],
                        ),
                        state,
                    )
                else:
                    # Tier 2B: Reassessment chose BUY and has NO material directional issues
                    # (only minor/cosmetic formatting warnings). Preserve the BUY!
                    repaired += "\n\n**Validation Notice**:\n- " + "\n- ".join(remaining)
                    return repaired, [f"REPAIRED_{prefix}_GROUNDING", "REPAIRED_WITH_WARNING"]
        elif invalid_pm_buy_basis:
            repaired = draft
        repaired += "\n\n**Unresolved evidence issues** (validation, not a decision override):\n- " + "\n- ".join(remaining)
        return repaired, [f"INVALID_{prefix}_GROUNDING"]
    if invalid_pm_veto:
        return repaired, ["REPAIRED_INVALID_PM_VETO_TO_BUY"]
    if invalid_pm_buy_basis and _explicit_actions(repaired) != {"buy"}:
        return repaired, ["REPAIRED_INVALID_PM_BUY_BASIS"]
    return repaired, [f"REPAIRED_{prefix}_GROUNDING"]
