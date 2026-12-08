"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call.  The result is rendered
back to markdown for storage in ``final_trade_decision`` so memory log,
CLI display, and saved reports continue to consume the same shape they do
today.  When a provider does not expose structured output, the agent falls
back gracefully to free-text generation.
"""

from __future__ import annotations

import re

from tradingagents.agents.schemas import PMBuyReassessment, PortfolioDecision, render_pm_decision
from tradingagents.agents.utils.grounding import decision_grounding_issues, repair_decision_grounding, flag_incomplete_decision
from tradingagents.agents.utils.entry_decision import ENTRY_RATING_SCALE
from tradingagents.agents.utils.agent_utils import (
    apply_portfolio_manager_policy,
    build_instrument_context,
    get_data_quality_instruction,
    get_language_instruction,
    sanitize_agent_output,
)
from tradingagents.agents.utils.structured import (
    bind_structured,
    invoke_structured_or_freetext,
)
from tradingagents.agents.utils.market_outlook import get_market_outlook_instruction


_REGIME_ASSESSMENT = re.compile(
    r"^\s*\*{0,2}Regime Fit Assessment\*{0,2}:\s*(SUPPORTIVE|ADVERSE|MIXED|UNKNOWN)[ \t]*$",
    re.I | re.M,
)
_REGIME_REASON = re.compile(
    r"^\s*\*{0,2}Regime Fit Reason\*{0,2}:[ \t]*(\S[^\n]*)$",
    re.I | re.M,
)
_REGIME_LINE = re.compile(
    r"^\s*\*{0,2}Regime Fit (?:Assessment|Reason)\*{0,2}:[^\n]*(?:\n|$)",
    re.I | re.M,
)


def _complete_regime_fit(decision: str, state: dict, llm) -> tuple[str, list[str]]:
    if not state.get("market_outlook_context"):
        return decision, []
    if _REGIME_ASSESSMENT.search(decision) and _REGIME_REASON.search(decision):
        return decision, []
    prompt = (
        "Complete only the two missing market-regime fit fields for the Portfolio "
        "Manager decision below. Return exactly two Markdown lines: "
        "**Regime Fit Assessment**: SUPPORTIVE, ADVERSE, MIXED, or UNKNOWN; "
        "**Regime Fit Reason**: a brief evidence-based explanation. "
        "Assess whether the advisory market outlook supports this ticker's entry, "
        "not just the market's direction. Do not make a new action or change the "
        "existing rating. If the evidence is insufficient, choose UNKNOWN.\n"
        + get_market_outlook_instruction(state)
        + "\n\nExisting decision:\n" + decision
    )
    try:
        supplement = llm.invoke(prompt).content
    except Exception:
        return decision, ["MISSING_REGIME_FIT"]
    supplement, tags = sanitize_agent_output(supplement, state)
    assessment = _REGIME_ASSESSMENT.search(supplement)
    reason = _REGIME_REASON.search(supplement)
    if not assessment or not reason or decision_grounding_issues(supplement, state):
        return decision, tags + ["MISSING_REGIME_FIT"]
    preserved = _REGIME_LINE.sub("", decision).rstrip()
    completed = (
        preserved + "\n\n**Regime Fit Assessment**: " + assessment.group(1).upper()
        + "\n**Regime Fit Reason**: " + reason.group(1).strip()
    )
    return completed, tags


def create_portfolio_manager(llm):
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager")
    buy_reassessment_llm = bind_structured(
        llm, PMBuyReassessment, "Portfolio Manager BUY reassessment"
    )

    def portfolio_manager_node(state) -> dict:
        instrument_context = build_instrument_context(
            state["company_of_interest"],
            lstm_context_available=bool(state.get("lstm_signal_context")),
        )

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]

        past_context = state.get("past_context", "")
        lessons_line = (
            f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
            if past_context
            else ""
        )

        ctx = state.get("trade_context_note", "")
        ctx_line = f"\n\n---\nIMPORTANT CONTEXT — Trade parameters: {ctx}\nRate this as a SHORT-TERM trade, not a long-term investment. Valuation multiples (P/E, EV/EBITDA) are largely irrelevant for this duration. The decision objective is to reach the fixed target before the fixed stop within the given horizon; do not invent replacement levels." if ctx else ""
        lstm_ctx = state.get("lstm_context_note", "")
        lstm_line = f"\n\n---\n{lstm_ctx}" if lstm_ctx else ""
        outlook_policy = (
            " Treat the shared Market Outlook repeated in risk arguments as one "
            "market-level source, not independent corroboration. Reconcile it "
            "with ticker evidence; it does not override the target-before-stop test."
            if state.get("market_outlook_context") else ""
        )

        rating_policy = ENTRY_RATING_SCALE if state.get("lstm_signal_context") else """
**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit position or avoid entry

Be decisive and ground every conclusion in specific evidence from the analysts. Use Hold as the default when the setup lacks a proven short-term edge. A Buy or Overweight rating needs either a verified positive catalyst or clearly aligned momentum. A Sell or Underweight rating needs verified primary ticker-specific downside evidence that can matter within the stated trade window. Missing confirmation alone or broad macro caution are not enough for a bearish rating.
"""

        prompt = f"""{ctx_line}{lstm_line}As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision. When LSTM evidence is supplied, answer whether the pullback reversal is supported, whether established momentum remains intact, and whether the fixed target can occur before the stop within the horizon. Fill every LSTM thesis field. The final rating remains your independent decision.

{instrument_context}

{rating_policy}

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{lessons_line}
**Risk Analysts Debate History:**
{history}

---

Ground every conclusion in specific evidence from the analysts.{outlook_policy}{get_data_quality_instruction(state)}{get_market_outlook_instruction(state)}{get_language_instruction()}"""
        if state.get("market_outlook_context"):
            prompt += (
                "\n\nIn your final answer, include both **Regime Fit Assessment**: "
                "SUPPORTIVE, ADVERSE, MIXED, or UNKNOWN and **Regime Fit Reason**: "
                "a brief explanation of how the outlook fits this ticker's entry. "
                "These fields are required even when using free-text output."
            )
        if state.get("lstm_signal_context"):
            prompt += (
                "\nBefore selecting an action, verify that the claimed pullback setup exists "
                "in dated observations. Near-high consolidation (5d return > -1.0% near highs) "
                "is not automatically a pullback or healthy digestion, whereas a real 5-day "
                "retracement (<= -1.0%) inside a strong 20-day uptrend (>= +7%) with positive "
                "MACD histogram (> 0), RSI14 >= 52, and non-distribution volume (<= 1.7x 20d avg) "
                "is valid dated BUY evidence even with negative single-day close_strength. "
                "Give zero directional weight to target/stop distance, "
                "score/rank, moving-average membership and unsupported volume interpretations. "
                "For BUY, cite either that intact positive-momentum pullback evidence or a current "
                "stabilization/turning observation or dated path catalyst. Do not require volume expansion, "
                "a green close, positive close_strength, EMA10 reclaim, or a completed "
                "reversal when improving or intact positive momentum supports an early entry. "
                "If both Research Manager and Trader propose BUY with MACD histogram > -1.0 and "
                "volume <= 1.2x (above intact SMA20/SMA50), do not veto to HOLD solely for lacking "
                "a turning candle or volume expansion; reserve HOLD vetoes for concrete adverse risks "
                "(e.g., volume >= 1.3x paired with negative MACD histogram, session-low close "
                "weakness close_strength <= -0.5, or RSI14 < 52; MACD histogram <= -1.0 with "
                "negative drift; broken SMA20/SMA50; or verified adverse catalysts). "
                "\nWhen a risk debate is supplied, include **Risk Reconciliation** for "
                "BUY, HOLD and SELL alike. Identify its strongest material opposing dated "
                "evidence and explain why it is outweighed or decisive. Expected pullback, "
                "SMA200 membership or a nearer target alone is insufficient. Separate "
                "observations from hypotheses. If no material opposition exists, explain "
                "why without inventing evidence. No debator has an automatic veto. "
                "\nIf the Trader proposes BUY and you choose HOLD or SELL, include "
                "**Trader Disagreement Reason**: the precise dated fact or different "
                "weighting that outweighs the Trader's strongest supporting case. "
                "Before deciding, remove unsupported claims from the veto case. What "
                "dated observation still outweighs the Trader's evidence, and why? "
                "If none does, acknowledge forecast uncertainty rather than inventing "
                "downside proof. Low volume is not observed bid depth, and missing "
                "order-flow confirmation is not adverse evidence. For news distinguish "
                "event date from publication date; for a proposed confirmation price "
                "state how much upside to the original target would remain. "
                "New data is not required; independent disagreement remains allowed. "
                "Repeated caution is not independent corroboration. For macro claims, "
                "identify the dated event/source and explain the ticker or sector "
                "transmission as a hypothesis, separate from measured price/breadth. "
                "No verified transmission means uncertainty, not automatic bearish evidence."
            )

        final_trade_decision = invoke_structured_or_freetext(
            structured_llm,
            llm,
            prompt,
            render_pm_decision,
            "Portfolio Manager",
        )

        tags = list(state.get("data_quality_tags") or [])
        final_trade_decision, grounding_tags = repair_decision_grounding(
            final_trade_decision, state, prompt, structured_llm, llm,
            render_pm_decision, "Portfolio Manager", buy_reassessment_llm,
        )
        tags.extend(grounding_tags)
        final_trade_decision, output_tags = sanitize_agent_output(final_trade_decision, state)
        tags.extend(output_tags)

        final_trade_decision, policy_tags = apply_portfolio_manager_policy(
            final_trade_decision, state
        )
        tags.extend(policy_tags)

        final_trade_decision, regime_tags = _complete_regime_fit(final_trade_decision, state, llm)
        tags.extend(regime_tags)
        final_trade_decision, contract_tags = flag_incomplete_decision(final_trade_decision, state, "Portfolio Manager")
        tags.extend(contract_tags)

        new_risk_debate_state = {
            "judge_decision": final_trade_decision,
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "data_quality_tags": sorted(set(tags)),
        }

    return portfolio_manager_node
