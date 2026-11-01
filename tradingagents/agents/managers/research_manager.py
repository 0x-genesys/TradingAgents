"""Research Manager: turns the bull/bear debate into a structured investment plan for the trader."""

from __future__ import annotations

from tradingagents.agents.schemas import ResearchPlan, render_research_plan
from tradingagents.agents.utils.grounding import repair_decision_grounding
from tradingagents.agents.utils.entry_decision import ENTRY_RATING_SCALE
from tradingagents.agents.utils.agent_utils import (
    apply_research_manager_policy,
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


def create_research_manager(llm):
    structured_llm = bind_structured(llm, ResearchPlan, "Research Manager")

    def research_manager_node(state) -> dict:
        instrument_context = build_instrument_context(
            state["company_of_interest"],
            lstm_context_available=bool(state.get("lstm_signal_context")),
        )
        history = state["investment_debate_state"].get("history", "")

        investment_debate_state = state["investment_debate_state"]

        ctx = state.get("trade_context_note", "")
        ctx_line = f"\n\n---\nIMPORTANT CONTEXT — Trade parameters: {ctx}\nEvaluate whether the debate supports reaching the fixed target before the fixed stop within the GIVEN trade horizon. Rate for this trade objective, not a generic long-term view." if ctx else ""
        lstm_ctx = state.get("lstm_context_note", "")
        lstm_line = f"\n\n---\n{lstm_ctx}" if lstm_ctx else ""

        rating_policy = ENTRY_RATING_SCALE if state.get("lstm_signal_context") else """
**Rating Scale** (use exactly one):
- **Buy**: Strong conviction in the bull thesis; recommend taking or growing the position
- **Overweight**: Constructive view; recommend gradually increasing exposure
- **Hold**: Balanced view; recommend maintaining the current position
- **Underweight**: Cautious view; recommend trimming exposure
- **Sell**: Strong conviction in the bear thesis; recommend exiting or avoiding the position

Use Hold as the default outcome when neither side proves a short-term edge. A bearish recommendation needs verified primary ticker-specific downside evidence that can matter within the trade window. A bullish recommendation needs either a verified positive catalyst or clearly aligned momentum. Do not use missing confirmation alone or broad macro caution as enough reason for Sell or Underweight.
"""

        prompt = f"""{ctx_line}{lstm_line}As the Research Manager and debate facilitator, your role is to critically evaluate this round of debate and deliver a clear, actionable investment plan for the trader. When LSTM evidence is supplied, explicitly evaluate whether current evidence supports or rejects its pullback-reversal thesis.

{instrument_context}

{rating_policy}

---

**Debate History:**
{history}""" + get_data_quality_instruction(state) + get_market_outlook_instruction(state) + get_language_instruction()

        investment_plan = invoke_structured_or_freetext(
            structured_llm,
            llm,
            prompt,
            render_research_plan,
            "Research Manager",
        )
        investment_plan, grounding_tags = repair_decision_grounding(
            investment_plan, state, prompt, structured_llm, llm,
            render_research_plan, "Research Manager",
        )
        investment_plan, output_tags = sanitize_agent_output(
            investment_plan, state
        )
        investment_plan, policy_tags = apply_research_manager_policy(
            investment_plan, state
        )
        tags = list(state.get("data_quality_tags") or [])
        tags.extend(output_tags)
        tags.extend(grounding_tags)
        tags.extend(policy_tags)

        new_investment_debate_state = {
            "judge_decision": investment_plan,
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": investment_plan,
            "count": investment_debate_state["count"],
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": investment_plan,
            "data_quality_tags": sorted(set(tags)),
        }

    return research_manager_node
