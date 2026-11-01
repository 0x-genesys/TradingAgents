from tradingagents.agents.utils.agent_utils import (
    get_data_quality_instruction,
    get_language_instruction,
    sanitize_agent_output,
)
from tradingagents.agents.utils.market_outlook import get_market_outlook_instruction


def create_bull_researcher(llm):
    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

        current_response = investment_debate_state.get("current_response", "")
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        asset_type = state.get("asset_type", "stock")
        target_label = "stock" if asset_type == "stock" else "asset"
        fundamentals_label = (
            "Company fundamentals report"
            if asset_type == "stock"
            else "Asset fundamentals report (may be unavailable for crypto)"
        )

        ctx = state.get("trade_context_note", "")
        ctx_line = f"\n\n---\nIMPORTANT CONTEXT — Trade parameters: {ctx}\nFrame your bull argument for THIS specific trade horizon. Assess whether evidence supports reaching the fixed target before the fixed stop. Treat supplied LSTM evidence as meaningful quantitative evidence, not a prescribed action. Emphasis: short-term momentum catalyst, not multi-year growth story." if ctx else ""
        lstm_ctx = state.get("lstm_context_note", "")
        lstm_line = f"\n\n---\n{lstm_ctx}" if lstm_ctx else ""

        prompt = f"""{ctx_line}{lstm_line}You are a Bull Analyst advocating for investing in the {target_label}. Your task is to build a strong, evidence-based case for this short-term trade, emphasizing verified positive catalysts and aligned momentum. When LSTM evidence is supplied, evaluate whether current evidence supports its pullback-reversal thesis; do not assume short-term weakness alone invalidates it. Do not rely on generic mean reversion, vague optimism, or missing-source speculation. Leverage the provided research and data to address concerns and counter bearish arguments effectively.

Key points to focus on:
- Growth Potential: Highlight the company's market opportunities, revenue projections, and scalability.
- Competitive Advantages: Emphasize factors like unique products, strong branding, or dominant market positioning.
- Positive Indicators: Use verified company-specific catalysts, favorable short-term technical alignment, and recent positive news as evidence.
- Bear Counterpoints: Critically analyze the bear argument with specific data and sound reasoning, addressing concerns thoroughly and showing why the bull perspective holds stronger merit.
- Engagement: Present your argument in a conversational style, engaging directly with the bear analyst's points and debating effectively rather than just listing data.

Resources available:
Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
{fundamentals_label}: {fundamentals_report}
Conversation history of the debate: {history}
Last bear argument: {current_response}
Use this information to deliver a compelling bull argument, refute the bear's concerns, and engage in a dynamic debate that demonstrates the strengths of the bull position.
""" + get_data_quality_instruction(state) + get_market_outlook_instruction(state) + get_language_instruction()

        response = llm.invoke(prompt)

        response_text, output_tags = sanitize_agent_output(
            str(response.content), state
        )
        argument = f"Bull Analyst: {response_text}"
        tags = list(state.get("data_quality_tags") or [])
        tags.extend(output_tags)

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "data_quality_tags": sorted(set(tags)),
        }

    return bull_node
