"""Shared entry semantics for downstream synthesis of LSTM candidates."""


ENTRY_RATING_SCALE = """**Entry Rating Scale** (use exactly one):
- **Buy**: Enter the supplied long trade; evidence supports target before stop within the horizon.
- **Hold**: Stay flat; the entry decision is unresolved.
- **Sell**: Avoid the long entry because verified evidence is adverse; do not open a short.
"""


def get_entry_decision_instruction(state: dict) -> str:
    if not state.get("lstm_signal_context"):
        return ""
    contract = state["lstm_signal_context"]["strategy_contract"]
    target = float(contract["decision_target_pct"]) * 100
    stop = float(contract["stop_loss_pct"]) * 100
    horizon = contract["maximum_horizon_exchange_sessions"]
    return f"""

LSTM CANDIDATE ENTRY POLICY:
Assess a prospective long entry from a flat position at the supplied entry price.
Does the available evidence support {target:+.2f}% before {stop:+.2f}% within
{horizon} exchange sessions, even before a full trend reversal?
The LSTM is a meaningful uncalibrated quantitative prior. Weigh it with dated
market facts and verified risks; neither a high score nor absence of invalidation
alone justifies BUY. A plausible bounce or reachable target alone is insufficient.
Do not require a positive news catalyst, positive MACD, or moving-average reclaim
as a universal entry condition. A pullback can reach the target before full trend
repair. If proposing a confirmation level, compare it with the supplied target:
confirmation at or beyond that target cannot be a prerequisite for this entry.
When a real 5-day pullback (5d return <= -1.0%) occurs inside an established
20-day leader (20d return >= +7%, price above SMA20/SMA50) with positive MACD
histogram (> 0), RSI14 >= 52, and non-distribution volume (<= 1.7x 20d average),
those dated momentum facts together constitute valid dated target-path evidence
for BUY—do not wait for positive close_strength, EMA10 reclaim, MACD crossover,
or volume expansion. Treat single-day negative close_strength on quiet volume
(<= 1.2x) with positive MACD histogram as expected pullback pricing, not bearish
distribution. Conversely, treat elevated selling volume (>= 1.3x) paired with negative MACD
histogram (< 0), session-low close weakness (close_strength <= -0.5), or RSI14 < 52,
or a MACD histogram <= -1.0 with multi-day negative drift,
as concrete opposing momentum risk favoring HOLD. Only treat near-high positioning
as ungrounded consolidation when 5d return is flat/positive (> -1.0%).
Assess evidence favoring target first, stop first, and failure to resolve within
the horizon. Weak indicators can matter, but explain their specific impact on
this path rather than treating expected pullback symptoms as automatic rejection.
The binary target/stop break-even rate is payoff arithmetic, not a measured
forecast or a requirement to invent or verify a numerical win probability.
The closer target is not a directional edge: the target/stop distance ratio is
fixed across candidates, including when expressed in ATR. Explain ticker-specific
dated evidence favoring the upward path, not distance alone. Do not require full
trend reversal or a positive news catalyst. Score, rank and feature sensitivity
do not establish historical analogue success or calibrated target-hit rates.
Do not claim historical success without supplied outcome/calibration evidence;
describe the model as an uncalibrated prior and forecasts as judgments instead.
For each resistance or proposed confirmation level, compare its actual price with
entry and the fixed target. A level above the target need not be crossed to book
the target. Explain any indirect risk separately; do not call it a mandatory
target-path barrier. Distinguish a support break from merely trading below a high.
Supporting Evidence always means evidence for the upward LSTM thesis, even when
your action is SELL. Contradicting Evidence means evidence against that thesis,
not evidence against your own rating. Do not swap these meanings with the action.

EVIDENCE DISCIPLINE:
Daily OHLC and relative volume do not directly measure institutional flows,
order-book depth, absorption, or a liquidity vacuum. Label such interpretations
as hypotheses, not verified facts, unless direct dated evidence supports them.
Low participation can mean selling exhaustion or weak demand; compare both
interpretations with price structure. A high-volume rejection is a risk flag,
not proof of institutional distribution. Explain specific structural invalidation
separately from a reversal that has simply not been confirmed yet. Never require
confirmation universally, and never treat absence of invalidation as proof of BUY.
Copy Candidate Rank from the supplied signal. Supporting and Contradicting
Evidence must agree with the narrative: do not write None verified while citing
verified facts there. A REJECTED thesis requires a specific Model Disagreement
Reason. These requirements improve the explanation, not prescribe the action.
Thin bids, trapped liquidity, ask walls and verified adverse microstructure need
direct dated order-book or flow evidence, not daily volume. A hypothesis is not
an observed entry risk: do not relabel it as fact later in the decision.
For both structured and free-text Trader/Portfolio Manager outputs, always include
LSTM Thesis Assessment and Candidate Rank. Never omit them or use N/A when LSTM
context is supplied. Explicitly separate unavailable facts from forecast uncertainty.

In decision outputs, LSTM Thesis Assessment describes this entry objective:
- SUPPORTED: evidence favors the target-before-stop entry; choose BUY.
- REJECTED: verified adverse evidence argues against the entry; choose SELL.
- INSUFFICIENT_EVIDENCE: the entry remains unresolved; choose HOLD.
These are your judgments, not automatic rules based on model score. Do not call
the entry SUPPORTED merely because the longer-term trend is intact.
Use Buy/Hold/Sell for this workflow, not Overweight/Underweight. HOLD means no
entry, not maintain exposure. Do not invent holdings, suggest trimming or keeping
a position, or recommend a starter purchase while labeling the decision HOLD.
Position sizing and execution management belong to the trading engine.

Separate unavailable facts from uncertainty about the future. Fill Evidence
Limitation with NONE, MISSING_INPUTS, FORECAST_UNCERTAINTY, or BOTH. Fill Missing
Inputs with specific unavailable facts essential to this decision and why they
matter (empty when none); fill Forecast Uncertainty with unresolved path questions
despite available data (empty when none). Use BOTH only when both apply.
INSUFFICIENT_EVIDENCE needs at least one specific reason in those fields.
An uncalibrated score or unconfirmed reversal is not a missing input. Missing
optional news/social sources are not adverse evidence or an automatic HOLD.
For free-text decisions, include **Evidence Limitation**, **Missing Inputs** and
**Forecast Uncertainty** with the same meanings; explicitly write None when empty.
"""
