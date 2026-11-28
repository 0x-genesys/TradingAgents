"""One dated, advisory market outlook shared by all ticker analyses in a run."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from tradingagents.agents.utils.market_regime_context import (
    render_market_regime_context,
    validate_market_regime_context,
)


class MarketOutlookDecision(BaseModel):
    stance: Literal["ADVERSE", "MIXED", "SUPPORTIVE", "UNKNOWN"]
    summary: str = Field(min_length=1)
    supporting_evidence: list[str]
    opposing_evidence: list[str]
    uncertainties: list[str]


def validate_market_outlook(outlook: dict, run_date: str, lstm_data_date: str | None = None) -> list[str]:
    if not isinstance(outlook, dict):
        return ["market outlook must be an object"]
    errors = []
    if type(outlook.get("schema_version")) is not int or outlook.get("schema_version") != 1 or outlook.get("run_date") != run_date:
        errors.append("market outlook schema or run date mismatch")
    if outlook.get("horizon_exchange_sessions") != 3:
        errors.append("market outlook horizon must be three exchange sessions")
    snapshot = outlook.get("market_regime_context")
    validation = validate_market_regime_context(snapshot, run_date, lstm_data_date)
    if validation["errors"]:
        errors.extend(validation["errors"])
    elif validation["status"] == "UNAVAILABLE" and outlook.get("stance") != "UNKNOWN":
        errors.append("unavailable market source cannot support a directional outlook")
    if not isinstance(snapshot, dict) or outlook.get("data_date") != snapshot.get("data_date"):
        errors.append("market outlook data date differs from source snapshot")
    try:
        decision = MarketOutlookDecision.model_validate(outlook)
        if decision.stance != "UNKNOWN" and (not decision.supporting_evidence or not decision.opposing_evidence):
            errors.append("directional outlook requires supporting and opposing evidence")
        if decision.stance != "UNKNOWN" and not decision.uncertainties:
            errors.append("directional outlook must state forecast uncertainty")
        json.dumps(outlook, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"invalid market outlook fields: {exc}")
    if outlook.get("news_status") not in ("OK", "UNAVAILABLE"):
        errors.append("market news status must be OK or UNAVAILABLE")
    if not isinstance(outlook.get("news_text"), str):
        errors.append("market news text must be a string")
    if outlook.get("news_status") == "UNAVAILABLE":
        directional_claims = " ".join(str(outlook.get(key, "")) for key in ("summary", "supporting_evidence"))
        opposing_claims = str(outlook.get("opposing_evidence", ""))
        missing_news_claim = r"\b(?:absence|lack|no|vacuum)\s+(?:of\s+)?(?:[\w-]+\s+){0,4}(?:news|headlines|catalysts?)\b"
        if (re.search(r"\b(?:news|headlines?|catalysts?)\b", directional_claims, re.I)
                or re.search(missing_news_claim, opposing_claims, re.I)):
            errors.append("unavailable news cannot support a directional market claim")
    try:
        if date.fromisoformat(str(outlook.get("data_date"))) >= date.fromisoformat(run_date):
            errors.append("market outlook contains future or same-day price data")
    except ValueError:
        errors.append("market outlook data date is invalid")
    return errors


def _unknown(snapshot: dict, run_date: str, reason: str, news_text: str) -> dict:
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    return {
        "schema_version": 1, "run_date": run_date,
        "data_date": snapshot.get("data_date", ""),
        "horizon_exchange_sessions": 3, "stance": "UNKNOWN",
        "summary": "The near-term market direction could not be assessed from validated evidence.",
        "supporting_evidence": [], "opposing_evidence": [],
        "uncertainties": [reason],
        "news_status": "OK" if news_text else "UNAVAILABLE",
        "news_text": news_text,
        "market_regime_context": snapshot,
    }


def assess_market_outlook(snapshot: dict, run_date: str, llm, *, news_text: str = "") -> dict:
    """Assess once, with at most one correction; unresolved output is UNKNOWN."""
    news_text = (news_text or "")[:6000]
    validation = validate_market_regime_context(snapshot, run_date)
    if validation["status"] == "UNAVAILABLE":
        return _unknown(snapshot, run_date, "Market source snapshot unavailable or invalid.", news_text)
    prompt = (
        "You are an independent India equity Market Outlook analyst. Assess the NEXT 2-3 "
        "exchange sessions, not the last 20 days. This is an advisory market-level "
        "assessment, not a ticker decision or automatic BUY veto. Separate observed "
        "market weakness from a forecast of continuing weakness. Consider rebound "
        "evidence and explicitly state the strongest counterargument. An ADVERSE stance "
        "requires evidence of near-term continuation risk, not merely low SMA breadth. "
        "If the future direction is unresolved, use MIXED or UNKNOWN. Missing news "
        "unavailable is not bearish evidence. If news is unavailable, never assert "
        "that there are no headlines or catalysts; mark that gap as uncertainty. "
        "Never claim a calibrated probability. "
        "Use only the dated facts and news below; do not invent an index move, headline, "
        "catalyst, or future observation.\n\n"
        + render_market_regime_context(snapshot, validation)
        + "\n\nMarket news (optional, may be unavailable):\n"
        + (news_text if news_text else "UNAVAILABLE - not directional evidence")
    )
    for attempt in range(2):
        try:
            decision = llm.with_structured_output(MarketOutlookDecision).invoke(prompt)
            decision = MarketOutlookDecision.model_validate(decision)
        except ValidationError:
            if attempt == 0:
                prompt += "\n\nThe previous structured response was invalid. Return all required fields with evidence from the supplied facts only."
                continue
            return _unknown(snapshot, run_date, "Market Outlook model unavailable: ValidationError", news_text)
        except Exception as exc:
            return _unknown(snapshot, run_date, f"Market Outlook model unavailable: {type(exc).__name__}", news_text)
        result = {
            "schema_version": 1, "run_date": run_date,
            "data_date": snapshot["data_date"], "horizon_exchange_sessions": 3,
            **decision.model_dump(),
            "news_status": "OK" if news_text else "UNAVAILABLE",
            "news_text": news_text,
            "market_regime_context": snapshot,
        }
        from tradingagents.agents.utils.grounding import find_regime_evidence_issues

        claim_text = "\n".join([result["summary"], *result["supporting_evidence"], *result["opposing_evidence"]])
        metric_issues = find_regime_evidence_issues(claim_text, {
            "market_regime_context": snapshot, "market_regime_validation": validation,
        })
        errors = validate_market_outlook(result, run_date)
        if not metric_issues and not errors:
            return result
        if attempt == 1:
            reason = "Generated outlook conflicts with dated market metrics." if metric_issues else "Generated outlook failed validation."
            return _unknown(snapshot, run_date, reason, news_text)
        prompt += (
            "\n\nYour previous assessment failed evidence validation. Correct it using only "
            "the supplied dated source. Missing news is uncertainty, never evidence "
            "that catalysts are absent. You may change stance if warranted. Errors: "
            + "; ".join(metric_issues + errors)
            + "\nPrevious response: " + json.dumps(decision.model_dump(), ensure_ascii=False)
        )
    return _unknown(snapshot, run_date, "Market Outlook could not be validated.", news_text)


def get_market_outlook_instruction(state: dict) -> str:
    outlook = state.get("market_outlook_context")
    if not outlook:
        return ""
    errors = state.get("market_outlook_validation") or []
    if errors or not isinstance(outlook, dict) or outlook.get("stance") == "UNKNOWN":
        return (
            "\n\nMARKET OUTLOOK: UNKNOWN. The market-level 2-3 session outlook is unavailable "
            "or uncertain; this is not bearish evidence and must not affect the action."
        )
    evidence = "; ".join(outlook["supporting_evidence"][:3]) or "none supplied"
    counter = "; ".join(outlook["opposing_evidence"][:3]) or "none supplied"
    uncertainty = "; ".join(outlook["uncertainties"][:3]) or "none supplied"
    return (
        f"\n\nMARKET OUTLOOK (as of {outlook['data_date']}; next 2-3 exchange sessions): "
        f"{outlook['stance']}. {outlook['summary']} "
        f"Evidence: {evidence}. Counterevidence: {counter}. "
        f"Uncertainty: {uncertainty}. Market news: {outlook['news_status']}; "
        "missing news is not directional evidence. "
        "This is an advisory, uncertain market-level view, not an automatic HOLD "
        "or a ticker BUY/SELL instruction. If ADVERSE, test whether this ticker's "
        "verified setup can reach its target despite market risk. If MIXED or "
        "SUPPORTIVE, do not add a market-wide objection without independent evidence. "
        "The ticker's target-before-stop evidence controls the final decision. "
        "When using macro news as a ticker risk, name the dated event/source and "
        "explain the ticker or sector transmission as a hypothesis, separate from "
        "measured price/breadth. Do not invent missing source details. An unsupported "
        "transmission is uncertainty, not established bearish evidence."
    )
