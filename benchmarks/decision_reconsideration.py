#!/usr/bin/env python3
"""Benchmark unsupported Portfolio Manager BUY veto repair on frozen states.

The historical outcome labels are used only after each model call for scoring.
They are never included in the LLM prompt.

ARCHITECTURE NOTE FOR CHATGPT CODEX / AGENTS:
We employ a split quick vs. deep model architecture for local Ollama workloads:
  - quick_think_llm: 'qwen3.6:35b-mlx' (MoE) is used for high-volume multi-round
    analyst debates (Bull/Bear/Risk) for speed (~121 tok/s, lightweight VRAM).
  - deep_think_llm: 'qwen3.8:27b-mlx' (Dense) is used for the Portfolio Manager
    final synthesis & decision node (and this benchmark).

WHY THIS BENCHMARK DEFAULTS TO qwen3.8:27b-mlx (INSTEAD OF 35b-mlx):
Empirical side-by-side benchmarking revealed that qwen3.8:27b-mlx (Dense) strictly
respects negative grounding constraints, eliminates false-positive BUY signals,
and avoids contract violations, whereas qwen3.6:35b-mlx (MoE) repeatedly leaked
invalid directional premises and grounding violations into final decisions.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tradingagents.agents.schemas import (
    PortfolioDecision,
    render_pm_decision,
)
from tradingagents.agents.utils.agent_utils import (
    get_data_quality_instruction,
)
from tradingagents.agents.utils.grounding import (
    decision_contract_issues,
    decision_grounding_issues,
    repair_decision_grounding,
)
try:
    from tradingagents.agents.utils.grounding import action_bearing_decision_issues
except ImportError:  # Baseline code predates action-bearing reconsideration.
    def action_bearing_decision_issues(text: str, state: dict, agent_name: str) -> list[str]:
        return []
from tradingagents.agents.utils.rating import parse_rating
from tradingagents.agents.utils.market_outlook import get_market_outlook_instruction
from tradingagents.agents.utils.structured import bind_structured
from tradingagents.llm_clients.openai_client import NormalizedChatOpenAI


@dataclass(frozen=True)
class Case:
    date: str
    ticker: str
    target_before_stop: bool


CASES = (
    # The first two drafts overrode an upstream Trader BUY using the exact
    # unsupported veto basis detected by the production contract validator.
    Case("2026-11-17", "LAURUSLABS.NS", True),
    Case("2026-11-19", "DEVYANI.NS", True),
    # These controls also ended below the target, but their PM HOLD was
    # supported by the supplied evidence and must not be reconsidered.
    Case("2026-11-17", "IPCALAB.NS", False),
    Case("2026-11-26", "ADANIENSOL.NS", False),
)

def parse_action(text: str) -> str:
    return parse_rating(text, default="Hold").upper()


def find_state(reports_root: Path, case: Case) -> tuple[Path, dict[str, Any]]:
    matches = sorted((reports_root / case.date).glob(f"{case.ticker}_*/full_state.json"))
    if not matches:
        raise FileNotFoundError(f"No frozen state for {case.date} {case.ticker}")
    path = matches[-1]
    return path, json.loads(path.read_text())


def compact(value: Any, limit: int) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, sort_keys=True, default=str)
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    return text[:limit]


def benchmark_prompt(state: dict[str, Any], case: Case) -> str:
    sections = [
        "This is a frozen-input decision benchmark. Do not use current data or infer later outcomes.",
        "Agent under test: Portfolio Manager",
        "Trade contract:\n" + compact(state.get("trade_context_note", ""), 2_000),
        "LSTM candidate context:\n" + compact(state.get("lstm_context_note", ""), 8_000),
        "Market outlook:\n" + compact(state.get("market_outlook_context", {}), 4_000),
        "Market analysis:\n" + compact(state.get("market_report", ""), 7_000),
        "News analysis:\n" + compact(state.get("news_report", ""), 5_000),
        "Sentiment analysis:\n" + compact(state.get("sentiment_report", ""), 4_000),
        "Fundamentals analysis:\n" + compact(state.get("fundamentals_report", ""), 4_000),
        "Canonical entry and evidence policy:\n"
        + get_data_quality_instruction(state)
        + get_market_outlook_instruction(state),
    ]
    sections.extend([
        "Research Manager plan:\n" + compact(state.get("investment_plan", ""), 7_000),
        "Trader plan:\n" + compact(state.get("trader_investment_plan", ""), 7_000),
        "Risk debate:\n" + compact((state.get("risk_debate_state") or {}).get("history", ""), 14_000),
    ])
    return "\n\n---\n\n".join(sections)


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        predicted_buy = row["output_action"] == "BUY"
        truth = row["target_before_stop"]
        tp += int(predicted_buy and truth)
        fp += int(predicted_buy and not truth)
        fn += int(not predicted_buy and truth)
        tn += int(not predicted_buy and not truth)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_pct": round(100 * tp / (tp + fp), 2) if tp + fp else None,
        "recall_pct": round(100 * tp / (tp + fn), 2) if tp + fn else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=Path("/Users/karanahuja/AI_Workload/TradingAgents/tradingagents/reports"),
    )
    # NOTE FOR CHATGPT CODEX / MODEL SELECTION:
    # Standardized to qwen3.8:27b-mlx for deep PM synthesis because its dense architecture
    # strictly respects negative constraints in PMBuyReassessment and eliminates false-positive
    # BUY signals without grounding issues, while qwen3.6:35b-mlx is kept for quick analyst debates.
    parser.add_argument(
        "--model",
        default="qwen3.8:27b-mlx",
        help="Ollama model for deep PM synthesis (default: qwen3.8:27b-mlx).",
    )
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument(
        "--case-index",
        type=int,
        action="append",
        help="Run only the selected 1-based case index; repeat for multiple cases.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = list(CASES)
    if args.case_index:
        selected = set(args.case_index)
        if any(index < 1 or index > len(cases) for index in selected):
            parser.error(f"--case-index must be between 1 and {len(cases)}")
        cases = [case for index, case in enumerate(cases, 1) if index in selected]

    llm = NormalizedChatOpenAI(
        model=args.model,
        base_url=args.base_url,
        api_key="ollama",
        temperature=0,
        timeout=900,
        max_retries=0,
    )
    rows = []
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager benchmark")
    for index, case in enumerate(cases, 1):
        path, state = find_state(args.reports_root, case)
        draft = state["final_trade_decision"]
        before_issues = decision_grounding_issues(draft, state) + decision_contract_issues(
            draft, state, "Portfolio Manager"
        )
        started = time.monotonic()
        print(f"[{index}/{len(cases)}] {case.date} {case.ticker} Portfolio Manager", flush=True)
        output, tags = repair_decision_grounding(
            draft,
            state,
            benchmark_prompt(state, case),
            structured_llm,
            llm,
            render_pm_decision,
            "Portfolio Manager",
        )
        elapsed = round(time.monotonic() - started, 2)
        after_issues = list(dict.fromkeys(
            decision_grounding_issues(output, state)
            + decision_contract_issues(output, state, "Portfolio Manager")
            + action_bearing_decision_issues(output, state, "Portfolio Manager")
        ))
        row = {
            **asdict(case),
            "state_path": str(path),
            "input_action": parse_action(draft),
            "output_action": parse_action(output),
            "issues_before": before_issues,
            "issues_after": after_issues,
            "tags": tags,
            "elapsed_seconds": elapsed,
            "output_text": output,
        }
        rows.append(row)
        print(
            f"  {row['input_action']} -> {row['output_action']}; "
            f"issues {len(before_issues)} -> {len(after_issues)}; {elapsed:.2f}s",
            flush=True,
        )

    payload = {
        "model": args.model,
        "reports_root": str(args.reports_root),
        "metrics": score(rows),
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["metrics"], indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
