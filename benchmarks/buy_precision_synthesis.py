#!/usr/bin/env python3
"""Benchmark PM BUY precision on frozen historical states with local Ollama.

Outcome labels are used only after each Portfolio Manager call for scoring.
They are never added to the state or model prompt.

ARCHITECTURE NOTE FOR CHATGPT CODEX / AGENTS:
We employ a split quick vs. deep model architecture for local Ollama workloads:
  - quick_think_llm: 'qwen3.6:35b-mlx' (MoE) is used for high-volume multi-round
    analyst debates (Bull/Bear/Risk) for speed (~121 tok/s, lightweight VRAM).
  - deep_think_llm: 'qwen3.8:27b-mlx' (Dense) is used for the Portfolio Manager
    final synthesis & decision node (and this benchmark).

WHY THIS BENCHMARK DEFAULTS TO qwen3.8:27b-mlx (INSTEAD OF 35b-mlx):
Empirical side-by-side benchmarking on historical hard false positives (e.g.
WIPRO.NS 2026-11-12) revealed that qwen3.6:35b-mlx (MoE) repeatedly failed to
eliminate prohibited directional premises and leaked invalid claims (retaining
an FP BUY with 3 active grounding/contract violations).
In contrast, qwen3.8:27b-mlx (Dense) strictly adhered to negative grounding
constraints, removed the flagged score/distance premises, and cleanly downgraded
BUY -> HOLD with ZERO contract or grounding violations (REPAIRED_INVALID_PM_BUY_BASIS).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.utils.grounding import (
    decision_contract_issues,
    decision_grounding_issues,
)
from tradingagents.agents.utils.rating import parse_rating
from tradingagents.llm_clients.openai_client import NormalizedChatOpenAI


@dataclass(frozen=True)
class Case:
    date: str
    ticker: str
    cohort: str
    target_before_stop: bool | None


CASES = (
    Case("2026-11-12", "WIPRO.NS", "hard_fp", False),
    Case("2026-11-12", "PERSISTENT.NS", "tp_control", True),
    Case("2026-11-12", "IPCALAB.NS", "hard_fp", False),
    Case("2026-11-18", "IPCALAB.NS", "tp_control", True),
    Case("2026-11-17", "SONACOMS.NS", "hard_fp", False),
    Case("2026-11-17", "ADANIENT.NS", "tp_control", True),
    Case("2026-11-13", "METROPOLIS.NS", "near_miss", None),
    Case("2026-11-13", "TORNTPHARM.NS", "near_miss", None),
)


def find_state(reports_root: Path, case: Case) -> tuple[Path, dict[str, Any]]:
    matches = sorted((reports_root / case.date).glob(f"{case.ticker}_*/full_state.json"))
    if not matches:
        raise FileNotFoundError(f"No frozen state for {case.date} {case.ticker}")
    path = matches[-1]
    return path, json.loads(path.read_text())


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row["target_before_stop"] is not None]
    tp = fp = fn = tn = 0
    for row in scored:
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
        "hard_fp_blocked": sum(
            row["cohort"] == "hard_fp" and row["output_action"] != "BUY"
            for row in rows
        ),
        "tp_controls_retained": sum(
            row["cohort"] == "tp_control" and row["output_action"] == "BUY"
            for row in rows
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=Path(
            "/Users/karanahuja/AI_Workload/TradingAgents/tradingagents/reports"
        ),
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
    return parser


def main() -> int:
    parser = build_parser()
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
    portfolio_manager = create_portfolio_manager(llm)
    rows = []
    for index, case in enumerate(cases, 1):
        path, frozen_state = find_state(args.reports_root, case)
        state = copy.deepcopy(frozen_state)
        state.pop("final_trade_decision", None)
        original_action = parse_rating(
            frozen_state.get("final_trade_decision", ""), default="Hold"
        ).upper()
        print(
            f"[{index}/{len(cases)}] {case.date} {case.ticker} {case.cohort}",
            flush=True,
        )
        started = time.monotonic()
        result = portfolio_manager(state)
        elapsed = round(time.monotonic() - started, 2)
        output = result["final_trade_decision"]
        issues = list(
            dict.fromkeys(
                decision_grounding_issues(output, state)
                + decision_contract_issues(output, state, "Portfolio Manager")
            )
        )
        row = {
            **asdict(case),
            "state_path": str(path),
            "original_action": original_action,
            "output_action": parse_rating(output, default="Hold").upper(),
            "issues": issues,
            "tags": result.get("data_quality_tags", []),
            "elapsed_seconds": elapsed,
            "output_text": output,
        }
        rows.append(row)
        print(
            f"  {original_action} -> {row['output_action']}; "
            f"issues={len(issues)}; {elapsed:.2f}s",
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
