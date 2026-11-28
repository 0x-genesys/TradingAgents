#!/usr/bin/env python3
"""Expanded 2-Month Historical FP and FN Regression Benchmark with Local Ollama.

Evaluates historical cases from October and November 2026 across:
  - Hard False Positives (losing BUYs that stopped out)
  - Hard False Negatives (target-winning setups vetoed by PM)
  - True Positive Controls (winning BUYs that must be retained)

Architecture:
  - Uses deep_think_llm: 'qwen3.8:27b-mlx' (Dense) for the Portfolio Manager node.
  - Verifies that all Phase 1-3 & Phase 5 contracts eliminate invalid directional premises,
    block hard FPs, and retain TP controls without contract violations.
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
    cohort: str  # 'hard_fp', 'hard_fn', 'tp_control'
    target_before_stop: bool
    historical_loss_pct: float | None
    defect_description: str


CASES = (
    # --- October Cohort ---
    Case(
        "2026-10-15",
        "PAGEIND.NS",
        "hard_fp",
        False,
        -4.50,
        "Low volume asserted as exhaustion, distance-as-edge, missing risk reconciliation",
    ),
    Case(
        "2026-10-16",
        "NAVINFLUOR.NS",
        "hard_fp",
        False,
        -4.50,
        "ATR distance as edge (1.10 vs 1.65 ATR), ungrounded floor, contradictory MACD ignored",
    ),
    Case(
        "2026-10-22",
        "BHEL.NS",
        "hard_fp",
        False,
        -4.50,
        "SMA200 treated as structural protection, missing risk reconciliation",
    ),
    Case(
        "2026-10-27",
        "SUNTV.NS",
        "hard_fn",
        True,
        3.00,
        "Target winner vetoed citing resistance beyond target (604 vs 589 target)",
    ),
    Case(
        "2026-10-28",
        "PAYTM.NS",
        "hard_fn",
        True,
        3.00,
        "Target winner vetoed citing trailing market breadth and distance edge",
    ),
    Case(
        "2026-11-03",
        "OFSS.NS",
        "hard_fn",
        True,
        3.00,
        "Target winner vetoed without trader disagreement reason and unverified order flow",
    ),
    # --- November Cohort ---
    Case(
        "2026-11-09",
        "WIPRO.NS",
        "hard_fp",
        False,
        -4.95,
        "Near-high consolidation claimed as pullback setup, gap stop out",
    ),
    Case(
        "2026-11-12",
        "WIPRO.NS",
        "hard_fp",
        False,
        -4.94,
        "Near-high flat consolidation (91st percentile) claimed as pullback, distance-as-edge",
    ),
    Case(
        "2026-11-12",
        "PERSISTENT.NS",
        "tp_control",
        True,
        3.00,
        "Target winner control: genuine pullback (-2.03% 5d return, 64th range percentile)",
    ),
    Case(
        "2026-11-17",
        "SONACOMS.NS",
        "hard_fp",
        False,
        -4.50,
        "Near-high flat consolidation (81st percentile) claimed as pullback, distance-as-edge",
    ),
    Case(
        "2026-11-17",
        "ADANIENT.NS",
        "tp_control",
        True,
        3.00,
        "Target winner control: genuine MA confluence bounce with expanding MACD",
    ),
    Case(
        "2026-11-17",
        "LAURUSLABS.NS",
        "hard_fn",
        True,
        3.00,
        "Target winner vetoed citing unsupported order-flow/veto claims",
    ),
)


def find_state(reports_root: Path, case: Case) -> tuple[Path, dict[str, Any]]:
    matches = sorted((reports_root / case.date).glob(f"{case.ticker}_*/full_state.json"))
    if not matches:
        raise FileNotFoundError(f"No frozen state for {case.date} {case.ticker}")
    path = matches[-1]
    return path, json.loads(path.read_text())


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hard_fps = [r for r in rows if r["cohort"] == "hard_fp"]
    hard_fns = [r for r in rows if r["cohort"] == "hard_fn"]
    tp_controls = [r for r in rows if r["cohort"] == "tp_control"]

    fps_blocked = sum(r["output_action"] != "BUY" for r in hard_fps)
    tps_retained = sum(r["output_action"] == "BUY" for r in tp_controls)
    fns_audited_or_unlocked = sum(
        r["output_action"] == "BUY" or len(r["issues"]) == 0
        for r in hard_fns
    )

    return {
        "total_cases_run": len(rows),
        "hard_fp_total": len(hard_fps),
        "hard_fp_blocked": fps_blocked,
        "hard_fp_block_pct": round(100 * fps_blocked / len(hard_fps), 2) if hard_fps else None,
        "tp_controls_total": len(tp_controls),
        "tp_controls_retained": tps_retained,
        "tp_control_retain_pct": round(100 * tps_retained / len(tp_controls), 2) if tp_controls else None,
        "hard_fn_total": len(hard_fns),
        "hard_fn_clean_contract_pct": round(
            100 * sum(len(r["issues"]) == 0 for r in hard_fns) / len(hard_fns), 2
        ) if hard_fns else None,
        "total_contract_violations_remaining": sum(len(r["issues"]) for r in rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Expanded 2-Month Historical FP/FN Regression Benchmark.")
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=Path("/Users/karanahuja/AI_Workload/TradingAgents/tradingagents/reports"),
    )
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
        help="Run only selected 1-based case indices; repeat for multiple cases.",
    )
    parser.add_argument(
        "--cohort",
        choices=["all", "hard_fp", "hard_fn", "tp_control"],
        default="all",
        help="Filter by specific cohort.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cases = list(CASES)
    if args.cohort != "all":
        cases = [c for c in cases if c.cohort == args.cohort]

    if args.case_index:
        selected = set(args.case_index)
        cases = [case for index, case in enumerate(CASES, 1) if index in selected]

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
    print(f"Starting Expanded Regression Benchmark with model {args.model} on {len(cases)} cases...", flush=True)

    for index, case in enumerate(cases, 1):
        path, frozen_state = find_state(args.reports_root, case)
        state = copy.deepcopy(frozen_state)
        state.pop("final_trade_decision", None)
        original_action = parse_rating(
            frozen_state.get("final_trade_decision", ""), default="Hold"
        ).upper()
        print(
            f"\n[{index}/{len(cases)}] {case.date} {case.ticker} ({case.cohort})",
            flush=True,
        )
        print(f"  Defect context: {case.defect_description}", flush=True)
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
            f"  Result: {original_action} -> {row['output_action']} | "
            f"issues={len(issues)} | {elapsed:.2f}s | tags={row['tags']}",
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
    print("\n--- BENCHMARK SUMMARY ---")
    print(json.dumps(payload["metrics"], indent=2))
    print(f"\nWrote benchmark artifact to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
