"""Self-contained test fixtures for cross-branch Phase 1, 2, and 3 regression testing.

Does not import newer Phase 5 schemas or test modules so that these tests can run cleanly
across base branches and main with isolated import paths.
"""

from tradingagents.graph.propagation import Propagator


def snapshot() -> dict:
    return {
        "schema_version": 1,
        "run_date": "2026-08-19",
        "data_date": "2026-08-18",
        "status": "COMPLETE",
        "universe": {"name": "LSTM inference universe", "expected_count": 190, "valid_count": 190},
        "values": {
            "mean_return_5d": -0.03,
            "mean_return_20d": -0.07,
            "above_sma50_fraction": 0.2,
            "above_sma200_fraction": 0.4,
        },
        "source": {"path": "/producer/inference.csv", "sha256": "a" * 64},
        "missing_fields": [],
        "exclusions": {},
    }


def _context() -> dict:
    dates = [f"2026-08-{day:02d}" for day in range(5, 20)]
    return {
        "schema_version": 1,
        "run_date": "2026-08-19",
        "model": {
            "family": "momentum LSTM",
            "type": "lstm_meta_labeler",
            "artifact_sha256": "a" * 64,
            "sequence_length": 15,
            "feature_names": ["return_5d_csrank", "breakout_20d"],
            "threshold": 0.6,
            "training_label": "realized_return > 0.030 after stop simulation",
            "training_objective": {
                "definition": "realized_return > PROFIT_TARGET",
                "profit_target_pct": 0.03,
                "stop_loss_pct": -0.045,
                "horizon_exchange_sessions": 7,
                "metadata_complete": True,
            },
        },
        "strategy_contract": {
            "setup": "pullback_within_established_momentum",
            "decision_target_pct": 0.03,
            "stop_loss_pct": -0.045,
            "maximum_horizon_exchange_sessions": 7,
            "objective": "reach target before stop within the horizon",
        },
        "universe": {"scored_count": 190, "above_threshold_count": 12},
        "orchestrator_selection_route": "top_four_by_current_lstm_rank",
        "signal": {
            "ticker": "EXAMPLE.NS",
            "inference_date": "2026-08-19",
            "data_timestamp": "2026-08-19",
            "entry_price": 100.0,
            "score": 0.806,
            "score_semantics": "uncalibrated sigmoid model confidence; not target-hit probability",
            "rank": 2,
            "threshold": 0.6,
            "above_threshold": True,
            "top_four_candidate": True,
            "selection_reason": "Rank > 2",
            "feature_sequence": {
                "dates": dates,
                "feature_names": ["return_5d_csrank", "breakout_20d"],
                "values": [[0.4, 0.0] for _ in dates],
            },
            "feature_sensitivity": {
                "baseline_score": 0.806,
                "positive": [
                    {
                        "feature": "return_5d_csrank",
                        "score_influence": 0.03,
                    }
                ],
                "negative": [],
            },
            "feature_group_influence": {
                "established_momentum": 0.02,
                "recent_pullback": 0.03,
            },
            "latest_raw_features": {"return_5d": -0.02},
            "technical_snapshot": {
                "data_timestamp": "2026-08-19",
                "row_count": 260,
                "complete": True,
                "missing_metrics": [],
                "freshness": {
                    "inference_date": "2026-08-19",
                    "age_calendar_days": 0,
                    "future_data": False,
                },
                "values": {
                    "return_5d": -0.02,
                    "return_10d": 0.01,
                    "return_20d": 0.05,
                    "ema10": 99.0,
                    "sma20": 98.0,
                    "sma50": 95.0,
                    "sma200": 85.0,
                    "vwma20": 98.5,
                    "rsi14": 42.0,
                    "macd_line": -0.2,
                    "macd_signal": -0.1,
                    "macd_histogram": -0.1,
                    "atr14": 2.0,
                    "atr14_pct": 0.02,
                    "volatility_10d": 0.015,
                    "bollinger_middle": 98.0,
                    "bollinger_upper": 104.0,
                    "bollinger_lower": 92.0,
                    "bollinger_position": 0.67,
                    "volume_vs_20d_average": 1.2,
                    "breakout_strength_20d": -0.03,
                    "range_position_20d": 0.7,
                    "close_strength": 0.4,
                    "price_vs_ma20": 1.02,
                    "price_vs_ma50": 1.05,
                },
            },
        },
    }


def _decision_state() -> dict:
    state = Propagator().create_initial_state("EXAMPLE.NS", "2026-08-19", lstm_signal_context=_context())
    state.update(
        investment_plan="Review current evidence.",
        trader_investment_plan="Review current evidence.",
    )
    return state
