import json
import subprocess
import sys

import numpy as np
import pandas as pd

from scripts.analyze_binance_order_flow import build_order_flow_observations, summarize_order_flow_predictability


def frames():
    quotes = pd.DataFrame({
        "symbol": ["X"] * 4,
        "time_ms": [0, 5000, 10000, 15000],
        "bid": [99.9, 100.9, 101.9, 102.9],
        "ask": [100.1, 101.1, 102.1, 103.1],
        "bid_qty": [2.0] * 4,
        "ask_qty": [1.0] * 4,
        "mid": [100.0, 101.0, 102.0, 103.0],
    })
    trades = pd.DataFrame({
        "symbol": ["X", "X"],
        "agg_trade_id": [1, 2],
        "price": [100.0, 100.0],
        "quantity": [1.0, 3.0],
        "transact_time": [1000, 2000],
        "is_buyer_maker": [False, True],
    })
    return quotes, trades


def test_order_flow_features_are_causal_and_signed():
    quotes, trades = frames()
    out = build_order_flow_observations(quotes, trades, feature_windows_seconds=(5,), horizons_seconds=(5,))
    row = out.loc[out.time_ms == 5000].iloc[0]
    assert row["obi_5s"] == -0.5
    assert row["count_imbalance_5s"] == 0.0
    assert row["trade_count_5s"] == 2
    assert 0 not in set(out["observation_ms"])
    row_fwd = out.loc[out.observation_ms == 5000].iloc[0]
    assert abs(row_fwd["fwd_5s"] - (102.0 / 101.0 - 1.0)) < 1e-12


def test_order_flow_summary_requires_enough_observations():
    quotes, trades = frames()
    out = build_order_flow_observations(quotes, trades, feature_windows_seconds=(5,), horizons_seconds=(5,))
    assert summarize_order_flow_predictability(out) == []


def test_order_flow_cli_empty_is_strict_json(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    completed = subprocess.run(
        [sys.executable, "scripts/analyze_binance_order_flow.py", str(path)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["observation_rows"] == 0


def test_late_arriving_trade_does_not_leak_into_signal():
    quotes, trades = frames()
    quotes["recv_ms"] = quotes["time_ms"]
    trades["recv_ms"] = [6000, 6000]
    out = build_order_flow_observations(quotes, trades, feature_windows_seconds=(5,), horizons_seconds=(5,))
    row = out.loc[out.observation_ms == 5000].iloc[0]
    assert row["trade_count_5s"] == 0
    assert np.isnan(row["obi_5s"])
    later = out.loc[out.observation_ms == 10000].iloc[0]
    assert later["trade_count_5s"] == 2


def test_opening_partial_windows_are_excluded():
    quotes, trades = frames()
    out = build_order_flow_observations(quotes, trades, feature_windows_seconds=(5, 10), horizons_seconds=(5,))
    assert min(out["observation_ms"]) == 10000


def test_same_receipt_millisecond_trade_is_conservatively_excluded():
    quotes, trades = frames()
    quotes["recv_ms"] = quotes["time_ms"]
    trades["recv_ms"] = [5000, 5000]
    out = build_order_flow_observations(quotes, trades, feature_windows_seconds=(5,), horizons_seconds=(5,))
    row = out.loc[out.observation_ms == 5000].iloc[0]
    assert row["trade_count_5s"] == 0
    assert np.isnan(row["obi_5s"])


def test_empty_feature_windows_still_emit_depth_imbalance():
    quotes, trades = frames()
    out = build_order_flow_observations(quotes, trades, feature_windows_seconds=(), horizons_seconds=(5,))
    assert len(out) == 4
    assert "depth_imbalance" in out.columns
    summary = summarize_order_flow_predictability(out)
    assert isinstance(summary, list)


def test_out_of_order_trade_receipts_are_sorted_before_window_lookup():
    quotes, trades = frames()
    quotes["recv_ms"] = quotes["time_ms"]
    trades["transact_time"] = [1000, 2000]
    trades["recv_ms"] = [6500, 5500]
    out = build_order_flow_observations(quotes, trades, feature_windows_seconds=(5,), horizons_seconds=(5,))
    at5000 = out.loc[out.observation_ms == 5000].iloc[0]
    at10000 = out.loc[out.observation_ms == 10000].iloc[0]
    assert at5000["trade_count_5s"] == 0
    assert at10000["trade_count_5s"] == 2
