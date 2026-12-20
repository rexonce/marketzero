import json
import subprocess
import sys

import numpy as np
import pandas as pd

from scripts.analyze_binance_deep_order_flow import (
    build_deep_order_flow_observations,
    load_depth_rows,
    stationary_depth_features,
)


def depth_frame():
    rows = []
    for i, ms in enumerate([0, 5000, 10000, 15000]):
        mid = 100.0 + i
        rows.append({
            "symbol": "X",
            "time_ms": ms,
            "recv_ms": ms,
            "bids": [[mid - 0.05, 2.0], [mid - 0.10, 1.0]] + [[mid - 0.10 - j * 0.01, 1.0] for j in range(18)],
            "asks": [[mid + 0.05, 1.0], [mid + 0.10, 1.0]] + [[mid + 0.10 + j * 0.01, 1.0] for j in range(18)],
        })
    return pd.DataFrame(rows)


def trades_frame():
    return pd.DataFrame({
        "symbol": ["X"],
        "recv_ms": [1000],
        "agg_trade_id": [1],
        "price": [100.0],
        "quantity": [2.0],
        "transact_time": [1000],
        "is_buyer_maker": [False],
    })


def test_load_depth_rows_parses_partial_depth(tmp_path):
    path = tmp_path / "rows.jsonl"
    payload = {"recv_unix": 1.0, "event": "depthUpdate", "symbol": "X", "data": {"e": "depthUpdate", "T": 1000, "s": "X", "b": [["100", "2"]], "a": [["101", "1"]]}}
    path.write_text(json.dumps(payload) + "\n")
    out = load_depth_rows([path])
    assert len(out) == 1
    assert out.iloc[0]["bids"] == [[100.0, 2.0]]


def test_stationary_depth_features_have_expected_sign():
    features = stationary_depth_features(depth_frame())
    row = features.iloc[0]
    assert row["cumulative_depth_imbalance_1"] == (2.0 - 1.0) / 3.0
    assert row["cumulative_depth_imbalance_20"] > 0.0
    assert row["microprice_deviation_bps"] > 0.0


def test_deep_observations_merge_depth_features():
    trades = trades_frame()
    out = build_deep_order_flow_observations(depth_frame(), trades, feature_windows_seconds=(5,), horizons_seconds=(5,))
    assert len(out) > 0
    row = out.loc[out.observation_ms == 5000].iloc[0]
    assert "cumulative_depth_imbalance_20" in out.columns
    assert row["trade_count_5s"] == 1


def test_deep_order_flow_cli_empty_is_strict_json(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    completed = subprocess.run(
        [sys.executable, "scripts/analyze_binance_deep_order_flow.py", str(path)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["observation_rows"] == 0


def test_load_depth_rows_reads_gzip(tmp_path):
    import gzip
    from scripts.analyze_binance_deep_order_flow import load_depth_rows

    path = tmp_path / "depth.jsonl.gz"
    row = {"event":"depthUpdate","symbol":"NVDAUSDT","recv_unix":1.0,"data":{"T":1000,"b":[["99","2"]],"a":[["101","1"]]}}
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    out = load_depth_rows([path])
    assert len(out) == 1
    assert out.iloc[0]["symbol"] == "NVDAUSDT"


def test_load_depth_rows_symbol_filter(tmp_path):
    from scripts.analyze_binance_deep_order_flow import load_depth_rows

    path = tmp_path / "depth.jsonl"
    rows = [
        {"event":"depthUpdate","symbol":"NVDAUSDT","recv_unix":1.0,"data":{"T":1000,"b":[["99","2"]],"a":[["101","1"]]}},
        {"event":"depthUpdate","symbol":"CRCLUSDT","recv_unix":1.0,"data":{"T":1000,"b":[["99","2"]],"a":[["101","1"]]}},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    out = load_depth_rows([path], symbols={"NVDAUSDT"})
    assert list(out["symbol"]) == ["NVDAUSDT"]
