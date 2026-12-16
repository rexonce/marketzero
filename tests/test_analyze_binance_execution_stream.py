import json
import subprocess
import sys

import pandas as pd
import pytest

from scripts.analyze_binance_execution_stream import (
    exact_best_touch_markouts,
    load_stream_rows,
    summarize_exact_markouts,
)


def quote_frame(rows):
    df = pd.DataFrame(rows)
    df["mid"] = (df["bid"] + df["ask"]) / 2.0
    return df


def trade_frame(rows):
    return pd.DataFrame(rows)


def test_exact_markout_decomposition_signs():
    quotes = quote_frame([
        {"symbol": "X", "time_ms": 900, "bid": 99.9, "ask": 100.1},
        {"symbol": "X", "time_ms": 31_000, "bid": 98.9, "ask": 99.1},
        {"symbol": "X", "time_ms": 32_000, "bid": 100.9, "ask": 101.1},
    ])
    trades = trade_frame([
        {"symbol": "X", "agg_trade_id": 1, "price": 99.9, "quantity": 1.0, "transact_time": 1_000, "is_buyer_maker": True},
        {"symbol": "X", "agg_trade_id": 2, "price": 100.1, "quantity": 1.0, "transact_time": 2_000, "is_buyer_maker": False},
    ])
    out = exact_best_touch_markouts(trades, quotes, (30,), max_future_delay_seconds=2)
    first = out[(out["passive_side"] == 1.0)].iloc[0]
    second = out[(out["passive_side"] == -1.0)].iloc[0]
    assert first["capture_bps"] == pytest.approx(10.0)
    assert first["adverse_bps"] == pytest.approx(-100.0, rel=1e-3)
    assert first["markout_bps"] == pytest.approx(first["capture_bps"] + first["adverse_bps"])
    assert second["capture_bps"] == pytest.approx(10.0)
    assert second["adverse_bps"] == pytest.approx(-100.0, rel=1e-3)


def test_exact_markout_censors_stale_prequote_and_future():
    quotes = quote_frame([
        {"symbol": "X", "time_ms": 0, "bid": 99.9, "ask": 100.1},
        {"symbol": "X", "time_ms": 100_000, "bid": 99.9, "ask": 100.1},
    ])
    trades = trade_frame([
        {"symbol": "X", "agg_trade_id": 1, "price": 99.9, "quantity": 1.0, "transact_time": 20_000, "is_buyer_maker": True},
    ])
    assert exact_best_touch_markouts(trades, quotes, (30,), max_prequote_age_seconds=10).empty


def test_stream_loader_normalizes_public_fields(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"event": "bookTicker", "symbol": "X", "data": {"e": "bookTicker", "s": "X", "T": 1, "b": "99.9", "a": "100.1", "B": "1", "A": "2"}},
        {"event": "aggTrade", "symbol": "X", "data": {"e": "aggTrade", "s": "X", "T": 2, "p": "100.0", "q": "3", "a": 4, "m": True}},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    quotes, trades = load_stream_rows([path])
    assert quotes.iloc[0]["mid"] == pytest.approx(100.0)
    assert trades.iloc[0]["price"] == pytest.approx(100.0)
    assert trades.iloc[0]["is_buyer_maker"] is True or trades.iloc[0]["is_buyer_maker"] == True


def test_exact_summary_includes_capture_and_adverse():
    quotes = quote_frame([
        {"symbol": "X", "time_ms": 900, "bid": 99.9, "ask": 100.1},
        {"symbol": "X", "time_ms": 31_000, "bid": 99.4, "ask": 99.6},
    ])
    trades = trade_frame([
        {"symbol": "X", "agg_trade_id": 1, "price": 99.9, "quantity": 1.0, "transact_time": 1_000, "is_buyer_maker": True},
    ])
    out = exact_best_touch_markouts(trades, quotes, (30,))
    summary = summarize_exact_markouts(out)[0]
    assert summary["capture_mean_bps"] == pytest.approx(10.0)
    assert summary["adverse_mean_bps"] < 0.0


def test_cli_writes_empty_report_when_no_markouts(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"event": "bookTicker", "symbol": "X", "data": {"e": "bookTicker", "s": "X", "T": 1, "b": "99.9", "a": "100.1", "B": "1", "A": "2"}}) + "\n")
    out = tmp_path / "out.json"
    completed = subprocess.run(
        [sys.executable, "scripts/analyze_binance_execution_stream.py", str(path), "--out", str(out)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(out.read_text())
    assert report["results"] == []


def test_load_stream_rows_reads_gzip(tmp_path):
    import gzip
    from scripts.analyze_binance_execution_stream import load_stream_rows

    path = tmp_path / "stream.jsonl.gz"
    row = {"event":"bookTicker","symbol":"NVDAUSDT","recv_unix":1.0,"data":{"T":1000,"b":"99","a":"101","B":"2","A":"1"}}
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    quotes, trades = load_stream_rows([path])
    assert len(quotes) == 1
    assert len(trades) == 0
    assert quotes.iloc[0]["symbol"] == "NVDAUSDT"
