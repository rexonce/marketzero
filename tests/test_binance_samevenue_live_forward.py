import json
from pathlib import Path

from scripts.replay_binance_samevenue_live_forward import replay_pair, settlement_proxy_events


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_replay_pair_uses_executable_quotes_and_stream_funding(tmp_path):
    # Entry at 100/101, exit at 102/100.5. Long spot makes 2%, short perp loses
    # about 0.4975%; positive funding adds exactly its stream rate scaled by mark.
    tape = {
        "spot": {"NVDA": [
            {"ms": 1000, "bid": 99.9, "ask": 100.0},
            {"ms": 2000, "bid": 102.0, "ask": 102.1},
        ]},
        "perp": {"NVDA": [
            {"ms": 1000, "bid": 101.0, "ask": 101.1},
            {"ms": 2000, "bid": 100.4, "ask": 100.5},
        ]},
        "marks": {"NVDA": [
            {"ms": 1400, "exchange_ms": 1400, "mark": 100.8, "index": 100.0, "funding_rate": 0.0001, "next_funding_ms": 1500},
            {"ms": 1600, "exchange_ms": 1600, "mark": 100.9, "index": 100.0, "funding_rate": 0.0, "next_funding_ms": 9500},
        ]},
    }
    row = replay_pair("NVDA", tape, 1000, 2000)
    assert abs(row["spot_return_bps"] - 200.0) < 1e-9
    assert round(row["perp_short_return_bps"], 4) == round((1.0 - 100.5 / 101.0) * 10000.0, 4)
    assert row["funding_events"][0]["rate_bps"] == 1.0
    assert row["gross_before_fee_bps"] > row["net_after_base_taker_before_financing_bps"]
    assert row["basis_compression_bps"] > 0.0


def test_settlement_proxy_uses_final_pre_boundary_targeted_row():
    marks = [
        {"ms": 1000, "exchange_ms": 1000, "mark": 10.0, "funding_rate": 0.0001, "next_funding_ms": 2000},
        {"ms": 1900, "exchange_ms": 1900, "mark": 10.1, "funding_rate": 0.0002, "next_funding_ms": 2000},
        {"ms": 2100, "exchange_ms": 2100, "mark": 10.2, "funding_rate": 0.0, "next_funding_ms": 10000},
    ]
    events, missing = settlement_proxy_events(marks, 0, 3000)
    assert not missing
    assert events[0]["rate"] == 0.0002
    assert events[0]["settlement_ms"] == 2000


def test_synchronized_entry_does_not_mix_stale_perp_with_fresh_spot():
    from scripts.replay_binance_samevenue_live_forward import replay_pair

    tape = {
        "spot": {"NVDA": [{"ms": 10_000, "bid": 99.0, "ask": 100.0}, {"ms": 11_000, "bid": 99.5, "ask": 100.5}]},
        "perp": {"NVDA": [
            {"ms": 1_000, "bid": 130.0, "ask": 130.1},
            {"ms": 10_001, "bid": 101.0, "ask": 101.1}, {"ms": 11_000, "bid": 100.9, "ask": 101.0},
        ]},
        "marks": {"NVDA": []},
    }
    row = replay_pair("NVDA", tape, 0, 11_000)
    assert row["entry_perp_bid"] == 101.0
    assert row["entry_quote_gap_ms"] == 1


def test_condense_tape_keeps_only_needed_rows(tmp_path):
    import subprocess
    import sys

    fut = tmp_path / "binance_execution_stream_20261215_20.jsonl"
    spot = tmp_path / "binance_spot_execution_stream_20261215_20.jsonl"
    fut.write_text(
        json.dumps({"recv_unix": 1.0, "event": "aggTrade", "symbol": "NVDAUSDT", "data": {"p": "1"}}) + "\n"
        + json.dumps({"recv_unix": 1.1, "event": "bookTicker", "symbol": "NVDAUSDT", "data": {"b": "100", "a": "101", "B": "1", "A": "2", "E": 1, "extra": "drop"}}) + "\n"
        + json.dumps({"recv_unix": 1.2, "event": "bookTicker", "symbol": "CRCLUSDT", "data": {"b": "40", "a": "41", "B": "1", "A": "2", "E": 1}}) + "\n"
    )
    spot.write_text(json.dumps({"recv_ms": 1000, "ts": "x", "type": "spot_book_ticker", "symbols": {"NVDA": {"bid": 99, "ask": 100, "bid_qty": 1, "ask_qty": 2}, "CRCL": {"bid": 39, "ask": 40}}}) + "\n")
    out = tmp_path / "out"
    completed = subprocess.run([
        sys.executable, "scripts/condense_binance_samevenue_tape.py", "--symbols", "NVDA",
        "--futures-paths", str(fut), "--spot-paths", str(spot), "--out-dir", str(out),
    ], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    futures_rows = [json.loads(line) for line in (out / fut.name).read_text().splitlines()]
    spot_rows = [json.loads(line) for line in (out / spot.name).read_text().splitlines()]
    assert len(futures_rows) == 1
    assert futures_rows[0]["symbol"] == "NVDAUSDT"
    assert "extra" not in futures_rows[0]["data"]
    assert len(spot_rows) == 1
    assert list(spot_rows[0]["symbols"]) == ["NVDA"]


def test_missing_mark_rows_make_funding_incomplete_not_zero():
    events, missing = settlement_proxy_events([], 0, 9 * 3_600_000)
    assert events == []
    assert missing == [8 * 3_600_000]


def test_condense_tape_reads_gzip_and_strips_suffix(tmp_path):
    import gzip
    import json
    import subprocess
    import sys

    raw = tmp_path / "binance_execution_stream_20261216_00.jsonl.gz"
    row = {"recv_unix":1.0,"recv_utc":"x","event":"bookTicker","symbol":"NVDAUSDT","data":{"b":"1","a":"2","B":"3","A":"4","E":1000}}
    with gzip.open(raw, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    out_dir = tmp_path / "out"
    subprocess.run([
        sys.executable, "scripts/condense_binance_samevenue_tape.py", "--symbols", "NVDA",
        "--futures-paths", str(raw), "--spot-paths", str(tmp_path / "none"), "--out-dir", str(out_dir),
    ], check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True)
    out = out_dir / "binance_execution_stream_20261216_00.jsonl"
    assert out.exists()
    assert json.loads(out.read_text().splitlines()[0])["event"] == "bookTicker"


def test_condense_compressed_archive_replaces_partial_active_output(tmp_path):
    import gzip
    import json
    import os
    from scripts.condense_binance_samevenue_tape import should_refresh

    src = tmp_path / "binance_execution_stream_20261216_00.jsonl.gz"
    dst = tmp_path / "binance_execution_stream_20261216_00.jsonl"
    src.write_bytes(b"x")
    dst.write_text("partial")
    old = src.stat().st_mtime - 10
    os.utime(dst, (old, old))
    assert should_refresh(src, dst, refresh_current=False) is True
    new = src.stat().st_mtime + 10
    os.utime(dst, (new, new))
    assert should_refresh(src, dst, refresh_current=False) is False
