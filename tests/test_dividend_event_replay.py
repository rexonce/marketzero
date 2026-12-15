import json

import pandas as pd
import pytest

from scripts.replay_dividend_event_shadow import evaluate_event, extract_spot_quotes, load_funding_rows, load_hl_series


def iso(ms):
    return pd.to_datetime(ms, unit="ms", utc=True).isoformat()


def write_spot(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def synthetic_inputs(tmp_path):
    reference = 1_797_379_200_000  # 2026-12-16 00:00 UTC
    entry = reference - 3_600_000
    exit = reference + 3_600_000
    spot_path = tmp_path / "spot.jsonl"
    rows = []
    for ts, mid in [(entry, 100.0), (exit, 101.0)]:
        rows.append({
            "recv_ms": ts + 1000,
            "type": "spot_book_ticker",
            "symbols": {"AVGO": {"bid": mid - 0.01, "ask": mid + 0.01, "mid": mid, "bid_qty": 10, "ask_qty": 10, "spread_bps": 2.0}},
        })
    write_spot(spot_path, rows)
    hl_path = tmp_path / "hl.jsonl"
    hl_rows = []
    for ts, mid in [(entry, 100.0), (reference, 100.2), (exit, 100.5)]:
        hl_rows.append({"ts": iso(ts), "assets": [{"coin": "xyz:AVGO", "mid_price": mid, "mark_price": mid, "oracle_price": mid}]})
    hl_path.write_text("\n".join(json.dumps(row) for row in hl_rows) + "\n")
    funding_path = tmp_path / "funding.jsonl"
    funding_path.write_text(json.dumps({"coin": "xyz:AVGO", "time_ms": reference, "funding_rate": 0.0001}) + "\n")
    liq_path = tmp_path / "liq.jsonl"
    liq_rows = []
    for ts in [entry, exit]:
        liq_rows.append({"ts": iso(ts), "assets": [{"symbol": "AVGO", "impact_by_target": {"1000.0": {"two_leg_impact_bps": 3.0, "exit_two_leg_impact_bps": 2.0}}}]})
    liq_path.write_text("\n".join(json.dumps(row) for row in liq_rows) + "\n")
    freeze = {
        "event_key": "AVGO|x", "symbol": "AVGO", "hl_coin": "xyz:AVGO",
        "reference_time_utc": iso(reference), "entry_hours": [-1.0], "exit_hours": [1.0],
        "notional_usd_per_leg": 1000.0, "dividend_rate_usd": 0.2,
        "dividend_capture_scenarios": {"none": 0.0, "net_70pct": 0.7},
    }
    return freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, reference


def test_spot_extraction_uses_first_causal_quote_after_target(tmp_path):
    freeze, spot_path, *_rest, entry, exit, reference = synthetic_inputs(tmp_path)
    quotes = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    assert quotes[entry]["latency_ms"] == 1000
    assert quotes[exit]["mid"] == 101.0


def test_evaluate_event_decomposes_price_funding_dividend_and_cost(tmp_path):
    freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, reference = synthetic_inputs(tmp_path)
    spot = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    hl = load_hl_series([hl_path], "xyz:AVGO")
    funding = load_funding_rows([funding_path], "xyz:AVGO")
    liq = []
    for row in [json.loads(line) for line in liq_path.read_text().splitlines()]:
        ts = int(pd.Timestamp(row["ts"]).timestamp() * 1000)
        liq.append({"ts_ms": ts, "impact_by_target": row["assets"][0]["impact_by_target"]})
    result = evaluate_event(freeze, spot, hl, funding, liq)
    item = result["evaluations"][0]
    assert item["complete"] is True
    assert item["price_pnl_bps_before_dividend"] == pytest.approx(50.0)
    assert item["funding_pnl_bps_approx"] == pytest.approx(1.002)
    assert item["dividend_yield_at_entry_bps"] == pytest.approx(20.0)
    assert item["roundtrip_visible_impact_bps"] == pytest.approx(5.0)
    assert item["scenarios"]["none"]["residual_before_cost_bps"] == pytest.approx(51.002)
    assert item["scenarios"]["net_70pct"]["residual_before_cost_bps"] == pytest.approx(65.002)
    assert item["scenarios"]["net_70pct"]["residual_after_visible_cost_bps"] == pytest.approx(60.002)


def test_incomplete_future_event_is_not_evidence(tmp_path):
    freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, reference = synthetic_inputs(tmp_path)
    result = evaluate_event(freeze, {}, [], [], [])
    item = result["evaluations"][0]
    assert item["complete"] is False
    assert item["missing"] == {"spot_entry": True, "spot_exit": True, "hl_entry": True, "hl_exit": True}
