import json

import pandas as pd
import pytest

from scripts.replay_dividend_event_shadow import evaluate_event, extract_spot_quotes, extract_synchronized_spot_quotes, load_funding_rows, load_hl_series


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
    funding_path.write_text(
        json.dumps({"coin": "xyz:AVGO", "time_ms": reference, "funding_rate": 0.0001}) + "\n"
        + json.dumps({"coin": "xyz:AVGO", "time_ms": reference + 3_600_000, "funding_rate": 0.0}) + "\n"
    )
    liq_path = tmp_path / "liq.jsonl"
    liq_rows = []
    for ts in [entry, exit]:
        liq_rows.append({"ts": iso(ts), "assets": [{"symbol": "AVGO", "impact_by_target": {"1000.0": {
            "two_leg_impact_bps": 3.0, "exit_two_leg_impact_bps": 2.0, "spot_complete": True, "perp_complete": True,
        }}}]})
    liq_path.write_text("\n".join(json.dumps(row) for row in liq_rows) + "\n")
    freeze = {
        "event_key": "AVGO|x", "symbol": "AVGO", "hl_coin": "xyz:AVGO",
        "reference_time_utc": iso(reference), "entry_hours": [-1.0], "exit_hours": [1.0],
        "notional_usd_per_leg": 1000.0, "dividend_rate_usd": 0.2,
        "dividend_capture_scenarios": {"none": 0.0, "net_70pct": 0.7},
    }
    return freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, reference


def load_liq(path):
    rows = []
    for row in [json.loads(line) for line in path.read_text().splitlines()]:
        ts = int(pd.Timestamp(row["ts"]).timestamp() * 1000)
        rows.append({"ts_ms": ts, "impact_by_target": row["assets"][0]["impact_by_target"]})
    return rows


def test_spot_extraction_uses_first_causal_quote_after_target(tmp_path):
    _freeze, spot_path, *_rest, entry, exit, _reference = synthetic_inputs(tmp_path)
    quotes = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    assert quotes[entry]["latency_ms"] == 1000
    assert quotes[exit]["mid"] == 101.0


def test_evaluate_event_decomposes_price_funding_dividend_and_cost(tmp_path):
    freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, _reference = synthetic_inputs(tmp_path)
    spot = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    hl = load_hl_series([hl_path], "xyz:AVGO")
    funding = load_funding_rows([funding_path], "xyz:AVGO")
    result = evaluate_event(freeze, spot, hl, funding, load_liq(liq_path))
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
    freeze, *_rest = synthetic_inputs(tmp_path)
    result = evaluate_event(freeze, {}, [], [], [])
    item = result["evaluations"][0]
    assert item["complete"] is False
    assert item["missing"] == {"spot_entry": True, "spot_exit": True, "hl_entry": True, "hl_exit": True}


def test_duplicate_downloaded_funding_rows_are_counted_once(tmp_path):
    path = tmp_path / "funding.jsonl"
    row = {"coin": "xyz:AVGO", "time_ms": 1000, "funding_rate": 0.1}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    rows = load_funding_rows([path], "xyz:AVGO")
    assert rows == [{"time_ms": 1000, "funding_rate": 0.1}]


def test_missing_funding_settlement_makes_replay_incomplete(tmp_path):
    freeze, spot_path, hl_path, _funding_path, _liq_path, entry, exit, _reference = synthetic_inputs(tmp_path)
    spot = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    hl = load_hl_series([hl_path], "xyz:AVGO")
    result = evaluate_event(freeze, spot, hl, [], [])
    item = result["evaluations"][0]
    assert item["quotes_complete"] is True
    assert item["complete"] is False
    assert item["funding_coverage_complete"] is False
    assert item["expected_settlement_count"] == 2


def test_liquidity_after_fill_is_not_used_and_partial_fill_cost_is_unknown():
    from scripts.replay_dividend_event_shadow import liquidity_cost, nearest_liquidity

    rows = [
        {"ts_ms": 900, "impact_by_target": {"1000.0": {"two_leg_impact_bps": 2.0, "spot_complete": True, "perp_complete": True}}},
        {"ts_ms": 1100, "impact_by_target": {"1000.0": {"two_leg_impact_bps": 0.1, "spot_complete": True, "perp_complete": True}}},
    ]
    assert nearest_liquidity(rows, 1000)["ts_ms"] == 900
    partial = {"ts_ms": 900, "impact_by_target": {"1000.0": {"two_leg_impact_bps": 2.0, "spot_complete": False, "perp_complete": True}}}
    assert liquidity_cost(partial, 1000.0, "two_leg_impact_bps") is None


def test_funding_uses_actual_execution_window_not_scheduled_target(tmp_path):
    reference = 1_797_379_200_000
    entry = reference - 30_000
    exit = reference + 3_600_000
    freeze = {
        "event_key": "AVGO|x", "symbol": "AVGO", "hl_coin": "xyz:AVGO",
        "reference_time_utc": iso(reference), "entry_hours": [-30_000 / 3_600_000], "exit_hours": [1.0],
        "notional_usd_per_leg": 1000.0, "dividend_rate_usd": 0.2,
        "dividend_capture_scenarios": {"none": 0.0},
    }
    spot_path = tmp_path / "spot.jsonl"
    spot_rows = []
    for ts, mid in [(reference + 20_000, 100.0), (exit + 1_000, 101.0)]:
        spot_rows.append({"recv_ms": ts, "type": "spot_book_ticker", "symbols": {"AVGO": {"bid": mid - 0.01, "ask": mid + 0.01, "mid": mid, "bid_qty": 10, "ask_qty": 10, "spread_bps": 2.0}}})
    spot_path.write_text("\n".join(json.dumps(row) for row in spot_rows) + "\n")
    hl_path = tmp_path / "hl.jsonl"
    hl_rows = [
        {"ts": iso(reference + 20_000), "assets": [{"coin": "xyz:AVGO", "mid_price": 100.0, "mark_price": 100.0}]},
        {"ts": iso(exit), "assets": [{"coin": "xyz:AVGO", "mid_price": 100.5, "mark_price": 100.5}]},
    ]
    hl_path.write_text("\n".join(json.dumps(row) for row in hl_rows) + "\n")
    funding_path = tmp_path / "funding.jsonl"
    funding_path.write_text(json.dumps({"coin": "xyz:AVGO", "time_ms": reference, "funding_rate": 0.0001}) + "\n")
    spot = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    hl = load_hl_series([hl_path], "xyz:AVGO")
    funding = load_funding_rows([funding_path], "xyz:AVGO")
    result = evaluate_event(freeze, spot, hl, funding, [])
    item = result["evaluations"][0]
    assert item["funding_events"] == []
    assert item["expected_settlement_count"] == 1
    assert item["funding_coverage_complete"] is False
    assert item["complete"] is False


def test_liquidity_cost_checks_only_the_relevant_book_side():
    from scripts.replay_dividend_event_shadow import liquidity_cost

    choice = {"impact_by_target": {"1000.0": {
        "two_leg_impact_bps": 2.0,
        "exit_two_leg_impact_bps": 3.0,
        "spot_buy_complete": True,
        "perp_sell_complete": True,
        "spot_sell_complete": False,
        "perp_buy_complete": True,
        "spot_complete": False,
        "perp_complete": True,
    }}}
    assert liquidity_cost(choice, 1000.0, "two_leg_impact_bps") == 2.0
    assert liquidity_cost(choice, 1000.0, "exit_two_leg_impact_bps") is None


def test_exact_multiplier_scenario_uses_exit_mark(tmp_path):
    freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, reference = synthetic_inputs(tmp_path)
    series = [
        {"captured_ms": reference - 60_000, "ui_multiplier": 1.0, "pending_multiplier": None, "pending_effective_at_utc": None},
        {"captured_ms": reference + 60_000, "ui_multiplier": 1.002, "pending_multiplier": None, "pending_effective_at_utc": None},
    ]
    spot = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    hl = load_hl_series([hl_path], "xyz:AVGO")
    funding = load_funding_rows([funding_path], "xyz:AVGO")
    result = evaluate_event(freeze, spot, hl, funding, load_liq(liq_path), series)
    item = result["evaluations"][0]
    # 0.2% extra units on $1000 marked at 101 is about 20.2bp of the original leg.
    assert item["exact_multiplier_credit_bps_at_exit_mark"] == pytest.approx(20.2)
    assert item["scenarios"]["exact_multiplier_mark"]["residual_before_cost_bps"] == pytest.approx(51.002 + 20.2)
    assert result["multiplier_evidence"]["status"] == "observed"


def test_multiplier_increase_after_exit_is_not_credited(tmp_path):
    freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, reference = synthetic_inputs(tmp_path)
    series = [
        {"captured_ms": reference - 60_000, "ui_multiplier": 1.0, "pending_multiplier": None, "pending_effective_at_utc": None},
        {"captured_ms": exit + 60_000, "ui_multiplier": 1.002, "pending_multiplier": None, "pending_effective_at_utc": None},
    ]
    spot = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    hl = load_hl_series([hl_path], "xyz:AVGO")
    funding = load_funding_rows([funding_path], "xyz:AVGO")
    result = evaluate_event(freeze, spot, hl, funding, load_liq(liq_path), series)
    item = result["evaluations"][0]
    assert item["exact_multiplier_credit_bps_at_exit_mark"] is None
    assert "exact_multiplier_mark" not in item["scenarios"]
    assert item["multiplier_ratio"] is None
    assert item["event_window_multiplier_ratio"] == pytest.approx(1.002)


def test_spot_extraction_can_synchronize_to_hyperliquid_snapshot_time(tmp_path):
    target = 1_797_379_200_000
    hl_ms = target + 60_000
    spot_path = tmp_path / "spot.jsonl"
    rows = []
    for recv, mid in [(hl_ms - 6_000, 99.0), (hl_ms - 500, 100.0), (hl_ms + 500, 101.0)]:
        rows.append({
            "recv_ms": recv,
            "type": "spot_book_ticker",
            "symbols": {"AVGO": {"bid": mid - 0.01, "ask": mid + 0.01, "mid": mid, "bid_qty": 10, "ask_qty": 10, "spread_bps": 2.0}},
        })
    write_spot(spot_path, rows)
    quotes = extract_synchronized_spot_quotes([spot_path], "AVGO", {target: hl_ms})
    assert quotes[target]["mid"] == 100.0
    assert quotes[target]["quote_age_ms"] == 500
    assert quotes[target]["latency_ms"] == 60_000
    assert quotes[target]["synchronized_to_hl_ms"] == hl_ms


def test_spot_synchronization_fails_closed_when_spot_state_is_stale(tmp_path):
    target = 1_797_379_200_000
    hl_ms = target + 60_000
    spot_path = tmp_path / "spot.jsonl"
    write_spot(spot_path, [{
        "recv_ms": hl_ms - 5_001,
        "type": "spot_book_ticker",
        "symbols": {"AVGO": {"bid": 99.0, "ask": 99.1, "mid": 99.05, "bid_qty": 10, "ask_qty": 10, "spread_bps": 2.0}},
    }])
    assert extract_synchronized_spot_quotes([spot_path], "AVGO", {target: hl_ms}) == {}


def test_spot_synchronization_reads_previous_hour_for_post_rollover_snapshot(tmp_path):
    hl_ms = 1_797_379_200_000  # exact hour boundary
    target = hl_ms - 60_000
    spot_path = tmp_path / "binance_spot_execution_stream_20261215_23.jsonl"
    write_spot(spot_path, [{
        "recv_ms": hl_ms - 500,
        "type": "spot_book_ticker",
        "symbols": {"AVGO": {"bid": 99.0, "ask": 99.1, "mid": 99.05, "bid_qty": 10, "ask_qty": 10, "spread_bps": 2.0}},
    }])
    quotes = extract_synchronized_spot_quotes([spot_path], "AVGO", {target: hl_ms})
    assert quotes[target]["mid"] == 99.05
    assert quotes[target]["quote_age_ms"] == 500


def test_scheduled_multiplier_effective_after_exit_is_not_credited(tmp_path):
    freeze, spot_path, hl_path, funding_path, liq_path, entry, exit, reference = synthetic_inputs(tmp_path)
    effective = pd.to_datetime(exit + 60_000, unit="ms", utc=True).isoformat()
    series = [
        {"captured_ms": reference - 60_000, "ui_multiplier": 1.0, "pending_multiplier": None, "pending_effective_at_utc": None},
        {"captured_ms": reference + 60_000, "ui_multiplier": 1.0, "pending_multiplier": 1.002, "pending_effective_at_utc": effective},
    ]
    spot = extract_spot_quotes([spot_path], "AVGO", [entry, exit])
    hl = load_hl_series([hl_path], "xyz:AVGO")
    funding = load_funding_rows([funding_path], "xyz:AVGO")
    result = evaluate_event(freeze, spot, hl, funding, load_liq(liq_path), series)
    item = result["evaluations"][0]
    assert item["multiplier_evidence_status"] == "scheduled"
    assert item["exact_multiplier_credit_bps_at_exit_mark"] is None
    assert "exact_multiplier_mark" not in item["scenarios"]


def test_replay_dividend_reads_gzip_hourly_file(tmp_path):
    import gzip
    from scripts.replay_dividend_event_shadow import path_hour_ms, read_jsonl

    path = tmp_path / "binance_spot_execution_stream_20261216_00.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write('{"event":"x"}\n')
    assert path_hour_ms(path) == 1797379200000
    assert read_jsonl([path]) == [{"event": "x"}]
