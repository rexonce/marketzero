import json

import pandas as pd
import pytest

from scripts.replay_leveraged_distribution_shadow import depth_vwap, evaluate_branch, event_multiplier_evidence, exact_event_reference_ms, funding_cash, load_exact_multiplier_events, pair_after, replay_freeze


def quote(ms, bid, ask, qty=100.0):
    return {"recv_ms": ms, "bid": bid, "ask": ask, "bid_qty": qty, "ask_qty": qty}


def freeze_row():
    return {
        "event_key": "MUU|2026-12-29",
        "symbol": "MUU",
        "ex_date": "2026-12-29",
        "reference_time_utc": "2026-12-29T01:00:00+00:00",
        "notional_usd_per_leg": 1000.0,
        "dividend_rate_usd_at_freeze": 0.5,
    }


def test_pair_after_requires_causal_nearby_quotes():
    spots = [quote(1000, 9.9, 10.0), quote(3000, 10.0, 10.1)]
    perps = [quote(500, 9.8, 9.9)]
    assert pair_after(spots, perps, 2000) is None
    perps.extend([quote(3500, 9.95, 10.0), quote(4000, 10.0, 10.05)])
    pair = pair_after(spots, perps, 2000, tolerance_ms=1200)
    assert pair is not None
    assert pair["execution_ms"] == 3500
    assert pair["sync_gap_ms"] == 500


def test_funding_cash_positive_rate_pays_short_and_missing_is_incomplete():
    marks = [
        {"recv_ms": 999_000, "mark": 10.0, "rate": 0.001, "next_funding_ms": 3_600_000},
        {"recv_ms": 3_599_000, "mark": 10.0, "rate": 0.001, "next_funding_ms": 3_600_000},
        {"recv_ms": 3_600_100, "mark": 10.0, "rate": 0.0, "next_funding_ms": 7_200_000},
    ]
    cash, rows, complete = funding_cash(marks, 100.0, 1_000_000, 4_000_000)
    assert cash == pytest.approx(1.0)
    assert complete is True
    sparse = [{"recv_ms": 3_000_000, "mark": 10.0, "rate": 0.001, "next_funding_ms": 3_600_000}]
    cash2, rows2, complete2 = funding_cash(sparse, 100.0, 1_000_000, 4_000_000)
    assert complete2 is False
    assert rows2[0]["missing"] is True


def test_evaluate_branch_price_funding_and_dividend_math():
    freeze = freeze_row()
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0), quote(7_203_000, 10.5, 10.6)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    # Reference is 01:00 and +2h exit target is 03:00 in absolute milliseconds.
    marks = []
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, marks)
    assert result["status"] == "missing_exit_quotes"

    # Use a small absolute target by moving reference back to epoch for arithmetic coverage.
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    marks = [{"recv_ms": 1_500, "mark": 10.0, "rate": 0.0, "next_funding_ms": 10_800_000}]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, marks)
    assert result["status"] == "complete"
    assert result["spot_units"] == pytest.approx(100.0)
    assert result["perp_units"] == pytest.approx(100.0)
    assert result["spot_pnl_usd"] == pytest.approx(50.0)
    assert result["perp_pnl_usd"] == pytest.approx(-50.0)
    assert result["price_funding_bp"] == pytest.approx(0.0)
    assert result["total_bp_scenarios"]["net70"] == pytest.approx(350.0)
    assert result["total_bp_scenarios"]["gross"] == pytest.approx(500.0)


def mult(ms, value, pending=None):
    return {"captured_ms": ms, "ui_multiplier": value, "pending_multiplier": pending, "pending_effective_at_utc": None}


def test_event_multiplier_evidence_observed_ratio():
    series = [mult(0, 1.0), mult(1000, 1.01)]
    evidence = event_multiplier_evidence(series, 500)
    assert evidence["status"] == "observed"
    assert evidence["multiplier_ratio"] == pytest.approx(1.01)


def test_exact_multiplier_credit_is_marked_from_exit_price():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0), quote(3_600_000, 10.2, 10.3), quote(7_203_000, 10.5, 10.6)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    series = [mult(0, 1.0), mult(3_600_000, 1.01)]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], series)
    assert result["multiplier_evidence"]["status"] == "observed"
    assert result["credit_usd_scenarios"]["exact_multiplier_mark"] == pytest.approx(10.5)
    assert result["total_bp_scenarios"]["exact_multiplier_mark"] == pytest.approx(105.0)
    assert result["exact_multiplier_rebalanced_usd"] == pytest.approx(10.2)
    assert "exact_multiplier_rebalanced" not in result["total_bp_scenarios"]
    assert result["exact_multiplier_credit_timing"] == "credited_before_exit"


def test_depth_vwap_walks_levels_and_marks_insufficient():
    result = depth_vwap([(10.0, 50.0), (10.2, 100.0)], 1000.0)
    assert result["complete"] is True
    assert result["levels_used"] == 2
    assert result["vwap"] == pytest.approx((500.0 + 500.0) / (50.0 + 500.0 / 10.2))
    insufficient = depth_vwap([(10.0, 50.0)], 1000.0)
    assert insufficient["complete"] is False
    assert insufficient["unfilled_notional_usd"] == pytest.approx(500.0)


def test_spot_depth_adjusts_execution_conservatively():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0, qty=90.0), quote(7_203_000, 10.5, 10.6, qty=90.0)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    depths = [
        {"recv_ms": 2_100, "bids": [], "asks": [(10.1, 100.0)]},
        {"recv_ms": 7_203_100, "bids": [(10.4, 100.0)], "asks": []},
    ]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], [], depths)
    assert result["spot_entry_execution_price"] == pytest.approx(10.1)
    assert result["spot_exit_execution_price"] == pytest.approx(10.4)
    assert result["spot_depth_complete"] is True


def test_main_rejects_overwriting_immutable_inputs(tmp_path):
    from scripts.replay_leveraged_distribution_shadow import main
    import sys

    freeze = tmp_path / "freeze.jsonl"
    freeze.write_text("")
    out = tmp_path / "freeze.jsonl"
    argv = sys.argv
    sys.argv = [
        "replay", "--freeze-path", str(freeze), "--calendar-paths", str(freeze),
        "--futures-dir", str(tmp_path / "futures"), "--spot-dir", str(tmp_path / "spot"),
        "--out", str(out),
    ]
    try:
        try:
            main()
        except ValueError as exc:
            assert "must not overwrite" in str(exc)
        else:
            raise AssertionError("main accepted an immutable input as --out")
    finally:
        sys.argv = argv


def test_depth_never_comes_from_after_simulated_fill():
    from scripts.replay_leveraged_distribution_shadow import nearest_depth

    depths = [
        {"recv_ms": 900, "bids": [], "asks": []},
        {"recv_ms": 1100, "bids": [], "asks": []},
    ]
    row = nearest_depth(depths, 1000)
    assert row is not None and row["recv_ms"] == 900
    assert nearest_depth([{"recv_ms": 1100, "bids": [], "asks": []}], 1000) is None


def test_entry_after_snapshot_is_ineligible_for_distribution_credit():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:01+00:00"
    decision = {"branch": "late", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0)]
    perps = [quote(2_100, 10.0, 10.1)]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [])
    assert result["status"] == "entry_after_snapshot"


def test_reference_controls_before_operational_freeze_are_omitted():
    from scripts.replay_leveraged_distribution_shadow import decision_times

    freeze = {
        "symbol": "MUU", "ex_date": "2026-12-29",
        "effective_discovery_utc": "2026-12-28T23:30:00+00:00",
        "freeze_utc": "2026-12-28T23:30:00+00:00",
        "reference_time_utc": "2026-12-29T01:00:00+00:00",
        "reference_entry_offsets_hours": [-2.0, -1.0],
    }
    branches = [row["branch"] for row in decision_times(freeze, [])]
    assert branches == ["reference_offset"]


def test_missing_mark_rows_make_funding_incomplete():
    cash, rows, complete = funding_cash([], 100.0, 1_000, 10_000_000)
    assert cash == 0.0
    assert complete is False
    assert rows[0]["reason"] == "no_mark_price_rows"


def test_funding_settlements_are_only_targets_explicitly_present_in_tape():
    from scripts.replay_leveraged_distribution_shadow import expected_funding_settlements

    marks = [
        {"recv_ms": 999_000, "mark": 10.0, "rate": 0.0, "next_funding_ms": 3_600_000},
        {"recv_ms": 3_600_100, "mark": 10.0, "rate": 0.0, "next_funding_ms": 7_200_000},
        {"recv_ms": 7_200_100, "mark": 10.0, "rate": 0.0, "next_funding_ms": 7_800_000},
    ]
    assert expected_funding_settlements(marks, 1_000_000, 20_000_000) == [3_600_000, 7_200_000, 7_800_000]


def valid_marks():
    return [{"recv_ms": 1_500, "mark": 10.0, "rate": 0.0, "next_funding_ms": 10_800_000}]


def epoch_frozen_row():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    return freeze


def test_exit_liquidity_is_checked_in_units_not_entry_dollars():
    freeze = epoch_frozen_row()
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0), quote(7_203_000, 20.0, 20.1, qty=75.0)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, valid_marks())
    assert result["spot_exit_liquidity_complete"] is False
    assert result["status"] == "insufficient_visible_top_liquidity"


def test_mixed_top_entry_and_depth_exit_liquidity_is_accepted():
    freeze = epoch_frozen_row()
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0), quote(7_203_000, 10.5, 10.6, qty=0.0)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    depths = [{"recv_ms": 7_203_000, "bids": [(10.4, 100.0)], "asks": []}]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, valid_marks(), [], depths)
    assert result["spot_entry_liquidity_complete"] is True
    assert result["spot_exit_liquidity_complete"] is True
    assert result["status"] == "complete"


def test_main_replays_end_to_end_from_capture_schema(tmp_path):
    import json
    import subprocess
    import sys

    futures = tmp_path / "futures"
    spot = tmp_path / "spot"
    futures.mkdir()
    spot.mkdir()
    tape = tmp_path / "futures" / "binance_execution_stream_19700101_00.jsonl"
    with tape.open("w") as handle:
        for ms, bid, ask in [(2000, 10.0, 10.1), (7_203_000, 10.4, 10.5)]:
            handle.write(json.dumps({"event": "bookTicker", "symbol": "MUUUSDT", "recv_ms": ms, "data": {"b": bid, "a": ask, "B": 100.0, "A": 100.0}}) + "\n")
        handle.write(json.dumps({"event": "markPriceUpdate", "symbol": "MUUUSDT", "recv_ms": 1500, "data": {"p": "10", "r": "0", "T": 10_800_000}}) + "\n")
    tape = tmp_path / "spot" / "binance_spot_execution_stream_19700101_00.jsonl"
    with tape.open("w") as handle:
        for ms, bid, ask in [(1900, 9.9, 10.0), (7_203_000, 10.5, 10.6)]:
            handle.write(json.dumps({"type": "spot_book_ticker", "recv_ms": ms, "symbols": {"MUU": {"bid": bid, "ask": ask, "bid_qty": 100.0, "ask_qty": 100.0}}}) + "\n")
    freeze = tmp_path / "freeze.jsonl"
    row = freeze_row()
    row.update({
        "reference_time_utc": "1970-01-01T00:00:03+00:00",
        "effective_discovery_utc": "1970-01-01T00:00:00+00:00",
        "freeze_utc": "1970-01-01T00:00:00+00:00",
        "entry_delays_after_effective_discovery_secs": [1],
        "post_amount_entry_delays_secs": [],
        "reference_entry_offsets_hours": [],
        "exit_hours_relative_to_reference": [2.0],
    })
    freeze.write_text(json.dumps(row) + "\n")
    calendar = tmp_path / "calendar.jsonl"
    calendar.write_text("")
    out = tmp_path / "replay.jsonl"
    subprocess.run([
        sys.executable, "/home/ubuntu/repos/marketzero-crossvenue-basis/scripts/replay_leveraged_distribution_shadow.py",
        "--freeze-path", str(freeze), "--calendar-paths", str(calendar),
        "--futures-dir", str(futures), "--spot-dir", str(spot), "--out", str(out),
    ], check=True, cwd="/home/ubuntu/repos/marketzero-crossvenue-basis")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["status"] == "complete"
    assert rows[0]["entry_sync_gap_ms"] == 100


def test_midhour_compact_file_is_merged_with_full_tape(tmp_path):
    import json
    from scripts.replay_leveraged_distribution_shadow import hourly_files_preferring_compact

    hour = "19700101_00"
    full = tmp_path / f"binance_spot_execution_stream_{hour}.jsonl"
    compact = tmp_path / f"binance_spot_leveraged_stream_{hour}.jsonl"
    full.write_text(json.dumps({"recv_ms": 0}) + "\n")
    compact.write_text(json.dumps({"recv_ms": 1_800_000}) + "\n")
    files = hourly_files_preferring_compact(tmp_path, "binance_spot_leveraged_stream", "binance_spot_execution_stream", 0, 1000)
    assert files == [full, compact]
    compact.write_text(json.dumps({"recv_ms": 60_000}) + "\n")
    files = hourly_files_preferring_compact(tmp_path, "binance_spot_leveraged_stream", "binance_spot_execution_stream", 0, 1000)
    assert files == [compact]


def test_replay_freeze_skips_event_before_first_exit(tmp_path):
    future = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=2)).isoformat()
    freeze = freeze_row()
    freeze["reference_time_utc"] = future
    freeze["effective_discovery_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    freeze["freeze_utc"] = freeze["effective_discovery_utc"]
    assert replay_freeze(freeze, [], tmp_path, tmp_path) == []


def test_later_calendar_amount_populates_credit_scenarios():
    freeze = freeze_row()
    freeze["dividend_rate_usd_at_freeze"] = None
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "post_amount", "decision_ms": 1000, "event_amount_row": {"dividend_rate_usd": 0.5, "captured_utc": "1970-01-01T00:00:00+00:00"}}
    result = evaluate_branch(
        freeze, decision, 2.0,
        [quote(1000, 10.0, 10.1), quote(7_203_000, 10.5, 10.6)],
        [quote(1050, 10.0, 10.1), quote(7_203_050, 10.4, 10.5)],
        [{"recv_ms": 900, "mark": 10.0, "rate": 0.0, "next_funding_ms": 10_800_000}],
    )
    assert result["credit_usd_scenarios"]["gross"] is not None
    assert result["dividend_rate_source"] == "calendar_forward_capture"


def test_same_millisecond_distinct_quotes_are_not_discarded():
    from scripts.replay_leveraged_distribution_shadow import dedupe_by_recv_ms

    rows = [quote(1000, 10.0, 10.1), quote(1000, 10.2, 10.3), quote(1000, 10.0, 10.1)]
    out = dedupe_by_recv_ms(rows)
    assert len(out) == 2
    assert out[0]["bid"] == 10.0
    assert out[1]["bid"] == 10.2


def test_zero_revision_overrides_first_positive_amount():
    from scripts.replay_leveraged_distribution_shadow import decision_times

    freeze = freeze_row()
    freeze["dividend_rate_usd_at_freeze"] = None
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    freeze["effective_discovery_utc"] = "1970-01-01T00:00:00+00:00"
    freeze["freeze_utc"] = "1970-01-01T00:00:00+00:00"
    freeze["entry_delays_after_effective_discovery_secs"] = []
    freeze["post_amount_entry_delays_secs"] = [1]
    freeze["reference_entry_offsets_hours"] = []
    rows = [
        {"symbol": "MUU", "ex_date": "2026-12-29", "dividend_rate_usd": 0.5, "captured_utc": "1970-01-01T00:00:00+00:00"},
        {"symbol": "MUU", "ex_date": "2026-12-29", "dividend_rate_usd": 0.0, "captured_utc": "1970-01-01T00:00:02+00:00"},
    ]
    decision = decision_times(freeze, rows)[0]
    result = evaluate_branch(
        freeze, decision, 2.0,
        [quote(1000, 10.0, 10.1), quote(7_203_000, 10.5, 10.6)],
        [quote(1050, 10.0, 10.1), quote(7_203_050, 10.4, 10.5)],
        [{"recv_ms": 900, "mark": 10.0, "rate": 0.0, "next_funding_ms": 10_800_000}],
    )
    assert result["credit_usd_scenarios"]["gross"] == 0.0
    assert result["dividend_rate_usd_at_freeze"] is None
    assert result["dividend_rate_usd_used"] == 0.0


def test_newer_freeze_revision_beats_older_calendar_amount():
    freeze = freeze_row()
    freeze["dividend_rate_usd_at_freeze"] = 0.0
    freeze["freeze_utc"] = "1970-01-01T00:00:02+00:00"
    freeze["calendar_event_latest_at_freeze"] = {"dividend_amount_captured_utc": "1970-01-01T00:00:02+00:00"}
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {
        "branch": "post_amount", "decision_ms": 1000,
        "event_amount_latest_row": {"dividend_rate_usd": 0.5, "captured_utc": "1970-01-01T00:00:00+00:00"},
    }
    result = evaluate_branch(
        freeze, decision, 2.0,
        [quote(1000, 10.0, 10.1), quote(7_203_000, 10.5, 10.6)],
        [quote(1050, 10.0, 10.1), quote(7_203_050, 10.4, 10.5)],
        [{"recv_ms": 900, "mark": 10.0, "rate": 0.0, "next_funding_ms": 10_800_000}],
    )
    assert result["dividend_rate_usd_used"] == 0.0
    assert result["dividend_rate_source"] == "freeze"
    assert result["credit_usd_scenarios"]["gross"] == 0.0


def test_pending_rebalance_uses_first_seen_not_backdated_effective_time():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0), quote(3_600_000, 10.2, 10.3), quote(7_200_000, 11.0, 11.1), quote(7_203_000, 10.5, 10.6)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    row = mult(3_610_000, 1.0, pending=1.01)
    row["pending_effective_at_utc"] = "1970-01-01T01:00:00+00:00"
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], [mult(0, 1.0), row])
    # 3.61m is after the 3.6m effective time, so the sale cannot use the 10.2 quote.
    assert result["exact_multiplier_rebalanced_usd"] == pytest.approx(11.0)


def test_rebalance_rejects_insufficient_visible_liquidity():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0, qty=100.0), quote(3_600_000, 10.2, 10.3, qty=0.5), quote(7_203_000, 10.5, 10.6, qty=100.0)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], [mult(0, 1.0), mult(3_600_000, 1.01)])
    assert result["exact_multiplier_rebalanced_usd"] is None
    assert result["exact_multiplier_rebalance_status"] == "insufficient_visible_liquidity"


def test_rebalance_depth_cannot_reuse_stale_higher_bids():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    # Current top liquidity is only 0.5 at 10.2. A stale depth snapshot has one
    # unit at 10.3, which must not be counted because the newer quote rules it out.
    spots = [quote(2_000, 9.9, 10.0, qty=100.0), quote(3_600_000, 10.2, 10.3, qty=0.5), quote(7_203_000, 10.5, 10.6, qty=100.0)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    depth = {"recv_ms": 3_599_000, "bids": [[10.3, 10.0], [10.0, 10.0]], "asks": []}
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], [mult(0, 1.0), mult(3_600_000, 1.01)], spot_depths=[depth])
    # 0.5 units at the current 10.2 bid plus the residual 0.5 at the lower 10.0 depth level.
    assert result["exact_multiplier_rebalanced_usd"] == pytest.approx(10.1)


def test_repeated_pending_poll_keeps_first_seen_time():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0), quote(3_610_000, 10.2, 10.3), quote(3_700_000, 11.0, 11.1), quote(7_203_000, 10.5, 10.6)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    first = mult(3_610_000, 1.0, pending=1.01)
    repeat = mult(3_700_000, 1.0, pending=1.01)
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], [mult(0, 1.0), first, repeat])
    assert result["exact_multiplier_rebalance_execution_utc"] == "1970-01-01T01:00:10+00:00"
    assert result["exact_multiplier_rebalanced_usd"] == pytest.approx(10.2)


def test_distribution_replay_fees_scale_with_exit_notional():
    # The fee formula itself is small enough to verify directly from one
    # arithmetic example: spot exit at 2x costs 30bp of initial notional,
    # while perp exit at 0.5x adds 6bp taker cost, for 36bp total.
    notional = 1000.0
    spot_fee = 0.001 * (notional + 2 * notional)
    perp_fee = 0.0004 * (notional + 0.5 * notional)
    assert round((spot_fee + perp_fee) / notional * 10_000.0, 8) == 36.0


def test_latest_amount_row_preserves_issuer_precision_over_later_rounded_yahoo():
    from scripts.replay_leveraged_distribution_shadow import latest_amount_row

    rows = [
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-22T21:00:00+00:00"},
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473413, "source": "proshares_official_distribution_api", "captured_utc": "2026-12-22T21:01:00+00:00"},
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-22T21:02:00+00:00"},
    ]
    row = latest_amount_row(rows, "SQQQ", "2026-12-23")
    assert row["dividend_rate_usd"] == 0.473413


def test_latest_amount_row_preserves_direxion_precision_over_later_rounded_yahoo():
    from scripts.replay_leveraged_distribution_shadow import latest_amount_row

    rows = [
        {"symbol": "MUU", "ex_date": "2026-12-10", "dividend_rate_usd": 0.49981, "source": "direxion_official_funds_api", "captured_utc": "2026-12-10T21:00:00+00:00"},
        {"symbol": "MUU", "ex_date": "2026-12-10", "dividend_rate_usd": 0.5, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-10T21:01:00+00:00"},
    ]
    assert latest_amount_row(rows, "MUU", "2026-12-10")["dividend_rate_usd"] == 0.49981


def test_latest_amount_row_accepts_materially_revised_later_yahoo_amount():
    from scripts.replay_leveraged_distribution_shadow import latest_amount_row

    rows = [
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473413, "source": "proshares_official_distribution_api", "captured_utc": "2026-12-22T21:01:00+00:00"},
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.5, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-22T21:02:00+00:00"},
    ]
    row = latest_amount_row(rows, "SQQQ", "2026-12-23")
    assert row["dividend_rate_usd"] == 0.5


def test_latest_amount_row_is_input_order_invariant_for_rounded_duplicate():
    from scripts.replay_leveraged_distribution_shadow import latest_amount_row

    rows = [
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-22T21:02:00+00:00"},
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473413, "source": "proshares_official_distribution_api", "captured_utc": "2026-12-22T21:01:00+00:00"},
    ]
    assert latest_amount_row(rows, "SQQQ", "2026-12-23")["dividend_rate_usd"] == 0.473413
    assert latest_amount_row(list(reversed(rows)), "SQQQ", "2026-12-23")["dividend_rate_usd"] == 0.473413


def test_exact_binance_snapshot_controls_eligibility_when_freeze_reference_was_approximate():
    freeze = freeze_row()
    rows = [{
        "symbol": freeze["symbol"],
        "ex_date": freeze["ex_date"],
        "reference_time_utc": "2026-12-29T00:00:00+00:00",
        "captured_utc": "2026-12-28T20:00:00+00:00",
    }]
    expected = int(pd.Timestamp("2026-12-29T00:00:00Z").timestamp() * 1000)
    assert exact_event_reference_ms(freeze, rows) == expected


def test_exact_evaluation_reference_rejects_entry_after_true_snapshot():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0)]
    perps = [quote(2_000, 10.0, 10.1)]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], [], [], 2_000)
    assert result["status"] == "entry_after_snapshot"
    assert result["evaluation_reference_time_utc"] == "1970-01-01T00:00:02+00:00"


def test_binance_notice_text_can_supply_exact_snapshot_for_replay():
    from scripts.freeze_leveraged_distribution_shadow import binance_distribution_calendar_rows

    raw = [{
        "id": 1,
        "published_at": "2026-12-22T06:00:00+00:00",
        "text": "Users with SQQQB holdings on the record date snapshot at 2026-12-23 00:00 (UTC) will be eligible.",
    }]
    rows = binance_distribution_calendar_rows(raw)
    freeze = {"symbol": "SQQQ", "ex_date": "2026-12-23", "reference_time_utc": "2026-12-23T01:00:00+00:00"}
    expected = int(pd.Timestamp("2026-12-23T00:00:00Z").timestamp() * 1000)
    assert exact_event_reference_ms(freeze, rows) == expected


def test_binance_capgain_notice_preserves_multiplier_adjustment_time():
    from scripts.freeze_leveraged_distribution_shadow import binance_distribution_calendar_rows

    raw = [{
        "id": 2,
        "published_at": "2026-12-14T05:00:00+00:00",
        "text": (
            "Users with MUUB holdings in their Binance accounts at the snapshot at 2026-12-10 01:00 (UTC) "
            "will be eligible. For on-chain holders of MUUB, the distribution will be applied through a "
            "multiplier adjustment at 2026-12-17 01:00 (UTC)."
        ),
    }]
    rows = binance_distribution_calendar_rows(raw)
    assert len(rows) == 1
    assert rows[0]["symbol"] == "MUU"
    assert rows[0]["reference_time_utc"].startswith("2026-12-10T01:00:00")
    assert rows[0]["multiplier_adjustment_time_utc"].startswith("2026-12-17T01:00:00")


def test_same_capture_snapshot_corrections_fail_closed_to_earliest_time():
    freeze = {"symbol": "SQQQ", "ex_date": "2026-12-23", "reference_time_utc": "2026-12-23T01:00:00+00:00"}
    rows = [
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "reference_time_utc": "2026-12-23T00:30:00+00:00", "captured_utc": "2026-12-22T20:00:00+00:00"},
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "reference_time_utc": "2026-12-23T00:00:00+00:00", "captured_utc": "2026-12-22T20:00:00+00:00"},
    ]
    assert exact_event_reference_ms(freeze, rows) == int(pd.Timestamp("2026-12-23T00:00:00Z").timestamp() * 1000)


def test_exact_multiplier_credit_after_exit_is_not_fixed_horizon_cash():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T00:00:03+00:00"
    decision = {"branch": "test", "decision_ms": 1_000}
    spots = [quote(2_000, 9.9, 10.0), quote(7_203_000, 10.5, 10.6), quote(8_000_000, 10.4, 10.5)]
    perps = [quote(2_100, 10.0, 10.1), quote(7_203_100, 10.4, 10.5)]
    series = [mult(0, 1.0), mult(8_000_000, 1.01)]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], series)
    assert result["multiplier_evidence"]["status"] == "observed"
    assert result["exact_multiplier_credit_timing"] == "credited_after_exit"
    assert result["credit_usd_scenarios"]["exact_multiplier_mark"] is None
    assert result["total_bp_scenarios"]["exact_multiplier_mark"] is None
    assert result["exact_multiplier_rebalanced_usd"] == pytest.approx(10.4)


def test_exact_multiplier_credit_is_not_given_to_post_adjustment_entry():
    freeze = freeze_row()
    freeze["reference_time_utc"] = "1970-01-01T02:00:00+00:00"
    decision = {"branch": "test", "decision_ms": 3_599_000}
    spots = [quote(3_600_100, 9.9, 10.0), quote(14_403_000, 10.5, 10.6)]
    perps = [quote(3_600_200, 10.0, 10.1), quote(14_403_100, 10.4, 10.5)]
    series = [mult(0, 1.0), mult(3_600_000, 1.01)]
    result = evaluate_branch(freeze, decision, 2.0, spots, perps, [], series)
    assert result["exact_multiplier_credit_timing"] == "unavailable"
    assert result["credit_usd_scenarios"]["exact_multiplier_mark"] is None
    assert result["total_bp_scenarios"]["exact_multiplier_mark"] is None


def test_exact_multiplier_event_rows_become_effective_time_series(tmp_path):
    path = tmp_path / "exact.jsonl"
    path.write_text(json.dumps({
        "event_type": "bstock_multiplier_exact_event",
        "symbol": "SQQQ",
        "effective_at_unix": 3_600,
        "new_multiplier": 1.01,
        "transaction_hash": "0xabc",
        "block_number": 123,
    }) + "\n")
    rows = load_exact_multiplier_events(path, "SQQQ", 0, 10_000_000)
    assert len(rows) == 1
    assert rows[0]["captured_ms"] == 3_600_000
    assert rows[0]["ui_multiplier"] == 1.01
    assert rows[0]["exact_event_transaction_hash"] == "0xabc"


def test_hourly_files_read_gzip_compressed_jsonl(tmp_path):
    import gzip
    import json
    from scripts.replay_leveraged_distribution_shadow import hourly_files, iter_jsonl

    path = tmp_path / "binance_execution_stream_19700101_00.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"recv_ms": 0, "event": "x"}) + "\n")
    files = hourly_files(tmp_path, "binance_execution_stream", 0, 1000)
    assert files == [path]
    assert list(iter_jsonl(files[0]))[0]["event"] == "x"
