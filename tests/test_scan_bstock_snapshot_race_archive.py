import io

from scripts.scan_bstock_snapshot_race_archive import analyze_basis_corrected_seller_race, analyze_reference_race_trades, analyze_snapshot_race_trades, normalize_trade_time_ms, parse_aggtrade_rows


def test_normalize_trade_time_supports_micro_and_milli():
    assert normalize_trade_time_ms(1_700_000_000_000) == 1_700_000_000_000
    assert normalize_trade_time_ms(1_700_000_000_000_000) == 1_700_000_000_000


def test_parse_aggtrade_rows_sorts_and_types():
    rows = parse_aggtrade_rows(io.StringIO("agg_trade_id,price,quantity,first,last,time,maker\n2,10.0,1.0,1,1,1700000000100,True\n1,9.0,2.0,1,1,1700000000000,False\n"))
    assert [row["agg_id"] for row in rows] == [1, 2]
    assert rows[0]["buyer_maker"] is False


def test_snapshot_race_metrics_use_seller_taker_only():
    snapshot = 1_700_000_000_000
    trades = [
        {"agg_id": 1, "price": 100.0, "quantity": 1.0, "time_ms": snapshot - 60_000, "buyer_maker": False},
        {"agg_id": 2, "price": 100.0, "quantity": 1.0, "time_ms": snapshot + 999, "buyer_maker": True},
        {"agg_id": 3, "price": 100.0, "quantity": 1.0, "time_ms": snapshot + 999, "buyer_maker": False},
        {"agg_id": 4, "price": 98.0, "quantity": 2.0, "time_ms": snapshot + 3_600_000 - 1000, "buyer_maker": False},
    ]
    out = analyze_snapshot_race_trades(trades, snapshot)
    assert out["status"] == "ok"
    assert out["first_post_trade_delay_ms"] == 999
    one = out["offsets"]["1"]
    assert one["seller_taker_notional_usd"] == 100.0
    assert one["buyer_taker_notional_usd"] == 100.0
    assert one["seller_taker_stale_premium_usd"] == 2.0
    assert one["seller_taker_premium_bp"] == 200.0


def test_missing_equilibrium_is_explicit():
    out = analyze_snapshot_race_trades([], 1_700_000_000_000)
    assert out["status"] == "insufficient_trade_coverage"
    assert out["post_equilibrium_price"] is None


def test_parse_utc_naive_is_utc_not_host_timezone():
    from scripts.scan_bstock_snapshot_race_archive import parse_utc

    assert parse_utc("2026-09-18T00:00:00").isoformat() == "2026-09-18T00:00:00+00:00"


def test_short_equilibrium_offset_never_uses_pre_snapshot_trades():
    from scripts.scan_bstock_snapshot_race_archive import analyze_snapshot_race_trades

    snapshot = 1_700_000_000_000
    trades = [
        {"agg_id": 1, "price": 100.0, "quantity": 1.0, "time_ms": snapshot - 60_000, "buyer_maker": False},
        {"agg_id": 2, "price": 90.0, "quantity": 1.0, "time_ms": snapshot + 50_000, "buyer_maker": False},
    ]
    out = analyze_snapshot_race_trades(trades, snapshot, equilibrium_offset_secs=60)
    assert out["post_equilibrium_price"] == 90.0
    assert out["equilibrium_rows"] == 1


def test_archive_days_include_next_day_for_late_snapshots():
    from scripts.scan_bstock_snapshot_race_archive import archive_days, parse_utc

    days = archive_days(parse_utc("2026-09-18T23:30:00Z"))
    assert [day.isoformat() for day in days] == ["2026-09-17", "2026-09-18", "2026-09-19"]


def test_scan_event_uses_authoritative_brkbb_archive(monkeypatch, tmp_path):
    import scripts.scan_bstock_snapshot_race_archive as scanner

    empty = tmp_path / "empty.csv"
    empty.write_text("agg_trade_id,price,quantity,first,last,time,maker\n")
    requested = []

    def fake_download(symbol, day, cache_dir):
        requested.append(symbol)
        return empty

    monkeypatch.setattr(scanner, "download_daily_aggtrades", fake_download)
    scanner.scan_event("BRKB", "2026-09-18T00:00:00Z", tmp_path, 3600)
    assert requested == ["BRKBBUSDT", "BRKBBUSDT", "BRKBBUSDT"]


def test_missing_next_day_archive_is_warning_not_scan_error(monkeypatch, tmp_path):
    import requests
    import scripts.scan_bstock_snapshot_race_archive as scanner

    empty = tmp_path / "empty.csv"
    empty.write_text("agg_trade_id,price,quantity,first,last,time,maker\n")
    calls = []

    def fake_download(symbol, day, cache_dir):
        calls.append(day.isoformat())
        if day.isoformat().endswith("16"):
            response = requests.Response()
            response.status_code = 404
            raise requests.HTTPError(response=response)
        return empty

    monkeypatch.setattr(scanner, "download_daily_aggtrades", fake_download)
    out = scanner.scan_event("ARTY", "2026-12-15T01:00:00Z", tmp_path, 3600)
    assert len(calls) == 3
    assert len(out["archive_paths"]) == 2
    assert out["archive_warnings"] == ["missing archive ARTYBUSDT 2026-12-16: 404"]


def test_reference_race_adjustment_times():
    snap = 10_000_000
    rows = []
    for i in range(30):
        rows.append({"time_ms": snap - 60_000 + i * 1000, "price": 100.0, "quantity": 1.0, "buyer_maker": False})
    rows.extend([
        {"time_ms": snap + 100, "price": 99.0, "quantity": 1.0, "buyer_maker": False},
        {"time_ms": snap + 200, "price": 95.0, "quantity": 1.0, "buyer_maker": False},
        {"time_ms": snap + 300, "price": 91.0, "quantity": 1.0, "buyer_maker": False},
    ])
    for i in range(30):
        rows.append({"time_ms": snap + 3_300_000 + i * 1000, "price": 90.0, "quantity": 1.0, "buyer_maker": False})
    out = analyze_reference_race_trades(rows, snap)
    assert out["status"] == "ok"
    assert out["time_to_10pct_adjustment_ms"] == 100
    assert out["time_to_50pct_adjustment_ms"] == 200
    assert out["time_to_90pct_adjustment_ms"] == 300


def test_basis_corrected_seller_race_uses_contemporaneous_reference():
    snap = 10_000_000
    spot = [{"time_ms": snap - 60_000, "price": 101.0, "quantity": 1.0, "buyer_maker": False}]
    fut = [{"time_ms": snap - 60_000, "price": 100.0, "quantity": 1.0, "buyer_maker": False}]
    spot.append({"time_ms": snap + 100, "price": 101.0, "quantity": 2.0, "buyer_maker": True})
    fut.append({"time_ms": snap + 90, "price": 90.0, "quantity": 1.0, "buyer_maker": False})
    out = analyze_basis_corrected_seller_race(spot, fut, snap)
    row = out["offsets"]["1"]
    assert row["seller_taker_notional_usd"] == 202.0
    assert round(row["basis_corrected_excess_usd"], 6) == 20.2


def test_basis_corrected_race_excludes_same_millisecond_future_reference():
    snap = 10_000_000
    spot = [{"time_ms": snap - 60_000, "price": 100.0, "quantity": 1.0, "buyer_maker": False}]
    fut = [{"time_ms": snap - 60_000, "price": 100.0, "quantity": 1.0, "buyer_maker": False}]
    fut.append({"time_ms": snap + 99, "price": 95.0, "quantity": 1.0, "buyer_maker": False})
    fut.append({"time_ms": snap + 100, "price": 90.0, "quantity": 1.0, "buyer_maker": False})
    spot.append({"time_ms": snap + 100, "price": 95.0, "quantity": 1.0, "buyer_maker": True})
    out = analyze_basis_corrected_seller_race(spot, fut, snap)
    assert out["offsets"]["1"]["basis_corrected_excess_usd"] == 0.0


def test_missing_archive_day_overlapping_window_marks_scan_insufficient():
    from datetime import timezone
    from scripts.scan_bstock_snapshot_race_archive import archive_dates_covered, required_archive_dates, parse_utc
    from pathlib import Path

    snapshot = parse_utc("2026-09-18T23:30:00Z")
    required = required_archive_dates(snapshot, 3600)
    assert required == {"2026-09-18", "2026-09-19"}
    covered = archive_dates_covered([Path("X-spot-aggTrades-2026-09-18.csv")])
    assert required - covered == {"2026-09-19"}


def test_required_archive_dates_include_longest_race_offset_across_midnight():
    from scripts.scan_bstock_snapshot_race_archive import parse_utc, required_archive_dates

    snapshot = parse_utc("2026-09-18T23:59:00Z")
    assert required_archive_dates(snapshot, 30) == {"2026-09-18", "2026-09-19"}
