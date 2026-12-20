import json
import subprocess
import sys

import pytest
import pandas as pd

from scripts.analyze_binance_impact_premium import analyze_impact_premium, impact_price, instantaneous_premium, iter_jsonl


def write_depth(path):
    rows = []
    for idx, ms in enumerate([1_000_000, 1_000_500, 1_001_000]):
        rows.append({
            "event": "depthUpdate",
            "symbol": "NVDAUSDT",
            "data": {
                "E": ms,
                "b": [["99.9", "20"], ["99.8", "20"]],
                "a": [["100.1", "20"], ["100.2", "20"]],
            },
        })
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_marks(path):
    rows = []
    for ms in [999_500, 1_000_000, 1_000_500, 1_001_000]:
        rows.append({
            "event": "markPriceUpdate",
            "symbol": "NVDAUSDT",
            "data": {"E": ms, "p": "100.0", "i": "99.95", "r": "0.0001", "T": "2000000"},
        })
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_impact_price_and_formula():
    price, coverage = impact_price([["99.9", "20"], ["99.8", "20"]], "bid", 1000.0)
    assert coverage == pytest.approx(1.0)
    assert price == pytest.approx(99.9)
    partial, partial_coverage = impact_price([["99.9", "1"]], "bid", 1000.0)
    assert partial == pytest.approx(99.9)
    assert partial_coverage == pytest.approx(0.0999)
    assert instantaneous_premium(100.2, 100.4, 100.0) == pytest.approx(0.002)
    assert instantaneous_premium(99.6, 99.8, 100.0) == pytest.approx(-0.002)
    assert instantaneous_premium(99.9, 100.1, 100.0) == 0.0


def test_analyzer_aligns_depth_to_prior_mark(tmp_path):
    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    write_depth(depth)
    write_marks(marks)
    result = analyze_impact_premium([depth], [marks], ["NVDA"], imn_usd=1000.0, tolerance_ms=500)
    out = result["symbols"]["NVDA"]
    assert out["depth_rows"] == 3
    assert out["valid_rows"] == 3
    assert out["latest_funding_bps_per_event"] == pytest.approx(1.0)
    assert 0.0 < out["mean_impact_bid_coverage"] <= 1.0


def test_strict_empty_cli(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    completed = subprocess.run([
        sys.executable,
        "scripts/analyze_binance_impact_premium.py",
        "--depth-paths", str(empty),
        "--mark-paths", str(empty),
    ], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    parsed = json.loads(completed.stdout)
    assert parsed["research_only"] is True
    json.dumps(parsed, allow_nan=False)

def test_zero_interest_deadband_transform():
    from scripts.analyze_binance_impact_premium import funding_after_deadband
    import pandas as pd
    out = funding_after_deadband(pd.Series([0.0004, 0.0006, -0.0006, 0.0012]))
    assert list(out) == pytest.approx([0.0, 0.0001, -0.0001, 0.0007])
    offhours = funding_after_deadband(pd.Series([0.0012]), coefficient=0.5)
    assert list(offhours) == pytest.approx([0.0001])

def test_later_arriving_mark_with_earlier_exchange_time_does_not_leak(tmp_path):
    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    depth.write_text(json.dumps({
        "recv_unix": 1000.0,
        "event": "depthUpdate",
        "symbol": "NVDAUSDT",
        "data": {"E": 1_000_000, "b": [["99.9", "20"]], "a": [["100.1", "20"]]},
    }) + "\n")
    marks.write_text(json.dumps({
        "recv_unix": 1000.7,
        "event": "markPriceUpdate",
        "symbol": "NVDAUSDT",
        "data": {"E": 999_500, "p": "100", "i": "100", "r": "0.0001", "T": "2000000"},
    }) + "\n")
    result = analyze_impact_premium([depth], [marks], ["NVDA"], imn_usd=100.0, tolerance_ms=500)
    assert result["symbols"] == {}


def test_impact_forecast_freeze_is_causal_and_weighted(tmp_path):
    from scripts.freeze_binance_impact_funding_forecast import append_immutable, freeze_forecasts

    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    depth_rows = []
    for recv in [990.0, 999.0]:
        depth_rows.append({
            "recv_unix": recv,
            "event": "depthUpdate",
            "symbol": "NVDAUSDT",
            "data": {"E": int(recv * 1000), "b": [["100.06", "100"]], "a": [["100.08", "100"]]},
        })
    depth.write_text("".join(json.dumps(row) + "\n" for row in depth_rows))
    mark_rows = [
        {"recv_unix": 998.9, "event": "markPriceUpdate", "symbol": "NVDAUSDT", "data": {"E": 998_900, "p": "100", "i": "100", "r": "0.0001", "T": "2000000"}},
        {"recv_unix": 1000.7, "event": "markPriceUpdate", "symbol": "NVDAUSDT", "data": {"E": 999_000, "p": "101", "i": "100", "r": "0.0100", "T": "2000000"}},
    ]
    marks.write_text("".join(json.dumps(row) + "\n" for row in mark_rows))
    cutoff_ms = 1_000_000
    row = freeze_forecasts([depth], [marks], ["NVDA"], cutoff_ms, imn_usd=100.0, tolerance_ms=500)
    out = row["symbols"]["NVDA"]
    assert out["stream_funding_bps"] == pytest.approx(1.0)
    assert out["seconds_to_funding"] == pytest.approx(1000.0)
    assert out["forecasts_bps"]["stream_persistence"] == pytest.approx(1.0)
    assert out["forecasts_bps"]["impact_latest"] is not None
    assert "ensemble_30m_mean_weighted" in out["forecasts_bps"]
    assert "ensemble_30m_maxabs_weighted" in out["forecasts_bps"]
    state = tmp_path / "state.jsonl"
    assert append_immutable(state, row) is True
    assert append_immutable(state, row) is False
    lines = state.read_text().strip().splitlines()
    assert len(lines) == 1
    json.loads(lines[0])


def test_impact_forecast_freeze_strict_empty(tmp_path):
    from scripts.freeze_binance_impact_funding_forecast import freeze_forecasts
    import json as jsonlib

    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    row = freeze_forecasts([empty], [empty], ["NVDA"], 1_000_000)
    assert row["symbols"] == {}
    jsonlib.dumps(row, allow_nan=False)


def test_impact_forecast_rejects_expired_funding_target(tmp_path):
    from scripts.freeze_binance_impact_funding_forecast import freeze_forecasts

    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    depth.write_text(json.dumps({
        "recv_unix": 999.0,
        "event": "depthUpdate",
        "symbol": "NVDAUSDT",
        "data": {"E": 999_000, "b": [["100.06", "100"]], "a": [["100.08", "100"]]},
    }) + "\n")
    marks.write_text(json.dumps({
        "recv_unix": 998.9,
        "event": "markPriceUpdate",
        "symbol": "NVDAUSDT",
        "data": {"E": 998_900, "p": "100", "i": "100", "r": "0.0001", "T": "1000000"},
    }) + "\n")
    row = freeze_forecasts([depth], [marks], ["NVDA"], 1_000_000, imn_usd=100.0, tolerance_ms=500)
    assert row["symbols"]["NVDA"]["error"] == "stale next funding target"


def test_future_offhours_coefficient_means_track_tradfi_weekend():
    from scripts.freeze_binance_impact_funding_forecast import FUNDING_INTERVAL_MS, future_offhours_coefficient_mean

    saturday_cutoff = int(pd.Timestamp("2026-12-05 12:00", tz="UTC").timestamp() * 1000)
    saturday_target = int(pd.Timestamp("2026-12-05 16:00", tz="UTC").timestamp() * 1000)
    monday_cutoff = int(pd.Timestamp("2026-12-07 12:00", tz="UTC").timestamp() * 1000)
    monday_target = int(pd.Timestamp("2026-12-07 16:00", tz="UTC").timestamp() * 1000)
    assert future_offhours_coefficient_mean(saturday_cutoff, saturday_target, FUNDING_INTERVAL_MS) == pytest.approx(0.5)
    assert future_offhours_coefficient_mean(monday_cutoff, monday_target, FUNDING_INTERVAL_MS) == pytest.approx(1.0)


def test_mechanism_weight_excludes_missing_precapture_segment(tmp_path):
    from scripts.freeze_binance_impact_funding_forecast import freeze_forecasts

    start = pd.Timestamp("2026-12-15 16:00", tz="UTC")
    cutoff = start + pd.Timedelta(hours=2)
    first_depth = start + pd.Timedelta(hours=1)
    next_funding = start + pd.Timedelta(hours=8)
    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    depth_rows = []
    for offset_minutes in [0, 10, 20]:
        recv = first_depth + pd.Timedelta(minutes=offset_minutes)
        depth_rows.append({
            "recv_unix": recv.timestamp(),
            "event": "depthUpdate",
            "symbol": "NVDAUSDT",
            "data": {"E": int(recv.timestamp() * 1000), "b": [["100.06", "100"]], "a": [["100.08", "100"]]},
        })
    depth.write_text("".join(json.dumps(row) + "\n" for row in depth_rows))
    marks.write_text(json.dumps({
        "recv_unix": first_depth.timestamp() - 1.0,
        "event": "markPriceUpdate",
        "symbol": "NVDAUSDT",
        "data": {
            "E": int((first_depth.timestamp() - 1.0) * 1000),
            "p": "100", "i": "100", "r": "0.0001", "T": str(int(next_funding.timestamp() * 1000)),
        },
    }) + "\n")
    row = freeze_forecasts([depth], [marks], ["NVDA"], int(cutoff.timestamp() * 1000), imn_usd=100.0, tolerance_ms=1500)
    out = row["symbols"]["NVDA"]
    assert out["elapsed_settlement_weight_fraction"] == pytest.approx(0.0625)
    assert out["observed_capture_weight_fraction"] == pytest.approx(0.0625 - 0.015625)


def test_segment_coefficient_excludes_zero_width_next_session_endpoint():
    from scripts.freeze_binance_impact_funding_forecast import FUNDING_INTERVAL_MS, segment_offhours_coefficient_mean

    interval_start = int(pd.Timestamp("2026-12-04 16:00", tz="UTC").timestamp() * 1000)
    segment_start = int(pd.Timestamp("2026-12-06 12:00", tz="UTC").timestamp() * 1000)
    # Sunday 20:00 ET is Monday 01:00 UTC in December: the exact endpoint belongs
    # to the regular session but has zero width inside the weekend segment.
    transition = int(pd.Timestamp("2026-12-07 01:00", tz="UTC").timestamp() * 1000)
    assert segment_offhours_coefficient_mean(segment_start, transition, interval_start, FUNDING_INTERVAL_MS) == pytest.approx(0.5)
    assert segment_offhours_coefficient_mean(transition, transition + 4 * 3600 * 1000, interval_start, FUNDING_INTERVAL_MS) == pytest.approx(1.0)


def test_segment_coefficient_exactly_splits_partial_transition_slice():
    from scripts.freeze_binance_impact_funding_forecast import FUNDING_INTERVAL_MS, segment_offhours_coefficient_mean

    transition = int(pd.Timestamp("2026-12-07 01:00", tz="UTC").timestamp() * 1000)
    segment_start = transition - 30_000
    segment_end = transition + 30_000
    interval_start = transition - 3_600_000

    def integral(a, b):
        return ((b - interval_start) ** 2 - (a - interval_start) ** 2) / (2 * FUNDING_INTERVAL_MS)

    total = integral(segment_start, segment_end)
    offhours = integral(segment_start, transition)
    expected = (0.5 * offhours + 1.0 * (total - offhours)) / total
    assert segment_offhours_coefficient_mean(segment_start, segment_end, interval_start, FUNDING_INTERVAL_MS) == pytest.approx(expected)


def _mark_row(recv_ms: int, funding: float, next_funding_ms: int) -> dict:
    return {
        "recv_unix": recv_ms / 1000.0,
        "recv_utc": str(pd.to_datetime(recv_ms, unit="ms", utc=True)),
        "stream": "nvdausdt@markPrice@1s",
        "event": "markPriceUpdate",
        "symbol": "NVDAUSDT",
        "data": {"E": recv_ms - 50, "p": "100", "i": "100", "r": str(funding), "T": next_funding_ms},
    }


def test_extract_settlement_stream_proxy_uses_latest_preboundary_exchange(tmp_path):
    from scripts.evaluate_binance_impact_funding_forecasts import extract_settlement_stream_proxy

    settlement = 1_797_379_200_000
    path = tmp_path / "marks.jsonl"
    rows = [
        _mark_row(settlement - 2_000, 0.00010, settlement),
        _mark_row(settlement - 500, 0.00012, settlement),
        _mark_row(settlement + 500, 0.00001, settlement + 28_800_000),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = extract_settlement_stream_proxy([path], {"NVDA"}, settlement)
    assert out["NVDA"]["realized_stream_proxy_bps"] == pytest.approx(1.2)
    assert out["NVDA"]["proxy_age_ms_before_settlement"] == 550
    assert out["NVDA"]["next_target_confirmed"] is True


def test_evaluate_freezes_groups_errors_by_variant_and_coverage():
    from scripts.evaluate_binance_impact_funding_forecasts import evaluate_freezes

    settlement = 1_797_379_200_000
    freeze = {
        "event_type": "binance_impact_funding_forecast_freeze",
        "cutoff_ms": settlement - 3_600_000,
        "cutoff_utc": "cutoff",
        "symbols": {
            "NVDA": {
                "next_funding_ms": settlement,
                "missing_capture_weight_fraction": 0.0,
                "observed_capture_weight_fraction": 0.1,
                "forecasts_bps": {"mechanism": 1.5, "persistence": 2.0},
            }
        },
    }
    realized = {settlement: {"NVDA": {"realized_stream_proxy_bps": 1.0, "realized_stream_proxy": 0.0001}}}
    out = evaluate_freezes([freeze], realized)
    evaluation = out["evaluations"][0]
    assert evaluation["coverage_class"] == "interval_files_complete"
    assert evaluation["forecasts"]["mechanism"]["error_bps"] == pytest.approx(0.5)
    metrics = {(row["variant"], row["coverage_class"], row["horizon_bucket"]): row for row in out["metrics"]}
    assert evaluation["horizon_bucket"] == "1h_to_2h"
    assert metrics[("mechanism", "interval_files_complete", "1h_to_2h")]["mae_bps"] == pytest.approx(0.5)
    assert metrics[("persistence", "interval_files_complete", "1h_to_2h")]["mae_bps"] == pytest.approx(1.0)
    assert "overlapping repeated freeze rows" in out["independence_note"]


def test_stream_proxy_target_confirmation_skips_stale_postboundary_rows(tmp_path):
    from scripts.evaluate_binance_impact_funding_forecasts import extract_settlement_stream_proxy

    settlement = 1_797_379_200_000
    path = tmp_path / "marks.jsonl"
    rows = [
        _mark_row(settlement - 500, 0.00012, settlement),
        _mark_row(settlement + 500, 0.00012, settlement),
        _mark_row(settlement + 1_500, 0.00001, settlement + 28_800_000),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = extract_settlement_stream_proxy([path], {"NVDA"}, settlement)
    assert out["NVDA"]["next_target_confirmed"] is True
    assert out["NVDA"]["first_post_next_funding_ms"] == settlement + 28_800_000


def test_stream_proxy_rejects_rows_targeting_earlier_settlement(tmp_path):
    from scripts.evaluate_binance_impact_funding_forecasts import extract_settlement_stream_proxy

    settlement = 1_797_379_200_000
    earlier = settlement - 28_800_000
    path = tmp_path / "marks.jsonl"
    rows = [_mark_row(settlement - 500, 0.00012, earlier)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = extract_settlement_stream_proxy([path], {"NVDA"}, settlement)
    assert "error" in out["NVDA"]


def test_evaluate_metrics_omit_nonfinite_constant_rate_correlations():
    from scripts.evaluate_binance_impact_funding_forecasts import evaluate_freezes

    settlement = 1_797_379_200_000
    freezes = []
    for step in range(3):
        freezes.append({
            "event_type": "binance_impact_funding_forecast_freeze",
            "cutoff_ms": settlement - 3_600_000 + step,
            "cutoff_utc": "cutoff",
            "symbols": {"NVDA": {"next_funding_ms": settlement, "forecasts_bps": {"mechanism": 1.0 + step * 1e-12}}},
        })
    realized = {settlement: {"NVDA": {"realized_stream_proxy_bps": 1.0, "realized_stream_proxy": 0.0001}}}
    out = evaluate_freezes(freezes, realized)
    json.dumps(out, allow_nan=False)


def test_evaluate_report_refuses_to_overwrite_mark_capture(tmp_path):
    from scripts.evaluate_binance_impact_funding_forecasts import main
    import sys as _sys

    settlement = 1_797_379_200_000
    freeze = tmp_path / "freeze.jsonl"
    mark = tmp_path / "mark.jsonl"
    freeze.write_text(json.dumps({"event_type": "binance_impact_funding_forecast_freeze", "cutoff_ms": 1, "symbols": {"NVDA": {"next_funding_ms": settlement, "forecasts_bps": {"x": 1}}}}) + "\n")
    mark.write_text(json.dumps(_mark_row(settlement - 500, 0.0001, settlement)) + "\n")
    argv = [
        "evaluate",
        "--freeze-state", str(freeze),
        "--mark-paths", str(mark),
        "--settlement-ms", str(settlement),
        "--out", str(mark),
    ]
    old = _sys.argv
    try:
        _sys.argv = argv
        with pytest.raises(ValueError, match="must not overwrite"):
            main()
    finally:
        _sys.argv = old


def test_iter_jsonl_skips_partial_trailing_line(tmp_path):
    path = tmp_path / "tape.jsonl"
    path.write_text('{"event":"depthUpdate","symbol":"NVDAUSDT"}\n{"event":"depthUpda')
    assert list(iter_jsonl([path])) == [{"event": "depthUpdate", "symbol": "NVDAUSDT"}]


def test_iter_jsonl_reads_gzip_hourly_file(tmp_path):
    import gzip

    path = tmp_path / "stream.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write('{"event":"depthUpdate","symbol":"NVDAUSDT"}\n')
    assert list(iter_jsonl([path])) == [{"event": "depthUpdate", "symbol": "NVDAUSDT"}]


def test_iter_jsonl_directory_ignores_zip_backups(tmp_path):
    import gzip
    import zipfile

    valid = tmp_path / "stream.jsonl.gz"
    with gzip.open(valid, "wt", encoding="utf-8") as handle:
        handle.write('{"event":"depthUpdate","symbol":"NVDAUSDT"}\n')
    with zipfile.ZipFile(tmp_path / "backup.jsonl.zip", "w") as archive:
        archive.writestr("backup.jsonl", '{"event":"depthUpdate"}\n')
    assert list(iter_jsonl([tmp_path])) == [{"event": "depthUpdate", "symbol": "NVDAUSDT"}]


def test_imn_snapshot_respects_cutoff_and_configured_fallback(tmp_path):
    from scripts.freeze_binance_impact_funding_forecast import load_latest_imn_map

    path = tmp_path / "snapshots.jsonl"
    rows = [
        {
            "event_type": "binance_leverage_bracket_snapshot_v0_1",
            "captured_ms": 1_000,
            "sha256": "old",
            "symbols": {"NVDAUSDT": {"imn_usd": 4_000.0}},
        },
        {
            "event_type": "binance_leverage_bracket_snapshot_v0_1",
            "captured_ms": 2_000,
            "sha256": "new",
            "symbols": {"NVDAUSDT": {"imn_usd": 10_000.0}, "SOXLUSDT": {"imn_usd": 10_000.0}},
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    imn, sha = load_latest_imn_map(path, {"NVDA"}, cutoff_ms=1_500)
    assert imn == {"NVDA": 4_000.0}
    assert sha == "old"
    imn, sha = load_latest_imn_map(path, {"NVDA"}, cutoff_ms=2_500)
    assert imn == {"NVDA": 10_000.0}
    assert sha == "new"


def test_freeze_partial_snapshot_uses_configured_fallback_for_missing_symbols(tmp_path):
    from scripts.freeze_binance_impact_funding_forecast import freeze_forecasts

    snapshot = tmp_path / "snapshot.jsonl"
    snapshot.write_text(json.dumps({
        "event_type": "binance_leverage_bracket_snapshot_v0_1",
        "captured_ms": 0,
        "sha256": "abc",
        "symbols": {"NVDAUSDT": {"imn_usd": 10_000.0}},
    }) + "\n")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    row = freeze_forecasts([empty], [empty], ["NVDA", "SOXL"], 1_000, imn_usd=7_500.0, leverage_snapshot_path=snapshot)
    assert row["imn_usd_by_symbol"] == {"NVDA": 10_000.0, "SOXL": 7_500.0}
    assert row["imn_snapshot_usd_by_symbol"] == {"NVDA": 10_000.0}


def test_cli_can_use_fixed_imn_without_snapshot(tmp_path, monkeypatch, capsys):
    import sys
    from scripts.freeze_binance_impact_funding_forecast import main

    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    state = tmp_path / "state.jsonl"
    depth.write_text("")
    marks.write_text("")
    monkeypatch.setattr(sys, "argv", [
        "freeze_binance_impact_funding_forecast.py",
        "--depth-paths", str(depth),
        "--mark-paths", str(marks),
        "--symbols", "NVDA",
        "--cutoff-ms", "1000",
        "--imn-usd", "7500",
        "--no-leverage-snapshot",
        "--state-out", str(state),
    ])
    assert main() == 0
    row = json.loads(capsys.readouterr().out)
    assert row["imn_usd"] == 7500.0
    assert row["imn_usd_by_symbol"] == {}
    assert row["imn_fallback_usd"] == 7500.0
