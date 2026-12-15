import json
import subprocess
import sys

import pytest

from scripts.replay_binance_samevenue_live_shadow import replay_live_shadow


def write_stream_files(tmp_path, boundary_ms=1_797_379_200_000, include_boundary_quote=True):
    spot_path = tmp_path / "spot.jsonl"
    futures_path = tmp_path / "futures.jsonl"
    boundary = boundary_ms // 1000
    times = [boundary - 100, boundary - 50, boundary - 1, boundary + 1, boundary + 100]
    spot_rows = []
    futures_rows = []
    for sec in times:
        elapsed = sec - (boundary - 100)
        spot_mid = 100.0 + elapsed / 200.0
        perp_mid = 100.0 + elapsed / 400.0
        if include_boundary_quote or sec != boundary - 1:
            spot_rows.append({
                "ts": "x", "recv_ms": sec * 1000, "type": "spot_book_ticker",
                "symbols": {"NVDA": {"bid": spot_mid - 0.01, "ask": spot_mid + 0.01, "bid_qty": 1, "ask_qty": 1}},
            })
            futures_rows.append({
                "recv_unix": sec, "event": "bookTicker", "symbol": "NVDAUSDT",
                "data": {"b": str(perp_mid - 0.01), "a": str(perp_mid + 0.01), "B": "1", "A": "1"},
            })
        target = boundary_ms if sec < boundary else boundary_ms + 8 * 3_600_000
        futures_rows.append({
            "recv_unix": sec, "event": "markPriceUpdate", "symbol": "NVDAUSDT",
            "data": {"p": str(perp_mid), "i": str(perp_mid), "r": "0.0001" if sec < boundary else "0", "T": target},
        })
    spot_path.write_text("".join(json.dumps(row) + "\n" for row in spot_rows))
    futures_path.write_text("".join(json.dumps(row) + "\n" for row in futures_rows))
    return spot_path, futures_path


def test_live_shadow_values_fixed_quantity_carry_and_funding(tmp_path):
    spot_path, futures_path = write_stream_files(tmp_path)
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({
        "decision_boundary": "2026-12-15T12:00:00",
        "created_utc": "2026-12-15T11:00:00+00:00",
        "weights": {"NVDA": 1.0},
    }) + "\n")
    result = replay_live_shadow(decisions, [futures_path], [spot_path])
    nvda = result["symbols"]["NVDA"]
    assert nvda["price_pnl_bps_of_portfolio"] == pytest.approx(50.0)
    assert nvda["funding_pnl_bps_of_portfolio"] == pytest.approx(1.002475)
    assert nvda["total_pnl_bps_of_portfolio"] == pytest.approx(51.002475)
    assert len(nvda["funding_events"]) == 1
    assert result["portfolio"]["total_pnl_bps"] == pytest.approx(51.002475)


def test_live_shadow_weights_scale_portfolio_contribution(tmp_path):
    spot_path, futures_path = write_stream_files(tmp_path)
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({
        "decision_boundary": "2026-12-15T12:00:00",
        "created_utc": "2026-12-15T11:00:00+00:00",
        "portfolios": {"x": {"weights": {"NVDA": 0.25}}},
    }) + "\n")
    result = replay_live_shadow(decisions, [futures_path], [spot_path])
    assert result["portfolio"]["total_pnl_bps"] == pytest.approx(12.75061875)


def test_cli_refuses_to_overwrite_stream_capture(tmp_path):
    spot_path, futures_path = write_stream_files(tmp_path)
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({"decision_boundary": "b", "weights": {"NVDA": 1.0}}) + "\n")
    original = futures_path.read_text()
    completed = subprocess.run(
        [
            sys.executable, "scripts/replay_binance_samevenue_live_shadow.py",
            "--decisions", str(decisions),
            "--futures-paths", str(futures_path),
            "--spot-paths", str(spot_path),
            "--out", str(futures_path),
        ],
        cwd=str(__file__.split("/tests/")[0]), check=False, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert futures_path.read_text() == original



def test_replay_ignores_capture_before_frozen_activation(tmp_path):
    spot_path, futures_path = write_stream_files(tmp_path)
    activation_iso = "2026-12-16T00:00:01+00:00"
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({
        "decision_boundary": activation_iso,
        "created_utc": "2026-12-15T11:00:00+00:00",
        "weights": {"NVDA": 1.0},
    }) + "\n")
    result = replay_live_shadow(decisions, [futures_path], [spot_path])
    nvda = result["symbols"]["NVDA"]
    assert nvda["start_utc"] == "2026-12-16 00:00:01+00:00"
    assert nvda["funding_events"] == []


def test_quote_only_capture_values_price_without_crashing(tmp_path):
    spot_path, futures_path = write_stream_files(tmp_path)
    quote_rows = []
    for line in futures_path.read_text().splitlines():
        row = json.loads(line)
        if row["event"] == "bookTicker":
            quote_rows.append(line)
    futures_path.write_text("\n".join(quote_rows) + "\n")
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({"decision_boundary": "2026-12-15T12:00:00", "created_utc": "2026-12-15T11:00:00+00:00", "weights": {"NVDA": 1.0}}) + "\n")
    result = replay_live_shadow(decisions, [futures_path], [spot_path])
    assert result["symbols"]["NVDA"]["price_pnl_bps_of_portfolio"] == pytest.approx(50.0)
    assert result["symbols"]["NVDA"]["funding_events"] == []


def test_final_mark_need_not_share_a_quote_second(tmp_path):
    spot_path, futures_path = write_stream_files(tmp_path, include_boundary_quote=False)
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({"decision_boundary": "2026-12-15T12:00:00", "created_utc": "2026-12-15T11:00:00+00:00", "weights": {"NVDA": 1.0}}) + "\n")
    result = replay_live_shadow(decisions, [futures_path], [spot_path])
    events = result["symbols"]["NVDA"]["funding_events"]
    assert len(events) == 1
    assert events[0]["rate_bps"] == pytest.approx(1.0)


def test_cli_refuses_to_overwrite_capture_inside_input_directory(tmp_path):
    spot_path, futures_path = write_stream_files(tmp_path)
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir()
    moved = capture_dir / "futures.jsonl"
    moved.write_text(futures_path.read_text())
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({"decision_boundary": "b", "weights": {"NVDA": 1.0}}) + "\n")
    original = moved.read_text()
    completed = subprocess.run(
        [
            sys.executable, "scripts/replay_binance_samevenue_live_shadow.py",
            "--decisions", str(decisions),
            "--futures-paths", str(capture_dir),
            "--spot-paths", str(spot_path),
            "--out", str(moved),
        ],
        cwd=str(__file__.split("/tests/")[0]), check=False, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert moved.read_text() == original


def test_settlement_at_first_quote_second_is_not_credited(tmp_path):
    boundary = 1_797_379_200_000
    spot_path = tmp_path / "spot.jsonl"
    futures_path = tmp_path / "futures.jsonl"
    spot_rows = []
    futures_rows = []
    for offset in (400, 1_000):
        recv = boundary + offset
        mid = 100.0 + offset / 10000.0
        spot_rows.append({
            "ts": "x", "recv_ms": recv, "type": "spot_book_ticker",
            "symbols": {"NVDA": {"bid": mid - 0.01, "ask": mid + 0.01, "bid_qty": 1, "ask_qty": 1}},
        })
        futures_rows.append({
            "recv_unix": recv / 1000.0, "event": "bookTicker", "symbol": "NVDAUSDT",
            "data": {"b": str(mid - 0.01), "a": str(mid + 0.01), "B": "1", "A": "1"},
        })
    futures_rows.append({
        "recv_unix": (boundary - 100) / 1000.0, "event": "markPriceUpdate", "symbol": "NVDAUSDT",
        "data": {"p": "100", "i": "100", "r": "0.0001", "T": boundary},
    })
    spot_path.write_text("\n".join(json.dumps(row) for row in spot_rows) + "\n")
    futures_path.write_text("\n".join(json.dumps(row) for row in futures_rows) + "\n")
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({"decision_boundary": "2026-12-15T12:00:00", "created_utc": "2026-12-15T11:00:00+00:00", "weights": {"NVDA": 1.0}}) + "\n")
    result = replay_live_shadow(decisions, [futures_path], [spot_path])
    assert result["symbols"]["NVDA"]["funding_events"] == []
