import json
import subprocess
import sys

import pytest

from scripts.replay_binance_samevenue_live_shadow import replay_live_shadow


def write_stream_files(tmp_path, boundary_ms=1_797_379_200_000):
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
