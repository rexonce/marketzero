import json

import pandas as pd
import pytest

from scripts.replay_crossvenue_carry_shadow import replay_decision


def write_frame(tmp_path):
    times = pd.date_range("2026-12-16 00:00", periods=12, freq="h", tz="UTC")
    rows = []
    for ts in times:
        rows.append({"ts": str(ts), "assets": [{"symbol": "MUUSDT", "okx_mid": 100.0, "hl_mid": 100.0, "cross_basis_bps": 0.0}]})
    path = tmp_path / "snapshots.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def write_funding(root, okx_rate=0.001, hl_rate=0.0001):
    (root / "okx_equity_commodity_funding_full").mkdir(parents=True)
    (root / "hyperliquid_funding").mkdir(parents=True)
    okx_times = pd.date_range("2026-12-16 08:00", periods=1, freq="8h", tz="UTC")
    pd.DataFrame({"calc_time": okx_times.strftime("%Y-%m-%d %H:%M:%S"), "last_funding_rate": okx_rate}).to_csv(
        root / "okx_equity_commodity_funding_full" / "muusdt_funding.csv", index=False
    )
    hl_times = pd.date_range("2026-12-16 01:00", periods=11, freq="h", tz="UTC")
    pd.DataFrame({"time": hl_times.strftime("%Y-%m-%d %H:%M:%S"), "funding_rate": hl_rate}).to_csv(
        root / "hyperliquid_funding" / "xyz_mu_funding.csv", index=False
    )


def test_replay_exact_funding_signs_and_fixed_unit_price():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_frame(root)
        write_funding(root)
        decision = {"decision_boundary": "2026-12-16T00:00:00", "positions": {"MU": {"weight": 0.25, "direction": "long_okx_short_hl"}}}
        # Build a snapshots dataframe through the file loader path semantics.
        from scripts.replay_crossvenue_carry_shadow import load_snapshots

        result = replay_decision(decision, load_snapshots(root / "snapshots.jsonl"), root, pd.Timestamp("2026-12-16 11:00", tz="UTC"))
        row = result["positions"][0]
        assert row["complete"] is True
        assert row["price_cash"] == 0.0
        # q=0.0025 units. Long OKX pays 0.001 at 08:00; short HL receives
        # 0.0001 at each of 01:00 through 11:00 inclusive.
        assert row["funding_cash"] == pytest.approx(-0.0025 * 100.0 * 0.001 + 11 * 0.0025 * 100.0 * 0.0001)
        assert result["portfolio"]["complete"] is True


def test_missing_funding_makes_replay_incomplete():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_frame(root)
        decision = {"decision_boundary": "2026-12-16T00:00:00", "positions": {"MU": {"weight": 0.25, "direction": "long_okx_short_hl"}}}
        from scripts.replay_crossvenue_carry_shadow import load_snapshots

        result = replay_decision(decision, load_snapshots(root / "snapshots.jsonl"), root, pd.Timestamp("2026-12-16 01:30", tz="UTC"))
        assert result["positions"][0]["complete"] is False
        assert result["portfolio"]["complete"] is False
