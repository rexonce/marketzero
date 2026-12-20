import pytest

import scripts.leveraged_etf_holdings_recorder as recorder
from scripts.leveraged_etf_holdings_recorder import parse_direxion, parse_proshares


def test_direxion_net_assets_use_holdings_percent_not_collateral_sum():
    text = """Direxion Daily Test Bull 2X ETF
MUU
Shares Outstanding:1000


"TradeDate","AccountTicker","StockTicker","SecurityDescription","Shares","Price","MarketValue","Cusip","HoldingsPercent"
"12/16/2026 12:00:00 AM","MUU","","CASH COLLATERAL","150","1","150","X","150.0000000000"
"12/16/2026 12:00:00 AM","MUU","MU","MICRON","1","20","20","Y","20.0000000000"
"12/16/2026 12:00:00 AM","MUU","","MU SWAP ASSET LEG","1","170","170","Z","170.0000000000"
"""
    row = parse_direxion("MUU", text)
    assert row["net_assets_usd"] == pytest.approx(100.0)
    assert row["holdings_assets_sum_not_net_usd"] == pytest.approx(170.0)
    assert row["signed_total_exposure_ratio"] == pytest.approx(1.9)
    assert row["nav_per_share_est"] == pytest.approx(0.1)


def test_proshares_direct_equity_counts_as_exposure_and_iqmm_is_cashlike():
    text = """PORTFOLIO HOLDINGS INFORMATION,,,,
AS OF 12/15/2026,,,,
,,,,
Fund Ticker, Fund Name, Security Ticker, Security Sedol, Security Description, Coupon, Maturity Date, Shares/Contracts, Exposure Value (Notional + G/L), Market Value
"TQQQ","ProShares UltraPro QQQ","","","NASDAQ 100 Index SWAP Bank",,,1,240,
"TQQQ","ProShares UltraPro QQQ","AAPL","x","APPLE INC",,,1,,60
"TQQQ","ProShares UltraPro QQQ","IQMM","x","PROSHARES GENIUS MNY MKT ETF",,,1,,80
"TQQQ","ProShares UltraPro QQQ","","","TREASURY BILL",,,1,,10
"TQQQ","ProShares UltraPro QQQ","","","Net Other Assets (Liabilities)",,,-50,,-50
"""
    row = parse_proshares("TQQQ", text, 3.0)
    assert row["net_assets_usd"] == pytest.approx(100.0)
    assert row["signed_exposure_usd"] == pytest.approx(300.0)
    assert row["signed_exposure_ratio"] == pytest.approx(3.0)
    assert row["target_leverage_validation_error_x"] == pytest.approx(0.0)
    assert row["direct_equity_market_value_usd"] == pytest.approx(60.0)
    assert row["cashlike_market_value_usd"] == pytest.approx(90.0)


def test_proshares_money_market_exposure_column_is_not_vix_exposure():
    text = """PORTFOLIO HOLDINGS INFORMATION,,,,
AS OF 12/15/2026,,,,
,,,,
Fund Ticker, Fund Name, Security Ticker, Security Sedol, Security Description, Coupon, Maturity Date, Shares/Contracts, Exposure Value (Notional + G/L), Market Value
"UVXY","ProShares Ultra VIX Short-Term Futures ETF","","","CBOE VIX FUTURE Jan27",,,1,150,
"UVXY","ProShares Ultra VIX Short-Term Futures ETF","","","PROSHARES GENIUS MNY MKT ETF",,,1,53,
"UVXY","ProShares Ultra VIX Short-Term Futures ETF","","","Net Other Assets (Liabilities)",,,100,,100
"""
    row = parse_proshares("UVXY", text, 1.5)
    assert row["net_assets_usd"] == pytest.approx(100.0)
    assert row["signed_exposure_usd"] == pytest.approx(150.0)
    assert row["signed_exposure_ratio"] == pytest.approx(1.5)
    assert row["cashlike_market_value_usd"] == pytest.approx(0.0)


def test_one_shot_append_failure_returns_nonzero(monkeypatch, tmp_path):
    row = {"symbols": {}, "sha256": "x"}
    monkeypatch.setattr(recorder, "collect_snapshot", lambda *args, **kwargs: row)

    def fail_append(path, row):
        raise OSError("disk full")

    monkeypatch.setattr(recorder, "append_jsonl", fail_append)
    monkeypatch.setattr("sys.argv", ["recorder", "--out", str(tmp_path / "out.jsonl")])
    assert recorder.main() == 1
