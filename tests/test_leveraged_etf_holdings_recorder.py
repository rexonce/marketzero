import pytest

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


def test_proshares_net_assets_inferred_from_signed_target_exposure():
    text = """PORTFOLIO HOLDINGS INFORMATION,,,,
AS OF 12/15/2026,,,,
,,,,
Fund Ticker, Fund Name, Security Ticker, Security Sedol, Security Description, Coupon, Maturity Date, Shares/Contracts, Exposure Value (Notional + G/L), Market Value
"TQQQ","ProShares UltraPro QQQ","","","NASDAQ 100 Index SWAP Bank",,,1,240,
"TQQQ","ProShares UltraPro QQQ","AAPL","x","APPLE INC",,,1,60,60
"TQQQ","ProShares UltraPro QQQ","","","TREASURY BILL",,,1,,90
"""
    row = parse_proshares("TQQQ", text, 3.0)
    assert row["net_assets_inferred_usd"] == pytest.approx(100.0)
    assert row["signed_exposure_ratio"] == pytest.approx(3.0)
    assert row["assets_to_inferred_nav_ratio"] == pytest.approx(1.5)
    assert row["signed_swap_exposure_usd"] == pytest.approx(240.0)
    assert row["direct_equity_market_value_usd"] == pytest.approx(60.0)
