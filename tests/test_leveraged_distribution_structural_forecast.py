from scripts.freeze_leveraged_distribution_structural_forecast import (
    latest_public_filing,
    parse_nport_xml,
    structural_forecast,
    trailing_distribution_yield_pct,
    utc_ms,
)


def nport_fixture():
    return """<DOCUMENT><XML>
<edgarSubmission xmlns="http://www.sec.gov/edgar/nport">
  <genInfo><seriesName>Fund</seriesName><seriesId>S000000001</seriesId><repPdEnd>2026-12-31</repPdEnd><repPdDate>2026-08-31</repPdDate></genInfo>
  <fundInfo><netAssets>1000000</netAssets></fundInfo>
  <invstOrSecs>
    <invstOrSec><title>U.S. Treasury Bills</title><pctVal>80</pctVal><assetCat>STIV</assetCat></invstOrSec>
    <invstOrSec><title>Treasury Bill 0% 1/15/2027</title><pctVal>5</pctVal><assetCat>DBT</assetCat></invstOrSec>
    <invstOrSec><title>ProShares GENIUS Money Market ETF</title><pctVal>70</pctVal></invstOrSec>
    <invstOrSec><title>Equity</title><pctVal>20</pctVal><assetCat>EC</assetCat></invstOrSec>
    <invstOrSec><title>Swap</title><pctVal>-10</pctVal><assetCat>DO</assetCat><derivativeInfo><swapDeriv>
      <floatingRecDesc floatingRtIndex="OBFR01" floatingRtSpread="5.0" />
      <floatingPmntDesc floatingRtIndex="Total Return Swap Contract" floatingRtSpread="0" />
      <notionalAmt>-3000000</notionalAmt>
    </swapDeriv></derivativeInfo></invstOrSec>
  </invstOrSecs>
</edgarSubmission>
</XML></DOCUMENT>"""


def test_parse_nport_collateral_and_financing_terms():
    row = parse_nport_xml(nport_fixture())
    assert row["report_period_end"] == "2026-08-31"
    assert row["fiscal_year_end"] == "2026-12-31"
    assert row["cashlike_pct_nav"] == 155.0
    assert row["equity_pct_nav"] == 20.0
    assert row["derivative_pct_nav"] == -10.0
    assert row["gross_swap_notional_pct_nav"] == 300.0
    assert row["financing_receive_notional_pct_nav"] == 300.0
    assert row["financing_receive_weighted_spread_pct"] == 5.0


def test_structural_forecast_uses_collateral_and_expense_not_swap_financing():
    nport = {
        "cashlike_pct_nav": 100.0,
        "equity_pct_nav": 0.0,
        "financing_receive_notional_pct_nav": 300.0,
        "financing_receive_weighted_spread_pct": 5.0,
        "financing_pay_notional_pct_nav": 0.0,
    }
    row = structural_forecast(nport, short_rate_pct=4.0, proxy_yield_pct=0.0, expense_pct=1.0)
    assert row["cash_collateral_gross_qtr_pct_nav"] == 1.0
    assert row["expense_qtr_pct_nav"] == 0.25
    assert row["structural_distribution_yield_bp"] == 75.0
    assert row["diagnostic_swap_financing_receive_qtr_pct_nav"] == 6.75


def test_structural_forecast_supports_monthly_distribution_frequency():
    nport = {"cashlike_pct_nav": 120.0, "equity_pct_nav": 0.0}
    row = structural_forecast(nport, short_rate_pct=4.0, proxy_yield_pct=0.0, expense_pct=1.2, periods_per_year=12)
    assert abs(row["cash_collateral_gross_period_pct_nav"] - 0.4) < 1e-12
    assert abs(row["expense_period_pct_nav"] - 0.1) < 1e-12
    assert abs(row["structural_distribution_yield_bp"] - 30.0) < 1e-9
    assert row["distribution_periods_per_year"] == 12


def test_latest_public_filing_requires_prior_calendar_day():
    rows = [
        {"filed": "2026-12-15", "period": "2026-08-31", "accession": "new"},
        {"filed": "2026-12-14", "period": "2026-05-31", "accession": "old"},
    ]
    assert latest_public_filing(rows, utc_ms("2026-12-15T23:00:00Z"))["accession"] == "old"
    assert latest_public_filing(rows, utc_ms("2026-12-16T00:00:00Z"))["accession"] == "new"


def test_trailing_distribution_yield_uses_pre_ex_price():
    day = 86_400
    asof = 200 * day
    chart = {
        "timestamp": [90 * day, 100 * day, 150 * day],
        "indicators": {"quote": [{"close": [50.0, 100.0, 200.0]}]},
        "events": {"dividends": {"a": {"amount": 1.0, "date": 100 * day}, "future": {"amount": 100.0, "date": asof + day}}},
    }
    assert trailing_distribution_yield_pct(chart, asof) == 2.0
