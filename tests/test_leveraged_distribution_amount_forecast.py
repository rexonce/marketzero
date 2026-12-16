import math

from scripts.freeze_leveraged_distribution_amount_forecast import forecast_symbol, scheduled_distribution_rows, utc_ms, weighted_median


def chart_fixture():
    return {
        "timestamp": [1700000000, 1710000000, 1720000000, 1730000000, 1740000000, 1750000000],
        "indicators": {"quote": [{"close": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]}]},
        "events": {
            "dividends": {
                "a": {"amount": 1.0, "date": 1711324800},  # 2024-03-25
                "b": {"amount": 0.5, "date": 1719273600},  # 2024-06-25
                "c": {"amount": 2.0, "date": 1727222400},  # 2024-09-25
                "d": {"amount": 3.0, "date": 1730332800},  # non-quarterly special
            },
            "splits": {},
        },
    }


def test_weighted_median():
    assert weighted_median([1, 2, 100], [1, 1, 1]) == 2
    assert weighted_median([1, 2, 100], [1, 1, 0.1]) == 2


def test_scheduled_rows_exclude_nonquarterly_and_future():
    chart = chart_fixture()
    rows = scheduled_distribution_rows(chart, 1735000000, 12)
    assert [row["amount_usd"] for row in rows] == [1.0, 0.5, 2.0]
    assert all(row["yield_bp"] in {50.0, 100.0, 200.0} for row in rows)


def test_forecast_is_zero_without_scheduled_evidence():
    chart = {"timestamp": [], "indicators": {"quote": [{"close": []}]}, "events": {"dividends": {}, "splits": {}}}
    row = forecast_symbol(chart, "UVXY", "2026-12-23", 1735000000)
    assert row["forecast_distribution_yield_bp"] == 0.0
    assert row["confidence"] == "no_evidence"
    assert not math.isnan(row["net_70pct_forecast_yield_bp"])


def test_forecast_excludes_the_target_event_payout_even_after_ex_date():
    chart = chart_fixture()
    chart["events"]["dividends"]["target"] = {"amount": 10.0, "date": 1735000000}
    row = forecast_symbol(chart, "TEST", "2024-12-23", 1735000001)
    assert all(obs["amount_usd"] != 10.0 for obs in row["trailing_observations"])


def test_naive_asof_is_interpreted_as_utc():
    assert utc_ms("2026-12-16T00:00:00") == 1797379200000
