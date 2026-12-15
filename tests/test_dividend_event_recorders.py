import datetime as dt
import json

from scripts.download_nasdaq_dividend_calendar import fetch_dividend_calendar, parse_us_date
from scripts.hyperliquid_xyz_metrics_recorder import collect_xyz_contexts, normalize_context


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_xyz_context_normalization_preserves_margin_and_prices():
    row = normalize_context(
        {"name": "xyz:AVGO", "szDecimals": 2, "maxLeverage": 10, "marginTableId": 10, "marginMode": "noCross", "onlyIsolated": True},
        {
            "funding": "0.00000625", "premium": "0.0001", "oraclePx": "356.1",
            "markPx": "356.2", "midPx": "356.15", "impactPxs": ["356.0", "356.3"],
            "openInterest": "100", "dayNtlVlm": "2000", "dayBaseVlm": "5", "prevDayPx": "350",
        },
    )
    assert row["coin"] == "xyz:AVGO"
    assert row["funding_1h"] == 0.00000625
    assert row["impact_bid"] == 356.0
    assert row["impact_ask"] == 356.3
    assert row["margin_mode"] == "noCross"
    assert row["only_isolated"] is True


def test_collect_xyz_contexts_uses_xyz_dex(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append(json)
        return FakeResponse([
            {"universe": [{"name": "xyz:AVGO", "szDecimals": 2}]},
            [{"funding": "0.1", "oraclePx": "10"}],
        ])

    monkeypatch.setattr("scripts.hyperliquid_xyz_metrics_recorder.requests.post", fake_post)
    snapshot = collect_xyz_contexts()
    assert calls[0]["dex"] == "xyz"
    assert snapshot["assets"][0]["coin"] == "xyz:AVGO"
    assert snapshot["assets"][0]["funding_1h"] == 0.1


def test_nasdaq_calendar_rows_are_normalized(monkeypatch):
    def fake_get(url, params, headers, timeout):
        assert params["date"] == "2026-12-21"
        return FakeResponse({"data": {"calendar": {"rows": [{
            "companyName": "Broadcom Inc. Common Stock",
            "symbol": "AVGO",
            "dividend_Ex_Date": "12/21/2026",
            "payment_Date": "12/31/2026",
            "record_Date": "12/21/2026",
            "dividend_Rate": 0.72,
            "indicated_Annual_Dividend": 2.88,
            "announcement_Date": "12/07/2026",
        }]}}})

    monkeypatch.setattr("scripts.download_nasdaq_dividend_calendar.requests.get", fake_get)
    rows = fetch_dividend_calendar(dt.date(2026, 12, 21))
    assert rows == [{
        "symbol": "AVGO",
        "company_name": "Broadcom Inc. Common Stock",
        "ex_date": "2026-12-21",
        "payment_date": "2026-12-31",
        "record_date": "2026-12-21",
        "announcement_date": "2026-12-07",
        "dividend_rate_usd": 0.72,
        "indicated_annual_dividend_usd": 2.88,
    }]


def test_parse_us_date_empty_is_none():
    assert parse_us_date("") is None
    assert parse_us_date(None) is None
