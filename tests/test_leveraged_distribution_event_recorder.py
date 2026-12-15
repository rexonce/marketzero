import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_distribution_event_recorder import proshares_rows, yahoo_rows


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_proshares_rows_sum_distribution_components(monkeypatch):
    payload = [{
        "CashDividendPerShare": 0.2,
        "LongTermCapGains": 0.3,
        "ShortTermCapGains": 0.1,
        "ReturnOfCapital": None,
        "SpecialPerShare": None,
        "OtherPerShare": None,
        "ExDate": "2026-12-23T00:00:00",
        "RecordDate": "2026-12-23T00:00:00",
        "PayableDate": "2026-12-30T00:00:00",
        "Symbol": "SQQQ",
    }]
    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.requests.get", lambda *a, **k: Response(payload))
    rows = proshares_rows("SQQQ", 2026, "2026-12-22T21:30:00+00:00", {"2026-12-23"})
    assert len(rows) == 1
    assert rows[0]["dividend_rate_usd"] == 0.6
    assert rows[0]["distribution_components_usd"]["cash_dividend"] == 0.2


def test_yahoo_rows_filters_target_ex_date(monkeypatch):
    payload = {"chart": {"result": [{"events": {"dividends": {
        "1": {"amount": 0.5, "date": 1798554600},
        "2": {"amount": 0.4, "date": 1782307800},
    }}}]}}
    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.requests.get", lambda *a, **k: Response(payload))
    rows = yahoo_rows("SOXS", "2026-12-28T21:30:00+00:00", {"2026-12-29"})
    assert len(rows) == 1
    assert rows[0]["ex_date"] == "2026-12-29"
    assert rows[0]["dividend_rate_usd"] == 0.5


def test_collect_rows_suppresses_rounded_yahoo_duplicate(monkeypatch):
    import scripts.leveraged_distribution_event_recorder as rec

    def fake_pro(symbol, year, captured, ex_dates):
        return [{"symbol": symbol, "ex_date": "2026-12-23", "dividend_rate_usd": 0.473413, "source": "proshares_official_distribution_api", "captured_utc": "2026-12-22T21:00:01+00:00"}]

    def fake_yahoo(symbol, captured, ex_dates):
        return [{"symbol": symbol, "ex_date": "2026-12-23", "dividend_rate_usd": 0.473, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-22T21:00:02+00:00"}]

    monkeypatch.setattr(rec, "proshares_rows", fake_pro)
    monkeypatch.setattr(rec, "yahoo_rows", fake_yahoo)
    rows = rec.collect_rows(["SQQQ"], {"2026-12-23"}, 2026)
    assert len(rows) == 1
    assert rows[0]["source"] == "proshares_official_distribution_api"
