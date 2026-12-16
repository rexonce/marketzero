import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_distribution_event_recorder import direxion_rows, graniteshares_rows, proshares_rows, tradr_rows, yahoo_rows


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



def test_direxion_rows_capture_official_distribution_components(monkeypatch):
    payload = {"funds": [{"Ticker": "MUU", "Distributions": [{
        "IncomeDividend": 0,
        "ShortTermCapitalGain": 0.49981,
        "LongTermCapitalGain": None,
        "ReturnOfCapital": None,
        "ExDate": "12102026",
        "RecordDate": "12102026",
        "PayDate": "12172026",
    }]}]}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.requests.get", lambda *a, **k: Response())
    rows = direxion_rows("MUU", "2026-12-11T00:00:00+00:00", {"2026-12-10"})
    assert len(rows) == 1
    assert rows[0]["source"] == "direxion_official_funds_api"
    assert rows[0]["ex_date"] == "2026-12-10"
    assert rows[0]["payment_date"] == "2026-12-17"
    assert rows[0]["dividend_rate_usd"] == 0.49981
    assert rows[0]["distribution_components_usd"]["short_term_capital_gain"] == 0.49981


def test_graniteshares_rows_skip_null_amounts_but_capture_explicit_zero(monkeypatch):
    payload = [
        {"ExDate": "2026-12-29", "RecordDate": "2026-12-29", "PayDate": "2026-12-31", "Income": None, "ShortGain": None, "LongGain": None, "Return": None},
        {"ExDate": "2026-12-29", "RecordDate": "2026-12-29", "PayDate": "2026-12-31", "Income": 0.0, "ShortGain": 0.0, "LongGain": 0.0, "Return": 0.0},
    ]

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.requests.get", lambda *a, **k: Response())
    rows = graniteshares_rows("INTW", "2026-12-28T00:00:00+00:00", {"2026-12-29"})
    assert len(rows) == 1
    assert rows[0]["dividend_rate_usd"] == 0.0
    assert rows[0]["source"] == "graniteshares_official_distribution_api"


def test_tradr_rows_capture_numeric_capgain_components(monkeypatch):
    class Response:
        content = b"pdf"

        def raise_for_status(self):
            pass

    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.requests.get", lambda *a, **k: Response())
    monkeypatch.setattr(
        "scripts.leveraged_distribution_event_recorder.tradr_pdf_text",
        lambda content: "As of 12/15/2026\nSNXX Tradr 2X Long SNDK Daily ETF 12/28/2026 12/28/2026 12/31/2026 $0.10 $1.20 $0.00 Final\n",
    )
    rows = tradr_rows("SNXX", "2026-12-20T00:00:00+00:00", {"2026-12-28"})
    assert len(rows) == 1
    assert rows[0]["dividend_rate_usd"] == 1.3
    assert rows[0]["distribution_components_usd"]["short_term_capital_gain"] == 1.2
    assert rows[0]["amount_status"] == "final"
    assert rows[0]["notice_asof_date"] == "2026-12-15"
    assert rows[0]["source"] == "tradr_official_capgains_pdf"


def test_tradr_rows_skip_tbd_amounts(monkeypatch):
    class Response:
        content = b"pdf"

        def raise_for_status(self):
            pass

    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.requests.get", lambda *a, **k: Response())
    monkeypatch.setattr(
        "scripts.leveraged_distribution_event_recorder.tradr_pdf_text",
        lambda content: "As of 12/15/2026\nSNXX Tradr 2X Long SNDK Daily ETF 12/28/2026 12/28/2026 12/31/2026 TBD TBD TBD Estimated\n",
    )
    rows = tradr_rows("SNXX", "2026-12-20T00:00:00+00:00", {"2026-12-28"})
    assert len(rows) == 1
    assert rows[0]["dividend_rate_usd"] is None
    assert rows[0]["amount_status"] == "estimated"
    assert rows[0]["raw_pdf_sha256"]


def test_collect_rows_always_records_endpoint_scan_status(monkeypatch):
    from scripts.leveraged_distribution_event_recorder import collect_rows

    def empty(*args, **kwargs):
        return []

    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.proshares_rows", empty)
    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.direxion_rows", empty)
    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.graniteshares_rows", empty)
    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.tradr_rows", empty)
    monkeypatch.setattr("scripts.leveraged_distribution_event_recorder.yahoo_rows", empty)
    rows = collect_rows(["SQQQ"], {"2026-12-23"}, 2026)
    status = next(row for row in rows if row.get("event_type") == "distribution_recorder_scan_status")
    assert {"proshares", "yahoo"} == {row["source"] for row in status["endpoint_results"]}
    assert all(row["status"] == "ok" for row in status["endpoint_results"])
    assert any(row.get("event_type") == "distribution_recorder_heartbeat" for row in rows)
