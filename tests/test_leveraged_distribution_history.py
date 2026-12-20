from scripts.analyze_leveraged_distribution_history import (
    attach_yields,
    covered_years,
    post_event_share_conversion_factor,
    price_history_start,
    yahoo_splits,
    prior_close,
    summarize,
)


def test_prior_close_uses_strictly_earlier_contemporaneous_close():
    closes = {"2026-09-22": 33.77, "2026-09-23": 31.0}
    assert prior_close(closes, "2026-09-23") == ("2026-09-22", 33.77)


def test_attach_yields_computes_gross_and_net70():
    events = [{
        "symbol": "SQQQ",
        "ex_date": "2026-09-23",
        "distribution_amount_usd": 0.473413,
        "distribution_components_usd": {"cash_dividend": 0.473413},
    }]
    rows = attach_yields(events, {"2026-09-22": 33.77}, "2026-01-01", "2026-12-31")
    assert round(rows[0]["gross_distribution_yield_bp"], 1) == 140.2
    assert round(rows[0]["net70_distribution_yield_bp"], 1) == 98.1


def test_summary_counts_income_and_capital_gain_separately():
    rows = [
        {"gross_distribution_yield_bp": 10.0, "distribution_components_usd": {"cash_dividend": 1.0}},
        {"gross_distribution_yield_bp": 20.0, "distribution_components_usd": {"short_term_capital_gain": 1.0}},
    ]
    row = summarize("MUU", rows, "2026-12-16T00:00:00Z")
    assert row["event_count"] == 2
    assert row["income_event_count"] == 1
    assert row["capital_gain_event_count"] == 1
    assert row["gross_yield_median_bp"] == 15.0



def test_reverse_split_adjustment_preserves_original_share_unit_yield():
    events = [{
        "symbol": "SOXS",
        "ex_date": "2025-03-25",
        "distribution_amount_usd": 0.18461,
        "distribution_components_usd": {"cash_dividend": 0.18461},
    }]
    splits = [
        {"ex_date": "2026-03-05", "share_conversion_factor": 0.05},
        {"ex_date": "2026-07-15", "share_conversion_factor": 0.1},
    ]
    rows = attach_yields(events, {"2025-03-24": 4550.0}, "2025-01-01", "2026-12-31", splits)
    assert abs(rows[0]["post_event_share_conversion_factor"] - 0.005) < 1e-12
    assert round(rows[0]["split_adjusted_distribution_amount_usd"], 3) == 36.922
    assert round(rows[0]["gross_distribution_yield_bp"], 1) == 81.1


def test_post_event_share_conversion_factor_excludes_same_day_split():
    splits = [{"ex_date": "2026-03-05", "share_conversion_factor": 0.05}]
    assert post_event_share_conversion_factor("2026-03-05", splits) == 1.0
    assert post_event_share_conversion_factor("2026-03-04", splits) == 0.05



def test_covered_years_includes_every_year_in_requested_range():
    assert covered_years("2025-01-01", "2026-12-31") == [2025, 2026]



def test_price_history_start_includes_prior_close_lookback():
    assert price_history_start("2026-01-01") == "2025-11-27"



def test_proshares_amounts_are_not_split_adjusted_twice():
    events = [{
        "symbol": "TQQQ",
        "ex_date": "2025-09-24",
        "distribution_amount_usd": 0.048906,
        "distribution_components_usd": {"cash_dividend": 0.048906},
        "source": "proshares_official_distribution_api",
    }]
    splits = [{"ex_date": "2025-11-20", "share_conversion_factor": 2.0}]
    rows = attach_yields(events, {"2025-09-23": 40.0}, "2025-01-01", "2026-12-31", splits)
    assert rows[0]["split_adjusted_distribution_amount_usd"] == 0.048906
    assert rows[0]["issuer_amount_share_unit_basis"] == "issuer_split_adjusted"
    assert round(rows[0]["gross_distribution_yield_bp"], 1) == 12.2



def test_yahoo_splits_returns_empty_when_symbol_has_no_prelaunch_data(monkeypatch):
    class Response:
        status_code = 400
        text = "{\"chart\":{\"error\":{\"description\":\"Data doesn't exist for startDate\"}}}"

        def raise_for_status(self):
            raise AssertionError("prelaunch 400 should be handled")

    monkeypatch.setattr("scripts.analyze_leveraged_distribution_history.requests.get", lambda *args, **kwargs: Response())
    assert yahoo_splits("MUU", "2023-01-01", "2023-12-31") == []
