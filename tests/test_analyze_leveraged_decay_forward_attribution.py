from scripts.analyze_leveraged_decay_forward_attribution import attribution, in_us_regular_hours, realized_variance


def test_realized_variance_uses_demeaned_returns():
    returns = [{"log_return": 0.01}, {"log_return": -0.01}, {"log_return": 0.01}]
    assert round(realized_variance(returns), 10) == round(sum((x - 0.01 / 3) ** 2 for x in [0.01, -0.01, 0.01]), 10)


def test_attribution_separates_beta_residual_and_variance_term():
    lev = [(0, 100.0), (60_000, 101.0), (120_000, 102.0)]
    und = [(0, 100.0), (60_000, 101.0), (120_000, 102.0)]
    row = attribution(lev, und, 2.0)
    assert row["status"] == "ok"
    assert row["beta_adjusted_leveraged_residual_bp"] < 0.0
    assert row["short_residual_capture_bp"] > 0.0
    assert row["short_theoretical_variance_capture_bp"] >= 0.0
    assert "implied_financing_expense_tracking_residual_bp" in row


def test_attribution_uses_only_synchronized_timestamps():
    lev = [(0, 100.0), (60_000, 101.0), (120_000, 102.0)]
    und = [(0, 100.0), (120_000, 102.0)]
    row = attribution(lev, und, 2.0)
    assert row["status"] == "ok"
    assert row["observations"] == 2
    assert row["start_ms"] == 0
    assert row["end_ms"] == 120_000


def test_irregular_long_intervals_are_excluded_from_minute_variance():
    lev = [(0, 100.0), (60_000, 101.0), (300_000, 102.0), (360_000, 103.0)]
    und = [(0, 100.0), (60_000, 101.0), (300_000, 102.0), (360_000, 103.0)]
    row = attribution(lev, und, 2.0)
    assert row["minute_return_count"] == 2
    assert row["minute_return_coverage_ratio"] == 2 / 3


def test_us_regular_hours_follow_dst_and_weekends():
    from datetime import datetime, timezone
    def ms(year, month, day, hour, minute):
        return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)
    assert in_us_regular_hours(ms(2026, 7, 6, 14, 30))
    assert in_us_regular_hours(ms(2026, 12, 17, 15, 0))
    assert not in_us_regular_hours(ms(2026, 7, 5, 14, 30))
    assert not in_us_regular_hours(ms(2026, 12, 25, 15, 0))
