from scripts.analyze_leveraged_decay_forward_attribution import attribution, realized_variance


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
