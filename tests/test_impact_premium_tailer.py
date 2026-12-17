from scripts.impact_premium_tailer import impact_price, nearest_mark


def test_impact_price_is_fixed_dollar_vwap_across_levels():
    price, complete = impact_price([[100.0, 10.0], [90.0, 100.0]], 1500.0)
    assert complete
    assert abs(price - (1500.0 / (10.0 + 500.0 / 90.0))) < 1e-9


def test_impact_price_reports_incomplete_depth():
    price, complete = impact_price([], 1500.0)
    assert price is None
    assert not complete


def test_nearest_mark_uses_only_causal_prior_rows():
    marks = [(1000, 10.0), (2000, 11.0)]
    assert nearest_mark(marks, 1600) == 10.0
    assert nearest_mark(marks, 500) is None
    assert nearest_mark(marks, 3501) is None
