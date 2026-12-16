from scripts.evaluate_multiplier_adjustment import evaluate_adjustment


def row(ms, value):
    return {"ms": ms, "captured_utc": str(ms), "ui_multiplier": value}


def test_evaluate_multiplier_adjustment_detects_increment():
    out = evaluate_adjustment([
        row(0, 1.0), row(60_000, 1.0), row(120_000, 1.01), row(180_000, 1.01),
    ], 100_000, post_window_ms=100_000)
    assert out["status"] == "complete"
    assert out["first_change_delay_secs"] == 20.0
    assert round(out["observed_increment_bp"], 6) == 100.0


def test_evaluate_multiplier_adjustment_is_fail_closed_without_change():
    out = evaluate_adjustment([row(0, 1.0), row(120_000, 1.0)], 100_000, post_window_ms=100_000)
    assert out["status"] == "no_multiplier_change_observed_in_post_window"
