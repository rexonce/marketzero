from scripts.freeze_leveraged_distribution_decisions import freeze_decisions


def test_policy_decision_is_two_hours_before_reference_and_exit_is_24h_after_entry(tmp_path):
    shadow = [{
        "freeze_type": "leveraged_distribution_announcement_reaction_shadow",
        "event_key": "SQQQ|2026-12-23",
        "symbol": "SQQQ",
        "spot_symbol": "SQQQB",
        "perp_symbol": "SQQQUSDT",
        "ex_date": "2026-12-23",
        "reference_time_utc": "2026-12-23T01:00:00+00:00",
    }]
    rows = freeze_decisions(
        shadow,
        [],
        [],
        tmp_path / "futures",
        tmp_path / "spot",
        "2026-12-23",
        now_ms=1_800_000_000_000_000,
    )
    assert len(rows) == 1
    assert rows[0]["decision_time_utc"] == "2026-12-22T23:00:00+00:00"
    assert rows[0]["exit_time_utc"] == "2026-12-23T23:00:00+00:00"
    assert rows[0]["decision"] == "cash"
    assert rows[0]["fail_closed"] is True
