from scripts.replay_leveraged_distribution_decisions import replay_policy_decisions


def test_replay_policy_decisions_skips_cash_and_future_exits(tmp_path):
    decisions = [
        {
            "freeze_type": "leveraged_distribution_policy_decision",
            "decision": "cash",
            "event_key": "AAA|2026-12-23",
            "decision_time_utc": "2026-12-23T00:00:00+00:00",
        },
        {
            "freeze_type": "leveraged_distribution_policy_decision",
            "decision": "enter",
            "event_key": "AAA|2026-12-23",
            "decision_time_utc": "2026-12-23T00:00:00+00:00",
        },
    ]
    shadows = [{
        "freeze_type": "leveraged_distribution_announcement_reaction_shadow",
        "event_key": "AAA|2026-12-23",
        "symbol": "AAA",
        "perp_symbol": "AAAUSDT",
        "ex_date": "2026-12-23",
        "reference_time_utc": "2026-12-23T01:00:00+00:00",
    }]
    out = replay_policy_decisions(decisions, shadows, [], tmp_path, tmp_path, None, now_ms=1_766_534_400_000)
    assert out == []
