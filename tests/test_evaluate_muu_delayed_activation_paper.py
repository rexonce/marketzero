from scripts.evaluate_muu_delayed_activation_paper import evaluate, parse_ms


def test_closed_rwa_venue_arm_is_not_scored_as_executable():
    activation = parse_ms("2026-12-17T01:00:00Z")
    target = activation + 60_000
    paper = {
        "symbol": "MUU",
        "freeze_utc": "2026-12-16T22:00:00Z",
        "design": {"notional_usd_per_leg": 1000.0},
        "hypothetical_fills": {
            "spot_buy": {"quantity": 70.0, "filled_usd": 1000.0},
            "perp_short": {"quantity": 70.0, "filled_usd": 1000.0},
        },
    }
    withdrawal = {"hypothetical_raw_withdrawal_units": 69.0, "current_ui_multiplier_m0": 1.0}
    policy = {
        "activation_utc": "2026-12-17T01:00:00Z",
        "evaluation_offsets_after_activation_secs": [60],
        "exit_execution_rules": {"fixed_roundtrip_fee_bp": 28.0},
    }
    spot = [{"type": "spot_depth20", "recv_ms": target - 100, "bids": [["14.0", "1000.0"]], "asks": [["14.1", "1000.0"]]}]
    perp = [{"event": "depthUpdate", "recv_unix": (target - 100) / 1000, "data": {"b": [["14.0", "1000.0"]], "a": [["14.1", "1000.0"]]}}]
    rwa = [{
        "recv_ms": target - 100,
        "dynamic": {"MUU": {"shares_multiplier": 1.01, "open_state": False, "reason_code": "POSTMARKET_CLOSED"}},
    }]
    out = evaluate(paper, withdrawal, policy, spot, perp, [], rwa, target)
    assert out["arms"][0]["status"] == "venue_closed_non_executable"
    assert out["arms"][0]["rwa_trading_state"]["reason_code"] == "POSTMARKET_CLOSED"


def test_stale_closed_state_is_not_used_after_scheduled_reopen():
    activation = parse_ms("2026-12-17T01:00:00Z")
    target = activation + 300_000
    paper = {
        "symbol": "MUU",
        "freeze_utc": "2026-12-16T22:00:00Z",
        "design": {"notional_usd_per_leg": 1000.0},
        "hypothetical_fills": {
            "spot_buy": {"quantity": 70.0, "filled_usd": 1000.0},
            "perp_short": {"quantity": 70.0, "filled_usd": 1000.0},
        },
    }
    withdrawal = {"hypothetical_raw_withdrawal_units": 69.0, "current_ui_multiplier_m0": 1.0}
    policy = {
        "activation_utc": "2026-12-17T01:00:00Z",
        "evaluation_offsets_after_activation_secs": [300],
        "exit_execution_rules": {"fixed_roundtrip_fee_bp": 28.0},
    }
    spot = [{"type": "spot_depth20", "recv_ms": target - 100, "bids": [["14.0", "1000.0"]], "asks": [["14.1", "1000.0"]]}]
    perp = [{"event": "depthUpdate", "recv_unix": (target - 100) / 1000, "data": {"b": [["14.0", "1000.0"]], "a": [["14.1", "1000.0"]]}}]
    rwa = [{
        "recv_ms": target - 100,
        "dynamic": {"MUU": {
            "shares_multiplier": 1.01,
            "open_state": False,
            "reason_code": "POSTMARKET_CLOSED",
            "next_open_ms": target,
        }},
    }]
    out = evaluate(paper, withdrawal, policy, spot, perp, [], rwa, target)
    assert out["arms"][0]["status"] == "stale_venue_state_at_session_boundary"
