from scripts.evaluate_muu_delayed_activation_paper import evaluate, funding_cash, sweep_quantity


def paper():
    return {
        "freeze_utc": "2026-12-16T10:20:12Z",
        "row_sha256": "paper",
        "symbol": "MUU",
        "design": {"notional_usd_per_leg": 10000.0},
        "hypothetical_fills": {
            "spot_buy": {"quantity": 100.0, "filled_usd": 10000.0},
            "perp_short": {"quantity": 100.0, "filled_usd": 10000.0},
        },
    }


def withdrawal():
    return {"freeze_sha256": "withdrawal", "hypothetical_raw_withdrawal_units": 100.0, "current_ui_multiplier_m0": 1.0}


def policy():
    return {
        "row_sha256": "policy",
        "activation_utc": "2026-12-17T01:00:00Z",
        "evaluation_offsets_after_activation_secs": [60],
        "exit_execution_rules": {"fixed_roundtrip_fee_bp": 28.0},
    }


def depth_rows(recv_ms, bid=99.0, ask=101.0):
    spot = [{"recv_ms": recv_ms, "type": "spot_depth20", "bids": [[bid, 1000.0]], "asks": [[110.0, 1000.0]]}]
    perp = [{"recv_unix": recv_ms / 1000.0, "event": "depthUpdate", "data": {"b": [[90.0, 1000.0]], "a": [[ask, 1000.0]]}}]
    return spot, perp


def test_mechanical_multiplier_credit_isolated_at_fixed_exit():
    # Exact target from policy: 2026-12-17T01:01:00Z.
    target = 1797469260000
    spot, perp = depth_rows(target - 100)
    rwa = [{"captured_ms": target - 100, "dynamic": {"MUU": {"shares_multiplier": 1.04}}}]
    row = evaluate(paper(), withdrawal(), policy(), spot, perp, [], rwa, target)
    arm = row["arms"][0]
    assert arm["status"] == "evaluated"
    assert arm["quantity_credit_ui_vs_control"] == 4.0
    # Spot exit at 99: control 9900, treatment 10296; perp buyback 10100.
    assert arm["control_net_pnl_usd"] == 9900 - 10000 + 10000 - 10100 - 28
    assert arm["treatment_net_pnl_usd"] == 10296 - 10000 + 10000 - 10100 - 28
    assert arm["mechanical_credit_edge_usd"] == 396.0


def test_future_depth_is_not_used():
    target = 1797469260000
    spot, perp = depth_rows(target + 100)
    rwa = [{"captured_ms": target + 100, "dynamic": {"MUU": {"shares_multiplier": 1.04}}}]
    row = evaluate(paper(), withdrawal(), policy(), spot, perp, [], rwa, target)
    assert row["arms"][0]["status"] == "missing_causal_depth_or_multiplier"


def test_funding_uses_last_rate_before_settlement():
    settlement = 1797469200000
    rows = [
        {"recv_unix": (settlement - 2000) / 1000, "event": "markPriceUpdate", "data": {"T": settlement, "E": settlement - 2000, "r": "0.001", "p": "10"}},
        {"recv_unix": (settlement - 1000) / 1000, "event": "markPriceUpdate", "data": {"T": settlement, "E": settlement - 1000, "r": "0.002", "p": "11"}},
        {"recv_unix": (settlement + 1000) / 1000, "event": "markPriceUpdate", "data": {"T": settlement + 8 * 3600 * 1000, "E": settlement + 1000, "r": "0.003", "p": "12"}},
    ]
    out = funding_cash(settlement - 3600_000, settlement + 1000, 100.0, rows)
    assert out["cash_usd"] == 100.0 * 11.0 * 0.002
    assert out["payments"][0]["settlement_utc"]
