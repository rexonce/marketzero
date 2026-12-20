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


def funding_rows():
    rows = []
    start = 1797416411000  # just before the frozen paper entry
    end = 1797469260000
    settlements = (1797436800000, 1797465600000, 1797494400000)
    for ts in range(start, end + 1, 25_000):
        next_settlement = next(value for value in settlements if value >= ts)
        rows.append({"recv_unix": ts / 1000, "event": "markPriceUpdate", "data": {"T": next_settlement, "E": ts, "r": "0", "p": "100"}})
    return rows


def test_mechanical_multiplier_credit_isolated_at_fixed_exit():
    # Exact target from policy: 2026-12-17T01:01:00Z.
    target = 1797469260000
    spot, perp = depth_rows(target - 100)
    rwa = [{"captured_ms": target - 100, "dynamic": {"MUU": {"shares_multiplier": 1.04, "open_state": True, "reason_code": "TRADING"}}}]
    row = evaluate(paper(), withdrawal(), policy(), spot, perp, funding_rows(), rwa, target)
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
    rwa = [{"captured_ms": target + 100, "dynamic": {"MUU": {"shares_multiplier": 1.04, "open_state": True, "reason_code": "TRADING"}}}]
    row = evaluate(paper(), withdrawal(), policy(), spot, perp, [], rwa, target)
    assert row["arms"][0]["status"] == "missing_causal_depth_or_multiplier"


def test_funding_ignores_rows_received_after_fixed_exit():
    settlement = 1797465600000
    entry_ms = settlement - 3600_000
    exit_ms = settlement + 1000
    rows = []
    for ts in range(entry_ms - 1000, exit_ms + 1001, 25_000):
        next_settlement = settlement if ts < settlement else settlement + 8 * 3600 * 1000
        rows.append({"recv_unix": ts / 1000, "event": "markPriceUpdate", "data": {"T": next_settlement, "E": ts, "r": "0.001", "p": "10"}})
    rows.append({"recv_unix": (exit_ms + 1000) / 1000, "event": "markPriceUpdate", "data": {"T": settlement, "E": settlement - 1000, "r": "0.002", "p": "11"}})
    out = funding_cash(entry_ms, exit_ms, 100.0, rows)
    assert out["cash_usd"] == 100.0 * 10.0 * 0.001
    assert out["complete"] is True


def test_missing_funding_evidence_blocks_net_returns():
    target = 1797469260000
    spot, perp = depth_rows(target - 100)
    rwa = [{"captured_ms": target - 100, "dynamic": {"MUU": {"shares_multiplier": 1.04, "open_state": True, "reason_code": "TRADING"}}}]
    row = evaluate(paper(), withdrawal(), policy(), spot, perp, [], rwa, target)
    arm = row["arms"][0]
    assert arm["status"] == "missing_causal_funding_evidence"
    assert "treatment_net_pnl_usd" not in arm
    assert arm["mechanical_credit_edge_usd"] == 396.0
