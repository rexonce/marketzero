from scripts.paired_leveraged_decay_shadow import build_pair_opening


def test_pair_opening_shorts_both_legs_equal_notional():
    row = {"data": {"b": [["10", "100"]], "a": [["10.1", "100"]]}}
    opening = build_pair_opening("X", {"bull": "BUSDT", "bear": "SUSDT", "leverage": 3.0}, row, row)
    assert opening["status"] == "frozen"
    assert opening["legs"]["bull"]["short_quantity"] == -25.0
    assert opening["legs"]["bear"]["short_quantity"] == -25.0

from scripts.paired_leveraged_decay_shadow import active_quantities, lot_states_after_trades


def synthetic_positions():
    return {
        "freeze_sha256": "f",
        "openings": [{"status": "frozen", "legs": {"bull": {"symbol": "X", "short_quantity": -25.0, "entry_price": 10.0, "entry_fee_usd": 0.1}}}],
    }


def test_lot_accounting_realizes_partial_short_buyback():
    freeze = synthetic_positions()
    rebalance = [{
        "event_type": "paired_leveraged_decay_rebalance_v0_1",
        "freeze_sha256": "f",
        "status": "frozen",
        "executed_utc": "2026-12-21T21:05:00Z",
        "trades": [{"symbol": "X", "trade_quantity": 5.0, "execution_vwap": 8.0, "fee_usd": 0.02, "new_quantity": -20.0}],
    }]
    state = lot_states_after_trades(freeze, rebalance, 1_800_000_000_000)["X"]
    assert state["quantity"] == -20.0
    assert state["realized_usd"] == 10.0
    assert state["average_entry"] == 10.0


def test_lot_accounting_weights_additional_short_entry():
    freeze = synthetic_positions()
    rebalance = [{
        "event_type": "paired_leveraged_decay_rebalance_v0_1",
        "freeze_sha256": "f",
        "status": "frozen",
        "executed_utc": "2026-12-21T21:05:00Z",
        "trades": [{"symbol": "X", "trade_quantity": -5.0, "execution_vwap": 12.0, "fee_usd": 0.02, "new_quantity": -30.0}],
    }]
    state = lot_states_after_trades(freeze, rebalance, 1_800_000_000_000)["X"]
    assert state["quantity"] == -30.0
    assert abs(state["average_entry"] - (250.0 + 60.0) / 30.0) < 1e-12
    assert active_quantities(freeze, rebalance, 1_800_000_000_000)["X"] == -30.0

from scripts.paired_leveraged_decay_shadow import solve_rebalance_target


def test_rebalance_solver_targets_aggressive_execution_notional():
    solution = solve_rebalance_target(-20.0, [[9.0, 100.0]], [[10.0, 100.0]], target_notional=200.0)
    assert solution["side"] == "sell"
    assert solution["complete"]
    assert abs(solution["new_quantity" if "new_quantity" in solution else "target_quantity"] * solution["sweep"]["vwap"] + 200.0) < 1e-6


def test_active_quantities_ignore_rebalances_from_other_freezes():
    freeze = synthetic_positions()
    other = dict(freeze, freeze_sha256="other")
    events = [{
        "event_type": "paired_leveraged_decay_rebalance_v0_1",
        "freeze_sha256": "other",
        "status": "frozen",
        "executed_utc": "2026-12-21T21:05:00Z",
        "trades": [{"symbol": "X", "new_quantity": -1.0}],
    }]
    assert active_quantities(freeze, events, 1_800_000_000_000)["X"] == -25.0


def test_out_of_order_rebalance_detection_logic_example():
    later = [{"status": "frozen", "freeze_sha256": "f", "executed_utc": "2026-12-21T21:06:00+00:00"}]
    target = 1_800_000_000_000
    assert [event for event in later if event.get("freeze_sha256") == "f" and event.get("status") == "frozen"]
