import json
from scripts.paired_leveraged_decay_alternative_arms import apply_trade, initial_state, target_notional, timeline_funding


def synthetic_freeze():
    return {
        "freeze_type": "paired_leveraged_decay_shadow_v0_1",
        "freeze_sha256": "f",
        "frozen_utc": "2026-12-17T06:00:00Z",
        "openings": [{
            "status": "frozen",
            "pair": "X",
            "legs": {
                "bull": {"symbol": "B", "short_quantity": -25.0, "entry_price": 10.0, "entry_fee_usd": 0.1},
                "bear": {"symbol": "S", "short_quantity": -25.0, "entry_price": 10.0, "entry_fee_usd": 0.1},
            },
        }],
    }


def test_initial_state_scales_bear_two_to_one_arm():
    state = initial_state(synthetic_freeze(), "bear_two_to_one_weekly")
    assert state["pairs"]["X"]["B"]["quantity"] == -12.5
    assert state["pairs"]["X"]["S"]["quantity"] == -25.0
    assert state["initial_notional_usd"] == 375.0


def test_apply_trade_realizes_short_buyback():
    position = {"quantity": -25.0, "average_entry": 10.0, "realized_usd": 0.0, "fees_usd": 0.0}
    apply_trade(position, 5.0, 8.0, 0.01)
    assert position["quantity"] == -20.0
    assert position["realized_usd"] == 10.0
    assert position["average_entry"] == 10.0


def test_timeline_funding_uses_pre_rebalance_quantity():
    freeze = synthetic_freeze()
    base = initial_state(freeze, "fixed_equal_weekly")
    funding = {"B": [{"boundary_ms": 1_000_000, "price": 10.0, "rate": 0.001}, {"boundary_ms": 2_000_000, "price": 10.0, "rate": 0.001}]}
    event = [{"event_type": "paired_leveraged_decay_alternative_arm_rebalance_v0_1", "arm": "fixed_equal_weekly", "source_freeze_sha256": "f", "status": "frozen", "executed_utc": "1970-01-01T00:20:00Z", "pair": "X", "trades": [{"pair": "X", "symbol": "B", "trade_quantity": -5.0, "execution_vwap": 10.0, "fee_usd": 0.0}]}]
    _state, total, rows, pair_funding = timeline_funding(base, funding, event, freeze, "fixed_equal_weekly", 2_100_000)
    assert abs(total - (25.0 * 10.0 * 0.001 + 30.0 * 10.0 * 0.001)) < 1e-9
    assert abs(pair_funding["X"] - total) < 1e-12

from scripts.paired_leveraged_decay_alternative_arms import apply_event


def test_apply_event_uses_pair_from_each_trade():
    freeze = synthetic_freeze()
    state = initial_state(freeze, "fixed_equal_weekly")
    event = {"status": "frozen", "trades": [{"pair": "X", "symbol": "B", "trade_quantity": -5.0, "execution_vwap": 10.0, "fee_usd": 0.0}]}
    apply_event(state, event)
    assert state["pairs"]["X"]["B"]["quantity"] == -30.0

from scripts.paired_leveraged_decay_alternative_arms import load_freeze


def test_load_freeze_excludes_future_openings(tmp_path):
    path = tmp_path / "freeze.jsonl"
    early = {"freeze_type": "paired_leveraged_decay_shadow_v0_1", "frozen_utc": "2026-12-17T06:00:00Z", "openings": [{"status": "frozen"}]}
    late = {"freeze_type": "paired_leveraged_decay_shadow_v0_1", "frozen_utc": "2026-12-17T07:00:00Z", "openings": [{"status": "frozen"}]}
    path.write_text(json.dumps(early) + "\n" + json.dumps(late) + "\n")
    assert load_freeze(path, target_ms=1_797_489_000_000)["frozen_utc"] == "2026-12-17T06:00:00Z"


def test_funding_applies_at_settlement_not_quote_observation():
    freeze = synthetic_freeze()
    base = initial_state(freeze, "fixed_equal_weekly")
    funding = {"B": [{"boundary_ms": 2_000_000, "ms": 1_900_000, "price": 10.0, "rate": 0.001}]}
    event = [{"event_type": "paired_leveraged_decay_alternative_arm_rebalance_v0_1", "arm": "fixed_equal_weekly", "source_freeze_sha256": "f", "status": "frozen", "executed_utc": "1970-01-01T00:32:30Z", "pair": "X", "trades": [{"pair": "X", "symbol": "B", "trade_quantity": -5.0, "execution_vwap": 10.0, "fee_usd": 0.0}]}]
    _state, total, _rows, _pair_funding = timeline_funding(base, funding, event, freeze, "fixed_equal_weekly", 2_100_000)
    assert abs(total - 30.0 * 10.0 * 0.001) < 1e-9
