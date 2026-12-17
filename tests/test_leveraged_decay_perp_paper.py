from scripts.leveraged_decay_perp_paper import (
    apply_trade,
    funding_boundaries,
    initial_state,
    parse_ms,
    rebalance_times,
    sweep_notional,
)


def test_sweep_notional_walks_levels():
    sweep = sweep_notional([[10.0, 0.5], [11.0, 1.0]], 10.0)
    assert sweep["complete"] is True
    assert round(sweep["quantity"], 8) == round(0.5 + 5.0 / 11.0, 8)
    assert round(sweep["filled_notional_usd"], 6) == 10.0
    assert len(sweep["levels"]) == 2


def test_beta_neutral_opening_liquidation_value_starts_near_zero_before_fees():
    state = initial_state()
    # Short $100 of leveraged exposure at 10 and buy $200 of underlying at 20.
    sell = apply_trade(state, "LEVU", -10.0, 10.0)
    buy = apply_trade(state, "UNDU", 10.0, 20.0)
    market_value = state["positions"]["LEVU"] * 10.0 + state["positions"]["UNDU"] * 20.0
    equity_without_fees = state["cash_usd"] + market_value + sell["fee_usd"] + buy["fee_usd"]
    assert abs(equity_without_fees) < 1e-9
    assert state["cash_usd"] < 0.0


def test_schedule_boundaries_are_causal():
    start = parse_ms("2026-12-17T04:15:00Z")
    end = parse_ms("2026-12-18T22:00:00Z")
    funding = funding_boundaries(start, end)
    assert parse_ms("2026-12-17T08:00:00Z") in funding
    assert parse_ms("2026-12-17T00:00:00Z") not in funding
    rebalances = rebalance_times(start, end)
    assert parse_ms("2026-12-17T21:05:00Z") in rebalances
    assert parse_ms("2026-12-18T21:05:00Z") in rebalances
