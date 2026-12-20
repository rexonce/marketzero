import json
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


def write_rows(tmp_path, prefix, utc_hour, rows):
    from pathlib import Path
    path = tmp_path / f"{prefix}_{utc_hour}.jsonl"
    with path.open("w") as handle:
        import json
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def test_funding_event_signed_cashflows(tmp_path):
    from scripts.leveraged_decay_perp_paper import funding_event
    boundary = parse_ms("2026-12-17T08:00:00Z")
    rows = []
    for sym, qty in [("LEVU", -2.0), ("UNDU", 4.0)]:
        rows.append({
            "recv_unix": (boundary - 1000) / 1000,
            "event": "markPriceUpdate",
            "symbol": sym,
            "data": {"p": "10", "r": "0.001", "T": boundary},
        })
    write_rows(tmp_path, "binance_execution_stream", "20261217_07", rows)
    state = {"cash_usd": 0.0, "positions": {"LEVU": -2.0, "UNDU": 4.0}, "fees_usd": 0.0, "funding_usd": 0.0}
    event = funding_event(state, tmp_path, boundary)
    assert event["status"] == "applied"
    # Short LEVU receives 0.02; long UNDU pays 0.04.
    assert round(event["total_cashflow_usd"], 8) == -0.02
    assert round(state["funding_usd"], 8) == -0.02


def test_rebalance_buys_underlying_to_restore_two_times_notional(tmp_path):
    from scripts.leveraged_decay_perp_paper import rebalance_event
    target = parse_ms("2026-12-17T21:05:00Z")
    # Marks are read from mark_dir; depth from depth_dir. Use separate dirs.
    mark_dir = tmp_path / "mark"
    depth_dir = tmp_path / "depth"
    mark_dir.mkdir(); depth_dir.mkdir()
    marks = []
    for sym, price in [("MUUUSDT", 10.0), ("MUUSDT", 20.0)]:
        marks.append({"recv_unix": target / 1000, "event": "markPriceUpdate", "symbol": sym, "data": {"p": str(price), "r": "0", "T": 1}})
    write_rows(mark_dir, "binance_execution_stream", "20261217_21", marks)
    depth = [{"recv_unix": target / 1000, "event": "depthUpdate", "symbol": "MUUSDT", "data": {"b": [["19.9", "100"]], "a": [["20.1", "100"]], "u": 1}}]
    write_rows(depth_dir, "binance_execution_stream", "20261217_21", depth)
    state = {"cash_usd": 0.0, "positions": {"MUUUSDT": -10.0, "MUUSDT": 5.0}, "fees_usd": 0.0, "funding_usd": 0.0}
    event = rebalance_event(state, depth_dir, mark_dir, target)
    assert event["status"] == "executed_paper_rebalance"
    trade = event["trades"][0]
    # Leveraged short notional is 100; target underlying is 200, current is 100.
    assert round(trade["target_notional_usd"], 6) == 200.0
    assert trade["signed_quantity"] > 0.0
    assert round(state["positions"]["MUUSDT"], 6) == round(5.0 + trade["signed_quantity"], 6)


def test_reconstruct_ignores_events_from_other_freezes():
    from scripts.leveraged_decay_perp_paper import reconstruct_state
    freeze = {"freeze_sha256": "new", "opening_trades": []}
    old_event = {
        "event_type": "leveraged_decay_paper_funding",
        "status": "applied",
        "freeze_sha256": "old",
        "total_cashflow_usd": 99.0,
    }
    own_event = {
        "event_type": "leveraged_decay_paper_funding",
        "status": "applied",
        "freeze_sha256": "new",
        "total_cashflow_usd": 2.0,
    }
    state = reconstruct_state(freeze, [old_event, own_event])
    assert state["funding_usd"] == 2.0
    assert state["cash_usd"] == 2.0


def test_positions_at_settlement_ignore_later_rebalance():
    from scripts.leveraged_decay_perp_paper import positions_at_time
    boundary = parse_ms("2026-12-17T08:00:00Z")
    freeze = {
        "freeze_sha256": "f",
        "frozen_utc": "2026-12-17T04:00:00Z",
        "opening_trades": [{"symbol": "MUUSDT", "signed_quantity": 5.0}],
    }
    later_rebalance = {
        "freeze_sha256": "f",
        "event_type": "leveraged_decay_paper_rebalance",
        "status": "executed_paper_rebalance",
        "scheduled_utc": "2026-12-17T21:05:00Z",
        "trades": [{"symbol": "MUUSDT", "signed_quantity": 7.0}],
    }
    assert positions_at_time(freeze, [later_rebalance], boundary)["MUUSDT"] == 5.0
    assert positions_at_time(freeze, [later_rebalance], boundary + 50_000_000)["MUUSDT"] == 12.0


def test_terminal_rebalance_event_is_inert():
    from scripts.leveraged_decay_perp_paper import TERMINAL_REBALANCE_STATUS, terminal_rebalance_event
    event = terminal_rebalance_event(parse_ms("2026-12-17T21:05:00Z"))
    assert event["status"] == TERMINAL_REBALANCE_STATUS
    assert event["trades"] == []


def test_margin_scenarios_scale_with_ledger_pnl():
    from scripts.leveraged_decay_perp_paper import margin_scenarios
    freeze = {"target_leveraged_short_notional_per_pair_usd": 250.0, "pairs": {"A": {}}}
    out = margin_scenarios(freeze, {"X": 10.0}, {"X": 100.0}, -20.0)
    row = out["capital_ratios"]["0.25"]
    assert row["capital_usd"] == 62.5
    assert row["account_equity_usd"] == 42.5
    assert round(row["estimated_maintenance_margin_usd"], 8) == 25.0
    assert row["estimated_liquidation_breach"] is False


def test_margin_scenarios_fail_closed_when_marks_missing():
    from scripts.leveraged_decay_perp_paper import margin_scenarios
    freeze = {"target_leveraged_short_notional_per_pair_usd": 250.0, "pairs": {"A": {}}}
    out = margin_scenarios(freeze, {"X": 10.0, "Y": -2.0}, {"X": 100.0}, 0.0, missing_symbols=["Y"])
    assert out["status"] == "incomplete_marks_liquidation_unknown"
    assert out["capital_ratios"]["0.25"]["estimated_liquidation_breach"] is None


def test_reverse_lines_handles_chunk_boundaries_and_order(tmp_path):
    from scripts.leveraged_decay_perp_paper import reverse_lines
    path = tmp_path / "rows.jsonl"
    rows = [("x" * 100) + str(i) for i in range(200)]
    path.write_text("\n".join(rows) + "\n")
    assert [x.decode() for x in reverse_lines(path, chunk_size=997)] == list(reversed(rows))


def test_mark_row_at_allows_custom_funding_window(tmp_path):
    from scripts.leveraged_decay_perp_paper import mark_row_at
    target = parse_ms("2026-12-17T08:00:00Z")
    path = tmp_path / "binance_execution_stream_20261217_08.jsonl"
    rows = [
        {"recv_unix": (target - 20_000) / 1000.0, "event": "markPriceUpdate", "symbol": "MUUUSDT", "data": {"p": "15.7", "r": "0.0001", "T": target}},
        {"recv_unix": (target - 40_000) / 1000.0, "event": "markPriceUpdate", "symbol": "MUUUSDT", "data": {"p": "15.6", "r": "0.0002", "T": target}},
    ]
    rows.sort(key=lambda row: row["recv_unix"])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    row = mark_row_at(tmp_path, "MUUUSDT", target, hours_back=0, max_age_ms=30_000)
    assert row is not None
    assert row["data"]["p"] == "15.7"
