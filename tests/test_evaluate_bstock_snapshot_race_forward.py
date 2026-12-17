from scripts.evaluate_bstock_snapshot_race_forward import evaluate_race
from scripts.freeze_bstock_snapshot_race_entry import parse_ms


def depth(ts, bids, asks, futures=False):
    if futures:
        return {"event": "depthUpdate", "recv_unix": ts / 1000.0, "data": {"b": bids, "a": asks}}
    return {"type": "spot_ws_partial_depth", "recv_ms": ts, "data": {"bids": bids, "asks": asks}}


def entry():
    return {
        "status": "frozen_entry",
        "freeze_type": "bstock_snapshot_race_entry_v1",
        "symbol": "CRM",
        "snapshot_utc": "2026-12-17T01:00:00Z",
        "decision_utc": "2026-12-16T22:55:00Z",
        "forecast_net_increment_bp": 19.0,
        "notional_usd_target": 1000.0,
        "freeze_sha256": "x",
        "entry": {
            "spot_buy": {"quantity": 10.0, "filled_notional_usd": 1000.0},
            "perp_short": {"quantity": 10.0, "filled_notional_usd": 1000.0},
        },
    }


def test_forward_evaluation_separates_race_pnl_from_credit():
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    out = evaluate_race(entry(), spot, fut, snap + 1500)
    arm = out["arms"][0]
    assert arm["status"] == "evaluated"
    assert round(arm["gross_race_execution_pnl_usd"], 6) == 10.0
    assert round(arm["net_race_execution_pnl_usd"], 6) == 7.2
    assert round(arm["full_credit_total_pnl_usd"], 6) == 9.1
    assert out["arms"][1]["status"] == "not_yet_reached"


def test_fail_closed_entry_is_not_evaluated_as_a_trade():
    out = evaluate_race({"status": "fail_closed_insufficient_visible_spot_ask_depth", "symbol": "CRM"}, [], [], 0)
    assert out["status"] == "no_entry frozen_input_fail_closed"


def test_string_depth_levels_are_numeric_before_exit_sweep():
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [depth(snap + 1000, [["101.0", "20.0"]], [["102.0", "1.0"]])]
    fut = [depth(snap + 1000, [["99.0", "20.0"]], [["100.0", "20.0"]], futures=True)]
    out = evaluate_race(entry(), spot, fut, snap + 1500)
    assert out["arms"][0]["status"] == "evaluated"


def test_fixed_exit_uses_latest_quote_before_exit_not_closer_future_quote():
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms
    snap = parse_ms("2026-12-17T01:00:00Z")
    target = snap + 1000
    spot = [
        depth(target - 500, [[100.0, 20.0]], [[101.0, 1.0]]),
        depth(target + 500, [[105.0, 20.0]], [[106.0, 1.0]]),
    ]
    fut = [
        depth(target - 500, [[99.0, 20.0]], [[100.0, 20.0]], futures=True),
        depth(target + 500, [[104.0, 20.0]], [[105.0, 20.0]], futures=True),
    ]
    out = evaluate_race(entry(), spot, fut, snap + 1500)
    assert out["arms"][0]["spot_exit_vwap"] == 100.0



def test_exit_at_or_before_entry_decision_is_not_scored():
    e = entry()
    e["decision_utc"] = "2026-12-17T01:00:01Z"
    out = evaluate_race(e, [], [], parse_ms("2026-12-17T01:00:02Z"))
    assert out["arms"][0]["status"] == "before_entry_decision"


def test_event_tape_paths_include_hour_of_last_fixed_exit(tmp_path):
    from scripts.evaluate_bstock_snapshot_race_forward import event_tape_paths
    snap = parse_ms("2026-12-17T00:59:59Z")
    for hour in ("20261216_23", "20261217_00", "20261217_01"):
        (tmp_path / f"binance_spot_race_stream_{hour}.jsonl").write_text("")
    paths = event_tape_paths(tmp_path, "binance_spot_race_stream", snap)
    assert len(paths) == 3


def test_regular_equity_full_credit_includes_short_special_funding_bounds():
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    arm = evaluate_race(entry(), spot, fut, snap + 1500)["arms"][0]
    assert arm["estimated_perp_special_funding_cost_low_usd"] == 1.9
    assert round(arm["estimated_perp_special_funding_cost_high_usd"], 6) == round(1.9 / 0.7, 6)
    assert round(arm["full_credit_after_perp_special_funding_pnl_high_usd"], 6) == 7.2


def test_leveraged_symbol_has_no_perp_special_funding_cost():
    e = entry()
    e["symbol"] = "MUU"
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    arm = evaluate_race(e, spot, fut, snap + 1500)["arms"][0]
    assert arm["perp_special_funding_treatment"] == "leveraged_etf_excluded"
    assert arm["estimated_perp_special_funding_cost_high_usd"] == 0.0


def test_regular_equity_short_opened_after_settlement_has_no_special_funding_cost():
    e = entry()
    e["decision_utc"] = "2026-12-17T00:59:59.999Z"
    snap = parse_ms("2026-12-17T01:00:00Z")
    # Force the decision just after the snapshot/settlement instant for this accounting test.
    e["decision_utc"] = "2026-12-17T01:00:00.001Z"
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    out = evaluate_race(e, spot, fut, snap + 1500)
    assert out["arms"][0]["status"] == "evaluated"
    assert out["arms"][0]["estimated_perp_special_funding_cost_high_usd"] == 0.0


def test_entry_after_snapshot_does_not_receive_spot_credit():
    e = entry()
    e["decision_utc"] = "2026-12-17T01:00:00.001Z"
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    arm = evaluate_race(e, spot, fut, snap + 1500)["arms"][0]
    assert arm["snapshot_credit_eligible"] is False
    assert arm["full_credit_total_pnl_usd"] == arm["zero_credit_total_pnl_usd"]


def test_select_entry_freeze_ignores_cost_policy_amendment_rows():
    from scripts.evaluate_bstock_snapshot_race_forward import select_entry_freeze
    frozen = entry()
    amendment = {"amends_freeze_sha256": "x", "cost_policy": {"no_ex_post_cost_relaxation": True}}
    selected = select_entry_freeze([frozen, amendment])
    assert selected["status"] == "frozen_entry"
    assert selected["snapshot_utc"] == "2026-12-17T01:00:00Z"
    assert selected["cost_policy_amendments"] == [amendment]


def test_select_entry_freeze_later_cash_attempt_does_not_hide_frozen_entry():
    from scripts.evaluate_bstock_snapshot_race_forward import select_entry_freeze
    frozen = entry()
    failed = {
        "status": "exact_trigger_no_entry_nonpositive_edge",
        "decision": "cash",
        "freeze_type": "bstock_snapshot_race_entry_v1",
        "symbol": "CRM",
        "snapshot_utc": frozen["snapshot_utc"],
    }
    assert select_entry_freeze([frozen, failed])["status"] == "frozen_entry"
    assert select_entry_freeze([failed])["status"] == failed["status"]


def test_executable_entry_freezes_returns_each_frozen_entry_not_only_latest():
    from scripts.evaluate_bstock_snapshot_race_forward import executable_entry_freezes
    first = entry() | {"freeze_sha256": "first"}
    second = entry() | {"freeze_sha256": "second", "symbol": "SQQQ"}
    cash = entry() | {"freeze_sha256": "cash", "status": "exact_trigger_no_entry_nonpositive_edge", "decision": "cash"}
    assert [row["freeze_sha256"] for row in executable_entry_freezes([first, second, cash])] == ["first", "second"]


def test_spot_depth20_rest_rows_are_evaluated():
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [{"type": "spot_depth20", "recv_ms": snap + 1000, "bids": [[101.0, 20.0]], "asks": [[102.0, 1.0]]}]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    arm = evaluate_race(entry(), spot, fut, snap + 1500)["arms"][0]
    assert arm["status"] == "evaluated"
    assert arm["spot_exit_vwap"] == 101.0


def test_select_entry_freeze_can_target_symbol_and_hash():
    from scripts.evaluate_bstock_snapshot_race_forward import select_entry_freeze
    first = entry() | {"freeze_sha256": "first"}
    later_other = entry() | {"freeze_sha256": "later", "symbol": "SQQQ"}
    selected = select_entry_freeze([first, later_other], symbol="CRM", freeze_sha256="first")
    assert selected["freeze_sha256"] == "first"


def test_select_entry_freeze_missing_requested_target_fails_closed():
    from scripts.evaluate_bstock_snapshot_race_forward import select_entry_freeze
    selected = select_entry_freeze([entry()], symbol="SQQQ")
    assert selected["status"] == "missing_requested_entry_freeze"


def test_symbol_selector_normalizes_pair_aliases():
    from scripts.evaluate_bstock_snapshot_race_forward import select_entry_freeze
    frozen = entry() | {"freeze_sha256": "first"}
    assert select_entry_freeze([frozen], symbol="CRMBUSDT")["symbol"] == "CRM"


def test_cli_missing_requested_entry_writes_fail_closed_row(tmp_path):
    import json
    import subprocess
    import sys
    freeze = tmp_path / "entries.jsonl"
    freeze.write_text(json.dumps(entry()) + "\n")
    out = tmp_path / "evals.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_bstock_snapshot_race_forward.py",
            "--entry-freeze", str(freeze),
            "--spot-race-dir", str(tmp_path),
            "--futures-depth-dir", str(tmp_path),
            "--out", str(out),
            "--symbol", "SQQQ",
        ],
        cwd=__file__.rsplit("/tests/", 1)[0],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    row = json.loads(out.read_text().strip())
    assert row["status"] == "missing_requested_entry_freeze"


def test_unknown_symbol_selector_fails_closed_instead_of_raising():
    from scripts.evaluate_bstock_snapshot_race_forward import select_entry_freeze
    selected = select_entry_freeze([entry()], symbol="NOTREAL")
    assert selected["status"] == "missing_requested_entry_freeze"


def test_short_opened_after_daylight_special_settlement_but_before_multiplier_has_no_charge():
    e = entry()
    e["snapshot_utc"] = "2026-09-23T00:01:00Z"
    e["decision_utc"] = "2026-09-23T00:00:30Z"
    snap = parse_ms(e["snapshot_utc"])
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    arm = evaluate_race(e, spot, fut, snap + 1500)["arms"][0]
    assert arm["special_funding_settlement_utc"].startswith("2026-09-23T00:00:00")
    assert arm["estimated_perp_special_funding_cost_high_usd"] == 0.0
    assert arm["snapshot_credit_eligible"] is True


def test_executable_entry_freezes_deduplicates_repeated_hashes():
    from scripts.evaluate_bstock_snapshot_race_forward import executable_entry_freezes
    frozen = entry() | {"freeze_sha256": "same"}
    rows = executable_entry_freezes([frozen, dict(frozen)])
    assert len(rows) == 1


def test_regular_funding_cashflow_is_added_to_forward_pnl():
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    funded = entry() | {"symbol": "SQQQ", "regular_funding_rate": 0.0002}
    arm = evaluate_race(funded, spot, fut, snap + 1500)["arms"][0]
    assert arm["estimated_regular_funding_cash_usd"] == 0.2
    assert round(arm["zero_credit_total_pnl_usd"], 6) == 7.4
    assert round(arm["full_credit_total_pnl_usd"], 6) == 9.3


def test_regular_funding_scales_with_perp_notional_not_spot_budget():
    snap = parse_ms("2026-12-17T01:00:00Z")
    spot = [depth(snap + 1000, [[101.0, 20.0]], [[102.0, 1.0]])]
    fut = [depth(snap + 1000, [[99.0, 20.0]], [[100.0, 20.0]], futures=True)]
    funded = entry() | {"symbol": "SQQQ", "regular_funding_rate": 0.0002}
    funded["entry"]["perp_short"]["filled_notional_usd"] = 900.0
    arm = evaluate_race(funded, spot, fut, snap + 1500)["arms"][0]
    assert round(arm["estimated_regular_funding_cash_usd"], 6) == 0.18
