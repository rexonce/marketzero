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


def test_structural_only_positive_edges_are_capped():
    from scripts.freeze_leveraged_distribution_decisions import select_positive_candidates

    def row(symbol, edge, mode):
        return {
            "event_key": f"{symbol}|2026-12-29",
            "decision_time_utc": "2026-12-28T23:00:00+00:00",
            "expected_net_edge_bp": edge,
            "forecast_row_used": {"ensemble_mode": mode},
        }

    positive = [
        row("MVLL", 100.0, "structural_only_trailing_no_evidence"),
        row("INTW", 90.0, "structural_only_trailing_no_evidence"),
        row("TMF", 80.0, "equal_weight_structural_trailing"),
        row("SOXS", 70.0, "equal_weight_structural_trailing"),
    ]
    accepted, capped = select_positive_candidates(positive)
    assert ("MVLL|2026-12-29", "2026-12-28T23:00:00+00:00") in accepted
    assert ("INTW|2026-12-29", "2026-12-28T23:00:00+00:00") in capped
    assert ("TMF|2026-12-29", "2026-12-28T23:00:00+00:00") in accepted
    assert ("SOXS|2026-12-29", "2026-12-28T23:00:00+00:00") in accepted


def test_visible_depth_impact_cost_adds_slippage_beyond_top_spread():
    from scripts.freeze_leveraged_distribution_decisions import visible_depth_impact_cost_bp

    spot = {"bid": 99.0, "ask": 101.0}
    depth = {
        "asks": [(101.0, 5.0), (102.0, 10.0)],
        "bids": [(99.0, 5.0), (98.0, 10.0)],
    }
    cost, status, detail = visible_depth_impact_cost_bp(depth, spot, 1000.0)
    assert status is None
    assert detail["spot_depth_complete"] is True
    assert cost > 100.0


def test_visible_depth_impact_cost_fail_closed_when_depth_incomplete():
    from scripts.freeze_leveraged_distribution_decisions import visible_depth_impact_cost_bp

    cost, status, detail = visible_depth_impact_cost_bp({"asks": [(101.0, 1.0)], "bids": [(99.0, 1.0)]}, {"bid": 99.0, "ask": 101.0}, 1000.0)
    assert cost is None
    assert status == "insufficient_visible_spot_depth"
    assert detail["spot_depth_complete"] is False


def test_pending_multiplier_yield_requires_positive_effect_inside_holding_window():
    from scripts.freeze_leveraged_distribution_decisions import pending_multiplier_net_bp

    rows = [{
        "captured_ms": 9_000,
        "symbols": {
            "SQQQ": {
                "ui_multiplier": 1.0,
                "pending_multiplier": 1.01,
                "pending_effective_at_unix": 15,
                "pending_effective_at_utc": "1970-01-01T00:00:15+00:00",
                "contract": "0xabc",
            }
        },
    }]
    ratio, detail = pending_multiplier_net_bp(rows, "SQQQ", 10_000, 20_000)
    assert abs(ratio - 100.0) < 1e-12
    assert detail["status"] == "pending_multiplier_visible"
    ratio, detail = pending_multiplier_net_bp(rows, "SQQQ", 15_000, 20_000)
    assert ratio is None
    assert detail["status"] == "pending_multiplier_not_positive_within_holding_window"


def test_pending_multiplier_uses_latest_point_in_time_snapshot_only():
    from scripts.freeze_leveraged_distribution_decisions import pending_multiplier_net_bp

    rows = [
        {"captured_ms": 8_000, "symbols": {"MUU": {"ui_multiplier": 1.0, "pending_multiplier": 1.02, "pending_effective_at_unix": 15}}},
        {"captured_ms": 11_000, "symbols": {"MUU": {"ui_multiplier": 1.0, "pending_multiplier": None}}},
    ]
    ratio, detail = pending_multiplier_net_bp(rows, "MUU", 10_000, 20_000)
    assert abs(ratio - 200.0) < 1e-12
    ratio, detail = pending_multiplier_net_bp(rows, "MUU", 12_000, 20_000)
    assert ratio is None
    assert detail["status"] == "no_positive_pending_multiplier_visible"
