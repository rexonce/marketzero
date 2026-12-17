from scripts.exact_triggered_snapshot_race_monitor import canonical_symbol, edge_metrics, exact_increment_bp, rehash_trigger_row


def event(symbol="SQQQB"):
    return {
        "symbol": symbol,
        "old_multiplier": 1.0,
        "new_multiplier": 1.01,
        "effective_at_unix": 1_800_000_000,
        "effective_at_utc": "2027-01-15T00:00:00Z",
        "transaction_hash": "0xabc",
        "log_index": 0,
    }


def test_exact_increment_bp_uses_relative_increment():
    assert round(exact_increment_bp(event()), 9) == 100.0


def test_nonpositive_increment_is_rejected():
    row = event()
    row["new_multiplier"] = 0.9
    assert exact_increment_bp(row) is None


def test_symbol_normalization_strips_bstock_suffix():
    assert canonical_symbol("SQQQB") == "SQQQ"


def test_edge_metrics_charge_roundtrip_cost_and_basis_discount():
    row = {
        "entry": {
            "spot_entry_cost_bp_vs_mid": 5.0,
            "perp_entry_cost_bp_vs_mid": 2.0,
            "spot_perp_mid_basis_bp": 3.0,
        }
    }
    out = edge_metrics(row, 100.0)
    assert out["modeled_roundtrip_visible_cost_bp"] == 14.0
    assert out["basis_discount_cost_bp"] == 3.0
    assert out["expected_net_edge_bp"] == 45.0


def test_rehash_preserves_inner_freeze_hash():
    row = {"freeze_sha256": "inner", "symbol": "SQQQ"}
    out = rehash_trigger_row(row)
    assert out["entry_freeze_sha256"] == "inner"
    assert out["freeze_sha256"] != "inner"


def test_trigger_after_funding_snapshot_but_before_multiplier_activation_is_no_entry(tmp_path):
    from scripts.exact_triggered_snapshot_race_monitor import trigger_row

    row = event()
    row["effective_at_unix"] = 1_790_121_660
    row["effective_at_utc"] = "2026-09-23T00:01:00Z"
    out = trigger_row(row, tmp_path, tmp_path, 1000.0, 0.0, 1_790_121_630_000)
    assert out["status"] == "exact_trigger_no_entry_snapshot_already_passed"
    assert out["snapshot_cutoff_utc"].startswith("2026-09-23T00:00:00")


def test_trigger_after_activation_but_before_inferred_snapshot_is_no_entry(tmp_path):
    from scripts.exact_triggered_snapshot_race_monitor import trigger_row

    row = event()
    row["effective_at_unix"] = 1_797_467_400
    row["effective_at_utc"] = "2026-12-17T00:30:00Z"
    out = trigger_row(row, tmp_path, tmp_path, 1000.0, 0.0, 1_797_467_401_000)
    assert out["status"] == "exact_trigger_no_entry_activation_already_passed"


def test_regular_funding_positive_rate_is_short_edge():
    from scripts.exact_triggered_snapshot_race_monitor import regular_funding_evidence
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms

    decision = parse_ms("2026-12-22T21:30:00Z")
    final_exit = parse_ms("2026-12-23T01:02:00Z")
    settlement = parse_ms("2026-12-23T00:00:00Z")
    mark = {"recv_unix": decision / 1000.0, "data": {"r": "0.0002", "T": settlement}}
    edge, detail, error = regular_funding_evidence(mark, decision, final_exit)
    assert error is None
    assert abs(edge - 2.0) < 1e-9
    assert detail["regular_funding_settlement_ms"] == settlement


def test_regular_funding_requires_rate_when_settlement_crossed():
    from scripts.exact_triggered_snapshot_race_monitor import regular_funding_evidence
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms

    decision = parse_ms("2026-12-22T21:30:00Z")
    final_exit = parse_ms("2026-12-23T01:02:00Z")
    _edge, _detail, error = regular_funding_evidence(None, decision, final_exit)
    assert error == "missing_causal_regular_funding_rate"


def test_regular_funding_zero_when_no_settlement_crossed():
    from scripts.exact_triggered_snapshot_race_monitor import regular_funding_evidence
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms

    decision = parse_ms("2026-12-23T00:10:00Z")
    final_exit = parse_ms("2026-12-23T01:02:00Z")
    edge, detail, error = regular_funding_evidence(None, decision, final_exit)
    assert edge == 0.0 and error is None
    assert detail["regular_funding_settlement_ms"] is None


def test_edge_metrics_scales_funding_by_perp_notional_ratio():
    from scripts.exact_triggered_snapshot_race_monitor import edge_metrics

    row = {"entry": {
        "spot_entry_cost_bp_vs_mid": 0.0,
        "perp_entry_cost_bp_vs_mid": 0.0,
        "spot_perp_mid_basis_bp": 0.0,
        "spot_buy": {"filled_notional_usd": 1000.0},
        "perp_short": {"filled_notional_usd": 900.0},
    }}
    out = edge_metrics(row, 100.0, 2.0)
    assert out["regular_funding_notional_ratio"] == 0.9
    assert abs(out["regular_funding_edge_bp"] - 1.8) < 1e-9


def test_filter_reorged_events_removes_matching_precommitment():
    from scripts.exact_triggered_snapshot_race_monitor import filter_reorged_events
    original = {"event_type": "bstock_multiplier_exact_precommitment", "transaction_hash": "0xabc", "log_index": 2}
    removal = {"event_type": "bstock_multiplier_exact_precommitment_removed", "transaction_hash": "0xabc", "log_index": 2}
    survivor = {"event_type": "bstock_multiplier_exact_precommitment", "transaction_hash": "0xdef", "log_index": 2}
    assert filter_reorged_events([original, removal, survivor]) == [survivor]


def test_filter_reorged_events_restores_reincluded_precommitment():
    from scripts.exact_triggered_snapshot_race_monitor import filter_reorged_events
    original = {"event_type": "bstock_multiplier_exact_precommitment", "transaction_hash": "0xabc", "log_index": 2}
    removal = {"event_type": "bstock_multiplier_exact_precommitment_removed", "transaction_hash": "0xabc", "log_index": 2}
    reincluded = dict(original, block_number=20)
    assert filter_reorged_events([original, removal, reincluded]) == [reincluded]
