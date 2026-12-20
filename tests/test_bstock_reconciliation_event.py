from scripts.analyze_bstock_reconciliation_event import analyze_reconciliation_event


def burn(ms, amount):
    return {
        "event_type": "bstock_transfer",
        "symbol": "MUU",
        "transfer_type": "burn",
        "amount_raw_units": amount,
        "block_timestamp_unix": ms // 1000,
        "block_timestamp_utc": "2026-12-16T23:27:00+00:00",
        "transaction_hash": "0xabc",
        "log_index": 1,
    }


def hb(ms):
    return {"event_type": "bstock_transfer_scan_heartbeat", "captured_ms": ms, "captured_utc": "x"}


def supply(ms, total):
    return {"symbol": "MUU", "captured_ms": ms, "captured_utc": "x", "total_supply_raw_units": total}


def freeze():
    return {
        "event_type": "muu_reconciliation_burn_forecast_freeze",
        "symbol": "MUU",
        "payload_sha256": "abc",
        "record_total_supply_raw_units": 100.0,
        "neutralizing_burn_proxy_raw_units": 50.0,
    }


def test_reconciliation_analysis_computes_burn_and_supply_ratios():
    row = analyze_reconciliation_event(
        "MUU",
        freeze(),
        [hb(10_000), hb(20_000), hb(35_000), burn(20_000, 40.0), burn(30_000, 5.0)],
        [supply(10_000, 150.0), supply(40_000, 105.0), supply(50_000, 104.0)],
        15_000,
        35_000,
        60_000,
    )
    assert row["burn_event_count"] == 2
    assert row["burn_total_raw_units"] == 45.0
    assert row["burn_ratio_to_frozen_proxy"] == 0.9
    assert row["activation_supply_ratio_vs_record"] == 1.04
    assert row["final_net_postrecord_inflation_raw_units"] == 4.0
    assert row["reconciliation_observation"] == "large_burn_consistent_with_operator_reconciliation"


def test_reconciliation_analysis_marks_missing_burns():
    row = analyze_reconciliation_event("MUU", freeze(), [hb(10_000), hb(20_000), hb(35_000)], [supply(50_000, 150.0)], 15_000, 35_000, 60_000)
    assert row["burn_total_raw_units"] == 0.0
    assert row["reconciliation_observation"] == "no_burn_observed_in_frozen_window"



def test_post_burn_supply_must_postdate_latest_burn():
    row = analyze_reconciliation_event(
        "MUU",
        freeze(),
        [hb(10_000), hb(20_000), hb(35_000), burn(20_000, 40.0), burn(30_000, 5.0)],
        [supply(10_000, 150.0), supply(25_000, 145.0)],
        15_000,
        35_000,
        60_000,
    )
    assert row["post_burn_supply"] is None
    assert row["pre_activation_supply"] is None
    assert row["preactivation_total_supply_raw_units"] is None



def test_incomplete_heartbeat_coverage_overrides_burn_interpretation():
    row = analyze_reconciliation_event(
        "MUU",
        freeze(),
        [hb(20_000), burn(25_000, 40.0)],
        [supply(30_000, 110.0), supply(50_000, 104.0)],
        15_000,
        35_000,
        60_000,
    )
    assert row["burn_total_raw_units"] == 40.0
    assert row["burn_total_is_complete_window_evidence"] is False
    assert row["transfer_capture_coverage"]["incomplete_reason"] == "first_heartbeat_after_burn_window_start"
    assert row["reconciliation_observation"] == "incomplete_transfer_capture_coverage"



def test_undated_burn_prevents_certified_window_total():
    undated = {
        "event_type": "bstock_transfer",
        "symbol": "MUU",
        "transfer_type": "burn",
        "amount_raw_units": 20.0,
    }
    row = analyze_reconciliation_event(
        "MUU",
        freeze(),
        [hb(10_000), hb(20_000), hb(35_000), undated],
        [supply(10_000, 150.0), supply(40_000, 130.0), supply(50_000, 130.0)],
        15_000,
        35_000,
        60_000,
    )
    assert row["burn_total_raw_units"] == 0.0
    assert row["transfer_capture_coverage"]["undated_burn_event_count"] == 1
    assert row["burn_total_is_complete_window_evidence"] is False
    assert row["reconciliation_observation"] == "incomplete_transfer_capture_coverage"



def test_old_undated_burn_does_not_invalidate_later_window():
    undated = {
        "event_type": "bstock_transfer",
        "symbol": "MUU",
        "transfer_type": "burn",
        "amount_raw_units": 20.0,
        "captured_ms": 5_000,
    }
    row = analyze_reconciliation_event(
        "MUU",
        freeze(),
        [hb(10_000), hb(20_000), hb(35_000), undated],
        [supply(10_000, 150.0), supply(40_000, 130.0), supply(50_000, 130.0)],
        15_000,
        35_000,
        60_000,
    )
    assert row["transfer_capture_coverage"]["undated_burn_event_count"] == 0
    assert row["burn_total_is_complete_window_evidence"] is True
    assert row["reconciliation_observation"] == "no_burn_observed_in_frozen_window"


def test_reconciliation_analysis_reports_label_balance_deltas():
    before = supply(10_000, 150.0) | {
        "unlabeled_raw_units": 10.0,
        "labeled_balances": {
            "hotwallet": {"raw_balance": 100.0},
            "minting": {"raw_balance": 20.0},
            "bstock_custody_proxy": {"raw_balance": 5.0},
            "redemption": {"raw_balance": 0.0},
            "issuer_operator": {"raw_balance": 0.0},
            "admin": {"raw_balance": 0.0},
        },
    }
    after = supply(30_000, 105.0) | {
        "unlabeled_raw_units": 12.0,
        "labeled_balances": {
            "hotwallet": {"raw_balance": 55.0},
            "minting": {"raw_balance": 20.0},
            "bstock_custody_proxy": {"raw_balance": 6.0},
            "redemption": {"raw_balance": 0.0},
            "issuer_operator": {"raw_balance": 0.0},
            "admin": {"raw_balance": 0.0},
        },
    }
    row = analyze_reconciliation_event(
        "MUU",
        freeze(),
        [hb(10_000), hb(20_000), hb(35_000), burn(20_000, 40.0)],
        [before, after, supply(40_000, 104.0)],
        15_000,
        35_000,
        60_000,
    )
    deltas = row["burn_window_balance_deltas"]
    assert deltas["hotwallet_delta_raw_units"] == -45.0
    assert deltas["unlabeled_delta_raw_units"] == 2.0
    assert deltas["custody_proxy_delta_raw_units"] == 1.0
    assert deltas["operator_labeled_delta_raw_units"] == -45.0


def test_balance_deltas_do_not_treat_missing_snapshots_as_zero():
    row = analyze_reconciliation_event(
        "MUU",
        freeze(),
        [hb(10_000), hb(20_000), hb(35_000), burn(20_000, 40.0)],
        [supply(10_000, 150.0)],
        15_000,
        35_000,
        60_000,
    )
    deltas = row["burn_window_balance_deltas"]
    assert deltas["complete"] is False
    assert deltas["hotwallet_delta_raw_units"] is None
    assert deltas["unlabeled_delta_raw_units"] is None
