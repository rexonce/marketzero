import json

from scripts.scan_bstock_multiplier_precommitments import contracts_from_assets, coverage_checkpoint, covered_contract_symbols, data_words, seen_keys


def test_contracts_from_assets_uses_symbol_and_valid_contract():
    assets = [
        {"symbol": "MUUB", "contract": "0x" + "1" * 40},
        {"symbol": "SPYB", "contract": "0x" + "2" * 40},
        {"symbol": "BAD", "contract": "not-a-contract"},
    ]
    out = contracts_from_assets(assets)
    assert out == {"MUUB": "0x" + "1" * 40, "SPYB": "0x" + "2" * 40}
    assert out["MUUB"] == "0x" + "1" * 40


def test_data_words_and_seen_keys():
    vals = [10**18, 2 * 10**18, 123]
    data = "0x" + "".join(f"{v:064x}" for v in vals)
    assert data_words(data) == vals
    rows = [{"event_type": "bstock_multiplier_exact_precommitment", "transaction_hash": "0xabc", "log_index": 3}]
    assert seen_keys(rows) == {("0xabc", 3)}


def test_coverage_checkpoint_prefers_complete_checkpoint_and_ignores_legacy_latest():
    rows = [
        {"event_type": "bstock_multiplier_precommitment_scan_heartbeat", "latest_block": 100, "rpc_error_count": 0},
        {"event_type": "bstock_multiplier_precommitment_scan_heartbeat", "latest_block": 150, "coverage_complete_through_block": 120, "rpc_error_count": 1},
    ]
    assert coverage_checkpoint(rows) == 120
    assert coverage_checkpoint([rows[0]]) == 85


def test_covered_contract_symbols_tracks_current_coverage_set():
    rows = [{"event_type": "bstock_multiplier_precommitment_scan_heartbeat", "contract_symbols": ["A", "B"]}]
    assert covered_contract_symbols(rows) == {"A", "B"}


def test_active_keys_replays_removals_and_reinclusions():
    from scripts.scan_bstock_multiplier_precommitments import active_keys
    original = {"event_type": "bstock_multiplier_exact_precommitment", "transaction_hash": "0xabc", "log_index": 2}
    removal = {"event_type": "bstock_multiplier_exact_precommitment_removed", "transaction_hash": "0xabc", "log_index": 2}
    reincluded = dict(original)
    assert active_keys([original, removal]) == set()
    assert active_keys([original, removal, reincluded]) == {("0xabc", 2)}


def test_seen_keys_ignores_removal_only_rows():
    removal = {"event_type": "bstock_multiplier_exact_precommitment_removed", "transaction_hash": "0xabc", "log_index": 2}
    assert seen_keys([removal]) == set()


def test_unconfirmed_legacy_checkpoint_is_rolled_back_once():
    legacy = [{"event_type": "bstock_multiplier_precommitment_scan_heartbeat", "coverage_complete_through_block": 100}]
    upgraded = [{"event_type": "bstock_multiplier_precommitment_scan_heartbeat", "coverage_complete_through_block": 100, "reorg_safety_blocks": 32}]
    assert coverage_checkpoint(legacy, confirmation_blocks=0) == 68
    assert coverage_checkpoint(upgraded, confirmation_blocks=0) == 100
    assert coverage_checkpoint(legacy, confirmation_blocks=15) == 100


def test_timestamp_missing_keys_ignores_timestampless_confirmation_rows():
    from scripts.scan_bstock_multiplier_precommitments import timestamp_missing_keys
    original = {"event_type": "bstock_multiplier_exact_precommitment", "transaction_hash": "0xabc", "log_index": 2, "block_unix": None}
    bad_confirmation = {"event_type": "bstock_multiplier_exact_precommitment_confirmed", "transaction_hash": "0xabc", "log_index": 2, "block_unix": None}
    assert timestamp_missing_keys([original, bad_confirmation]) == {("0xabc", 2)}


def test_timestamp_missing_keys_retries_reinclusion_after_reorg_removal():
    from scripts.scan_bstock_multiplier_precommitments import timestamp_missing_keys
    original = {"event_type": "bstock_multiplier_exact_precommitment", "transaction_hash": "0xabc", "log_index": 2, "block_unix": None}
    confirmation = {"event_type": "bstock_multiplier_exact_precommitment_confirmed", "transaction_hash": "0xabc", "log_index": 2, "block_unix": 123}
    removal = {"event_type": "bstock_multiplier_exact_precommitment_removed", "transaction_hash": "0xabc", "log_index": 2}
    reincluded = dict(original)
    assert timestamp_missing_keys([original, confirmation, removal, reincluded]) == {("0xabc", 2)}


def test_scan_once_backfills_missing_block_timestamp_without_overwrite(monkeypatch, tmp_path):
    import scripts.scan_bstock_multiplier_precommitments as scanner

    out = tmp_path / "events.jsonl"
    direct = {
        "event_type": "bstock_multiplier_exact_precommitment",
        "symbol": "AAA",
        "transaction_hash": "0xabc",
        "log_index": 2,
        "block_number": 190,
        "block_unix": None,
    }
    out.write_text(json.dumps(direct) + "\n")
    contracts = {"AAA": "0x" + "a" * 40}
    scanned = dict(direct, block_unix=1234, lead_seconds=3600)

    monkeypatch.setattr(scanner, "rpc_batch", lambda *args, **kwargs: [{"result": hex(200)}])
    monkeypatch.setattr(scanner, "scan_range_logs", lambda *args, **kwargs: ([("AAA", {"fake": "log"})], []))
    monkeypatch.setattr(scanner, "event_rows", lambda *args, **kwargs: [scanned])

    result = scanner.scan_once("rpc", contracts, out, lookback_blocks=10, confirmation_blocks=0)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    original = rows[0]
    confirmations = [row for row in rows if row.get("event_type") == "bstock_multiplier_exact_precommitment_confirmed"]

    assert result["new_events"] == 0
    assert original["block_unix"] is None
    assert len(confirmations) == 1
    assert confirmations[0]["block_unix"] == 1234
    assert confirmations[0]["lead_seconds"] == 3600
    assert confirmations[0]["transaction_hash"] == "0xabc"
