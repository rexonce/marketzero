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
    rows = [{"transaction_hash": "0xabc", "log_index": 3}]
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
