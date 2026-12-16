from scripts.scan_bstock_multiplier_precommitments import contracts_from_assets, data_words, seen_keys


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
