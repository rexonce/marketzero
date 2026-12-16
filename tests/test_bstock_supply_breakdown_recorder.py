from scripts.bstock_supply_breakdown_recorder import uint256_hex_quantity


def test_uint256_hex_quantity():
    assert uint256_hex_quantity(hex(10**18)) == 1.0
    assert uint256_hex_quantity(None) is None


def test_snapshot_uses_one_pinned_block(monkeypatch):
    import scripts.bstock_supply_breakdown_recorder as recorder

    calls = []

    def fake_rpc(session, endpoint, method, params, timeout_secs):
        if method == "eth_blockNumber":
            return hex(100)
        calls.append(params[1])
        return hex(2 * 10**18) if params[0]["data"].startswith(recorder.BALANCE_OF_SELECTOR) else hex(10**18)

    monkeypatch.setattr(recorder, "rpc_call", fake_rpc)
    row = recorder.snapshot_supply_breakdown(None, "MUU", "0x" + "1" * 40, {"hot": "0x" + "2" * 40}, 1.0)
    assert row["block_number"] == 100
    assert calls == [hex(100), hex(100)]
    assert row["unlabeled_raw_units"] == -1.0
    assert row["errors"]["unlabeled_balance"] == "negative unlabeled balance at pinned block"
