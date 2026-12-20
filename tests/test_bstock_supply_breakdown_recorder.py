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
    assert len(calls) == 15 and set(calls) == {hex(100)}
    assert row["unlabeled_raw_units"] == -1.0
    assert row["errors"]["unlabeled_balance"] == "negative unlabeled balance at pinned block"


def test_bool_and_address_results():
    from scripts.bstock_supply_breakdown_recorder import address_hex_result, bool_hex_quantity

    assert bool_hex_quantity(hex(1)) is True
    assert bool_hex_quantity(hex(0)) is False
    assert address_hex_result("0x" + "0" * 24 + "a" * 40) == "0x" + "a" * 40



def test_missing_block_number_returns_error_row(monkeypatch):
    import scripts.bstock_supply_breakdown_recorder as recorder

    def failing_rpc(session, endpoint, method, params, timeout_secs):
        raise RuntimeError("rpc unavailable")

    monkeypatch.setattr(recorder, "rpc_call", failing_rpc)
    row = recorder.snapshot_supply_breakdown(None, "MUU", "0x" + "1" * 40, {"hot": "0x" + "2" * 40}, 0.01)
    assert row["block_number"] is None
    assert row["contract_state"] is None
    assert row["labeled_balances"]["hot"]["raw_balance"] is None



def test_role_merge_never_overwrites_configured_label():
    from scripts.bstock_supply_breakdown_recorder import merge_role_addresses

    configured = {"issuer_role_0": "0x" + "1" * 40}
    discovered = {"issuer": ["0x" + "2" * 40]}
    merged = merge_role_addresses(configured, discovered)
    assert merged["issuer_role_0"] == "0x" + "1" * 40
    assert merged["issuer_role_0_2"] == "0x" + "2" * 40
