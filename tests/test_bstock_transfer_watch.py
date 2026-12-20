from scripts.bstock_transfer_watch import decode_transfer_log, topic_address

TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"


def log_for(from_topic: str, to_topic: str, value: int) -> dict:
    return {
        "topics": [TOPIC, "0x" + from_topic.rjust(64, "0"), "0x" + to_topic.rjust(64, "0")],
        "data": hex(value),
        "blockNumber": hex(123),
        "transactionHash": "0xabc",
        "logIndex": "0x0",
    }


def test_decode_mint_transfer() -> None:
    row = decode_transfer_log(log_for("0" * 40, "5948602680fe4aea08d98302337a2715b3aadad1", 2 * 10**18), "MUU", "0xcontract", 1000)
    assert row["transfer_type"] == "mint"
    assert row["from"] == "0x" + "0" * 40
    assert row["to"] == "0x5948602680fe4aea08d98302337a2715b3aadad1"
    assert row["amount_raw_units"] == 2.0
    assert row["block_timestamp_unix"] == 1000


def test_decode_burn_transfer() -> None:
    row = decode_transfer_log(log_for("5948602680fe4aea08d98302337a2715b3aadad1", "0" * 40, 10**17), "MUU", "0xcontract", None)
    assert row["transfer_type"] == "burn"
    assert row["amount_raw_units"] == 0.1
    assert row["block_timestamp_unix"] is None


def test_topic_address_keeps_last_twenty_bytes() -> None:
    assert topic_address("0x" + "12" * 32) == "0x" + "12" * 20


def test_scan_once_rejects_nonpositive_chunk(tmp_path) -> None:
    import pytest
    from scripts.bstock_transfer_watch import scan_once

    with pytest.raises(ValueError, match="chunk_blocks"):
        scan_once(tmp_path / "events.jsonl", tmp_path / "state.json", ["MUU"], 1.0, 0, 10, 0)


def test_failed_startup_scan_retries_same_blocks(monkeypatch, tmp_path) -> None:
    import scripts.bstock_transfer_watch as watch

    latest_values = iter([100, 120])
    starts = []

    def fake_rpc(session, method, params, timeout):
        assert method == "eth_blockNumber"
        return hex(next(latest_values)), "rpc", None

    def fake_scan(session, symbol, contract, start_block, end_block, timeout_secs, chunk_blocks):
        starts.append(start_block)
        if len(starts) == 1:
            return [], ["rpc failed"]
        return [], []

    monkeypatch.setattr(watch, "rpc_with_fallback", fake_rpc)
    monkeypatch.setattr(watch, "scan_contract", fake_scan)
    out = tmp_path / "events.jsonl"
    state = tmp_path / "state.json"
    first = watch.scan_once(out, state, ["MUU"], 1.0, 10, 20, 0)
    second = watch.scan_once(out, state, ["MUU"], 1.0, 10, 20, 0)
    assert first["symbols"]["MUU"]["error"] == "rpc failed"
    assert starts == [80, 80]
    assert second["symbols"]["MUU"]["end_block"] == 120


def test_partial_scan_appends_no_rows_and_keeps_cursor(monkeypatch, tmp_path) -> None:
    import scripts.bstock_transfer_watch as watch

    monkeypatch.setattr(watch, "rpc_with_fallback", lambda session, method, params, timeout: (hex(100), "rpc", None))
    row = {"transfer_type": "mint"}
    monkeypatch.setattr(watch, "scan_contract", lambda *args: ([row], ["one chunk failed"]))
    out = tmp_path / "events.jsonl"
    state = tmp_path / "state.json"
    result = watch.scan_once(out, state, ["MUU"], 1.0, 10, 20, 0)
    assert result["symbols"]["MUU"]["transfers"] == 0
    assert sum(1 for line in out.read_text().splitlines() if '"event_type": "bstock_transfer"' in line) == 0
    assert watch.load_state(state)["muu"]["last_scanned_block"] == 79


def test_checkpoint_does_not_rewind_when_tip_lags(monkeypatch, tmp_path) -> None:
    import scripts.bstock_transfer_watch as watch

    latest_values = iter([100, 98])
    monkeypatch.setattr(watch, "rpc_with_fallback", lambda session, method, params, timeout: (hex(next(latest_values)), "rpc", None))
    monkeypatch.setattr(watch, "scan_contract", lambda *args: ([], []))
    out = tmp_path / "events.jsonl"
    state = tmp_path / "state.json"
    watch.scan_once(out, state, ["MUU"], 1.0, 10, 20, 0)
    watch.scan_once(out, state, ["MUU"], 1.0, 10, 20, 0)
    assert watch.load_state(state)["muu"]["last_scanned_block"] == 100


def test_missing_block_timestamp_does_not_discard_transfer(monkeypatch) -> None:
    import scripts.bstock_transfer_watch as watch

    transfer_log = {
        "topics": [
            "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef",
            "0x" + "0" * 64,
            "0x" + "5948602680fe4aea08d98302337a2715b3aadad1".rjust(64, "0"),
        ],
        "data": hex(10**18),
        "blockNumber": hex(123),
        "transactionHash": "0xabc",
        "logIndex": "0x0",
    }

    def fake_rpc(session, method, params, timeout):
        if method == "eth_getLogs":
            return [transfer_log], "rpc", None
        if method == "eth_getBlockByNumber":
            return None, None, "header unavailable"
        raise AssertionError(method)

    monkeypatch.setattr(watch, "rpc_with_fallback", fake_rpc)
    rows, errors = watch.scan_contract(None, "MUU", "0xcontract", 1, 1, 1.0, 10)
    assert errors == []
    assert len(rows) == 1
    assert rows[0]["block_timestamp_unix"] is None
    assert rows[0]["block_timestamp_error"] == "header unavailable"
