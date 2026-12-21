from scripts.scan_bstock_multiplier_precommitments import MULTIPLIER_TOPIC
from scripts.watch_bstock_multiplier_websocket import direct_event_row, log_symbol, removal_row, subscription_params


def test_subscription_params_covers_all_contracts_and_multiplier_topic():
    params = subscription_params({"AAA": "0x" + "1" * 40, "BBB": "0x" + "2" * 40})
    assert params["topics"] == [MULTIPLIER_TOPIC]
    assert len(params["address"]) == 2


def test_log_symbol_uses_case_insensitive_contract_lookup():
    contracts = {"AAA": "0x" + "a" * 40}
    assert log_symbol({"address": ("0x" + "A" * 40)}, contracts) == "AAA"
    assert log_symbol({"address": ("0x" + "b" * 40)}, contracts) is None


def test_removal_row_preserves_log_key():
    contracts = {"AAA": "0x" + "a" * 40}
    row = removal_row({
        "address": "0x" + "a" * 40,
        "transactionHash": "0xabc",
        "logIndex": "0x2",
        "blockNumber": "0x10",
    }, contracts)
    assert row["event_type"] == "bstock_multiplier_exact_precommitment_removed"
    assert row["symbol"] == "AAA"
    assert row["transaction_hash"] == "0xabc"
    assert row["log_index"] == 2


def test_direct_event_row_decodes_multiplier_without_archive_scan():
    contracts = {"AAA": "0x" + "a" * 40}
    old_multiplier = 1_000_000_000_000_000_000
    new_multiplier = 1_001_000_000_000_000_000
    effective_unix = 1_797_815_100
    data = "0x" + f"{old_multiplier:064x}{new_multiplier:064x}{effective_unix:064x}"
    row = direct_event_row({
        "address": "0x" + "a" * 40,
        "transactionHash": "0xabc",
        "logIndex": "0x2",
        "blockNumber": "0x10",
        "data": data,
    }, contracts)
    assert row is not None
    assert row["symbol"] == "AAA"
    assert row["old_multiplier"] == 1.0
    assert row["new_multiplier"] == 1.001
    assert row["effective_at_unix"] == effective_unix
    assert row["block_unix"] is None
    assert row["lead_seconds"] is None
    assert row["receipt_lead_seconds"] is not None
    assert row["block_timestamp_missing"] is True
    assert direct_event_row({"data": "0x", "transactionHash": "0xabc"}, contracts) is None


def test_scan_current_survives_rpc_failure(monkeypatch, tmp_path):
    import scripts.watch_bstock_multiplier_websocket as watcher
    monkeypatch.setattr(watcher, "load_contracts", lambda path: {"AAA": "0x" + "1" * 40})
    def fail(*args, **kwargs):
        raise TimeoutError("rpc timeout")
    monkeypatch.setattr(watcher, "scan_once", fail)
    assert watcher.scan_current("rpc", tmp_path / "rwa.jsonl", tmp_path / "out.jsonl") == {"AAA": "0x" + "1" * 40}
