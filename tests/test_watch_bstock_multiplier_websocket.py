from scripts.scan_bstock_multiplier_precommitments import MULTIPLIER_TOPIC
from scripts.watch_bstock_multiplier_websocket import log_symbol, removal_row, subscription_params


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


def test_scan_current_survives_rpc_failure(monkeypatch, tmp_path):
    import scripts.watch_bstock_multiplier_websocket as watcher
    monkeypatch.setattr(watcher, "load_contracts", lambda path: {"AAA": "0x" + "1" * 40})
    def fail(*args, **kwargs):
        raise TimeoutError("rpc timeout")
    monkeypatch.setattr(watcher, "scan_once", fail)
    assert watcher.scan_current("rpc", tmp_path / "rwa.jsonl", tmp_path / "out.jsonl") == {"AAA": "0x" + "1" * 40}
