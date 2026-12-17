from scripts.scan_bstock_multiplier_precommitments import MULTIPLIER_TOPIC
from scripts.watch_bstock_multiplier_websocket import log_symbol, subscription_params


def test_subscription_params_covers_all_contracts_and_multiplier_topic():
    params = subscription_params({"AAA": "0x" + "1" * 40, "BBB": "0x" + "2" * 40})
    assert params["topics"] == [MULTIPLIER_TOPIC]
    assert len(params["address"]) == 2


def test_log_symbol_uses_case_insensitive_contract_lookup():
    contracts = {"AAA": "0x" + "a" * 40}
    assert log_symbol({"address": ("0x" + "A" * 40)}, contracts) == "AAA"
    assert log_symbol({"address": ("0x" + "b" * 40)}, contracts) is None
