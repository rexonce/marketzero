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
