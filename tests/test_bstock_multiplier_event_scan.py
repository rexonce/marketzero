import json

from scripts.scan_bstock_multiplier_events import append_new_rows, parse_multiplier_event, parse_uint256_words


def word(value):
    return f"{value:064x}"


def test_parse_multiplier_event_decodes_fixed_point_values():
    effective = 1_790_121_660
    data = "0x" + word(1_000_000_000_000_000_000) + word(1_009_841_016_242_566_331) + word(effective)
    row = parse_multiplier_event({
        "data": data,
        "blockNumber": hex(123),
        "transactionHash": "0xabc",
        "logIndex": "0x2",
    }, block_unix=1_790_121_600)
    assert row["old_multiplier"] == 1.0
    assert abs(row["new_multiplier"] - 1.0098410162425663) < 1e-15
    assert row["effective_at_unix"] == effective
    assert row["block_number"] == 123
    assert row["log_index"] == 2


def test_parse_uint256_words_ignores_incomplete_trailing_word():
    assert parse_uint256_words("0x" + word(1) + "ff") == [1]


def test_append_new_rows_dedupes_exact_events_but_keeps_scan_status(tmp_path):
    out = tmp_path / "events.jsonl"
    row = {"event_type": "bstock_multiplier_exact_event", "symbol": "SQQQ", "transaction_hash": "0xabc", "log_index": 1}
    status = {"event_type": "bstock_multiplier_exact_event_scan", "symbol": "SQQQ", "status": "no_events_in_window"}
    assert append_new_rows(out, [row, row.copy(), status]) == 2
    assert append_new_rows(out, [row.copy(), status]) == 1
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["event_type"] for r in rows].count("bstock_multiplier_exact_event") == 1
    assert [r["event_type"] for r in rows].count("bstock_multiplier_exact_event_scan") == 2


def test_parse_contract_overrides():
    import pytest
    from scripts.scan_bstock_multiplier_events import parse_contract_overrides

    assert parse_contract_overrides(["ewy=0xABC"]) == {"EWY": "0xABC"}
    assert parse_contract_overrides(None) == {}
    with pytest.raises(ValueError):
        parse_contract_overrides(["bad"])


def test_load_registry_contracts(tmp_path):
    import json
    from scripts.scan_bstock_multiplier_events import load_registry_contracts

    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"rows":[{"ticker":"avgo","contract":"0xabc"}]}))
    assert load_registry_contracts([path]) == {"AVGO": "0xabc"}
    assert load_registry_contracts([tmp_path / "missing.json"]) == {}


def test_load_registry_contracts_reads_rwa_jsonl(tmp_path):
    import json
    from scripts.scan_bstock_multiplier_events import load_registry_contracts

    path = tmp_path / "rwa.jsonl"
    rows = [
        {"assets":[{"ticker":"OLD","contract":"0xold"}]},
        {"assets":[{"ticker":"MUU","contract":"0xabc"}]},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert load_registry_contracts([path]) == {"MUU": "0xabc"}
