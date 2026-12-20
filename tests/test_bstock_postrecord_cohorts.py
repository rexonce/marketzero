import json

from scripts.analyze_bstock_postrecord_cohorts import analyze, parse_time


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_postrecord_cohort_bounds_and_migration(tmp_path):
    transfers = tmp_path / "transfers.jsonl"
    holders = tmp_path / "holders.jsonl"
    record = parse_time("2026-12-10T01:00:00Z")
    write_jsonl(transfers, [
        {"transaction_hash": "old", "log_index": 0, "block_timestamp_unix": record / 1000 - 10, "from": "0xhot", "to": "0xuser", "amount_raw_units": 10.0, "transfer_type": "transfer"},
        {"transaction_hash": "a", "log_index": 0, "block_timestamp_unix": record / 1000 + 10, "from": "0xhot", "to": "0xuser", "amount_raw_units": 5.0, "transfer_type": "transfer"},
        {"transaction_hash": "b", "log_index": 0, "block_timestamp_unix": record / 1000 + 20, "from": "0xuser", "to": "0xhot", "amount_raw_units": 2.0, "transfer_type": "transfer"},
        {"transaction_hash": "c", "log_index": 0, "block_timestamp_unix": record / 1000 + 30, "from": "0x0000000000000000000000000000000000000000", "to": "0xminted", "amount_raw_units": 4.0, "transfer_type": "mint"},
    ])
    write_jsonl(holders, [{"captured_ms": record + 100_000, "captured_utc": "2026-12-10T01:01:40Z", "holders": [
        {"address": "0xuser", "raw_balance": 8.0},
        {"address": "0xminted", "raw_balance": 4.0},
        {"address": "0xhot", "raw_balance": 100.0},
    ]}])
    result = analyze("MUU", [transfers], holders, {"0xhot": "hotwallet"}, record, transfer_coverage_start_ms=record)
    rows = {row["address"]: row for row in result["holders"]}
    assert rows["0xuser"]["postrecord_retained_lower_bound_raw_units"] == 3.0
    assert rows["0xuser"]["postrecord_retained_upper_bound_raw_units"] == 5.0
    assert rows["0xuser"]["labeled_migration_inflow_raw_units"] == 5.0
    assert rows["0xminted"]["postrecord_retained_lower_bound_raw_units"] == 4.0
    assert result["postrecord_retained_lower_bound_raw_units"] == 7.0
    assert result["postrecord_retained_upper_bound_raw_units"] == 9.0


def test_before_time_excludes_future_transfers_and_holders(tmp_path):
    transfers = tmp_path / "transfers.jsonl"
    holders = tmp_path / "holders.jsonl"
    record = parse_time("2026-12-10T01:00:00Z")
    before = record + 15_000
    write_jsonl(transfers, [
        {"transaction_hash": "a", "log_index": 0, "block_timestamp_unix": record / 1000 + 10, "from": "0xhot", "to": "0xuser", "amount_raw_units": 5.0, "transfer_type": "transfer"},
        {"transaction_hash": "b", "log_index": 0, "block_timestamp_unix": record / 1000 + 20, "from": "0xhot", "to": "0xuser", "amount_raw_units": 5.0, "transfer_type": "transfer"},
    ])
    write_jsonl(holders, [
        {"captured_ms": record + 10_000, "holders": [{"address": "0xuser", "raw_balance": 8.0}]},
        {"captured_ms": record + 20_000, "holders": [{"address": "0xuser", "raw_balance": 13.0}]},
    ])
    result = analyze("MUU", [transfers], holders, {"0xhot": "hotwallet"}, record, before, transfer_coverage_start_ms=record)
    assert result["holder_snapshot_utc"] is None
    assert result["transfer_rows"] == 1
    assert result["postrecord_retained_upper_bound_raw_units"] == 5.0



def test_missing_transfer_coverage_nulls_bounds():
    import json
    from pathlib import Path
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        transfers = Path(td) / "transfers.jsonl"
        holders = Path(td) / "holders.jsonl"
        record = parse_time("2026-12-10T01:00:00Z")
        write_jsonl(transfers, [{"transaction_hash": "a", "log_index": 0, "block_timestamp_unix": record / 1000 + 10, "from": "0xhot", "to": "0xuser", "amount_raw_units": 5.0, "transfer_type": "transfer"}])
        write_jsonl(holders, [{"captured_ms": record + 100_000, "holders": [{"address": "0xuser", "raw_balance": 8.0}]}])
        result = analyze("MUU", [transfers], holders, {"0xhot": "hotwallet"}, record)
        assert result["postrecord_retained_upper_bound_raw_units"] is None
        assert result["cohort_bounds_valid"] is False
        assert "transfer_coverage_start" in result["coverage_status"]


def test_missing_holder_snapshot_does_not_fabricate_zero_holdings():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        transfers = Path(td) / "transfers.jsonl"
        holders = Path(td) / "holders.jsonl"
        record = parse_time("2026-12-10T01:00:00Z")
        write_jsonl(transfers, [])
        write_jsonl(holders, [{"captured_ms": record + 100_000, "holders": [{"address": "0xuser", "raw_balance": 8.0}]}])
        result = analyze("MUU", [transfers], holders, {"0xhot": "hotwallet"}, record, record + 10_000, transfer_coverage_start_ms=record)
        assert result["holders"] == []
        assert result["current_unlabeled_raw_units"] is None
        assert "no_holder_snapshot" in result["coverage_status"]


def test_untimed_transfer_invalidates_bounds(tmp_path):
    transfers = tmp_path / "transfers.jsonl"
    holders = tmp_path / "holders.jsonl"
    record = parse_time("2026-12-10T01:00:00Z")
    write_jsonl(transfers, [{"transaction_hash": "u", "log_index": 0, "from": "0xhot", "to": "0xuser", "amount_raw_units": 5.0, "transfer_type": "transfer"}])
    write_jsonl(holders, [{"captured_ms": record + 100_000, "holders": [{"address": "0xuser", "raw_balance": 8.0}]}])
    result = analyze("MUU", [transfers], holders, {"0xhot": "hotwallet"}, record, transfer_coverage_start_ms=record)
    assert result["untimed_transfer_rows_excluded"] == 1
    assert result["postrecord_retained_upper_bound_raw_units"] is None


def test_timestamped_duplicate_replaces_untimed_copy(tmp_path):
    transfers = tmp_path / "transfers.jsonl"
    holders = tmp_path / "holders.jsonl"
    record = parse_time("2026-12-10T01:00:00Z")
    untimed = {"transaction_hash": "same", "log_index": 0, "from": "0xhot", "to": "0xuser", "amount_raw_units": 5.0, "transfer_type": "transfer"}
    timed = dict(untimed, block_timestamp_unix=record / 1000 + 10)
    write_jsonl(transfers, [untimed, timed])
    write_jsonl(holders, [{"captured_ms": record + 100_000, "holders": [{"address": "0xuser", "raw_balance": 8.0}]}])
    result = analyze("MUU", [transfers], holders, {"0xhot": "hotwallet"}, record, transfer_coverage_start_ms=record)
    assert result["untimed_transfer_rows_excluded"] == 0
    assert result["cohort_bounds_valid"] is True
    assert result["postrecord_retained_upper_bound_raw_units"] == 5.0
