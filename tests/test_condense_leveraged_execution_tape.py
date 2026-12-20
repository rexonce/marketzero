import json

from scripts.condense_binance_leveraged_execution_tape import compact_row, condense_file


def test_condense_file_keeps_only_target_book_and_mark_rows(tmp_path):
    src = tmp_path / "binance_execution_stream_20261216_01.jsonl"
    rows = [
        {"recv_unix": 1.0, "recv_utc": "t", "event": "bookTicker", "symbol": "SQQQUSDT", "data": {"b": "1", "a": "2", "B": "3", "A": "4", "E": 5, "extra": 9}},
        {"recv_unix": 1.1, "recv_utc": "t", "event": "markPriceUpdate", "symbol": "SQQQUSDT", "data": {"p": "1", "i": "1", "r": "0", "T": 2, "E": 5, "extra": 9}},
        {"recv_unix": 1.2, "recv_utc": "t", "event": "aggTrade", "symbol": "SQQQUSDT", "data": {"p": "1"}},
        {"recv_unix": 1.3, "recv_utc": "t", "event": "bookTicker", "symbol": "NVDAUSDT", "data": {"b": "1", "a": "2"}},
    ]
    src.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    dst = tmp_path / "out" / src.name
    assert condense_file(src, dst, {"SQQQ"}) == 2
    kept = [json.loads(line) for line in dst.read_text().splitlines()]
    assert [row["event"] for row in kept] == ["bookTicker", "markPriceUpdate"]
    assert "extra" not in kept[0]["data"]


def test_compact_row_rejects_irrelevant_event():
    assert compact_row({"event": "aggTrade", "data": {}}) is None


def test_condense_file_accepts_standard_json_spacing(tmp_path):
    src = tmp_path / "binance_execution_stream_20261216_01.jsonl"
    row = {"recv_unix": 1.0, "recv_utc": "t", "event": "bookTicker", "symbol": "SQQQUSDT", "data": {"b": "1", "a": "2"}}
    src.write_text(json.dumps(row) + "\n")  # standard json spacing
    dst = tmp_path / "out" / src.name
    assert condense_file(src, dst, {"SQQQ"}) == 1


def test_condense_recent_reprocesses_when_symbol_filter_changes(tmp_path):
    from scripts.condense_binance_leveraged_execution_tape import condense_recent

    raw = tmp_path / "raw"
    raw.mkdir()
    src = raw / "binance_execution_stream_20261216_01.jsonl"
    rows = [
        {"event": "bookTicker", "symbol": "SQQQUSDT", "data": {"b": "1", "a": "2"}},
        {"event": "bookTicker", "symbol": "TQQQUSDT", "data": {"b": "1", "a": "2"}},
    ]
    src.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    out = tmp_path / "out"
    first = condense_recent(raw, out, {"SQQQ"}, 1)
    assert first["files"][0]["rows"] == 1
    assert condense_recent(raw, out, {"SQQQ"}, 1)["files"] == []
    second = condense_recent(raw, out, {"SQQQ", "TQQQ"}, 1)
    assert second["files"][0]["rows"] == 2


def test_condense_file_refuses_to_overwrite_raw_input(tmp_path):
    src = tmp_path / "binance_execution_stream_20261216_01.jsonl"
    src.write_text("")
    try:
        condense_file(src, src, {"SQQQ"})
    except ValueError as exc:
        assert "must not overwrite" in str(exc)
    else:
        raise AssertionError("expected overwrite guard")
