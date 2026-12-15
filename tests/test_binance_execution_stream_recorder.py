import json

from scripts.binance_execution_stream_recorder import (
    HourlyJsonlWriter,
    normalize_combined_row,
    should_record_quote,
    stream_url,
)


def test_normalize_book_ticker_row():
    row = normalize_combined_row({
        "stream": "nvdausdt@bookTicker",
        "data": {"e": "bookTicker", "s": "NVDAUSDT", "b": "100.0", "a": "100.1"},
    }, 10.0)
    assert row["event"] == "bookTicker"
    assert row["symbol"] == "NVDAUSDT"
    assert row["recv_unix"] == 10.0


def test_normalize_rejects_unknown_or_malformed_rows():
    assert normalize_combined_row({"stream": "x", "data": {"e": "other", "s": "X"}}, 1.0) is None
    assert normalize_combined_row({"stream": "x"}, 1.0) is None


def test_quote_throttle_uses_per_symbol_interval():
    assert should_record_quote(None, 10.0, 1.0)
    assert not should_record_quote(9.5, 10.0, 1.0)
    assert should_record_quote(8.9, 10.0, 1.0)


def test_stream_url_includes_trade_and_quote_streams():
    url = stream_url(["NVDAUSDT", "CRCLUSDT"])
    assert url.startswith("wss://fstream.binancefuture.com/stream?streams=")
    assert "nvdausdt@bookTicker" in url
    assert "nvdausdt@aggTrade" in url
    assert "crclusdt@bookTicker" in url


def test_hourly_gzip_writer_roundtrip(tmp_path):
    writer = HourlyJsonlWriter(tmp_path)
    writer.write({"event": "aggTrade", "x": 1})
    writer.close()
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    with open(files[0], encoding="utf-8") as handle:
        assert json.loads(handle.readline()) == {"event": "aggTrade", "x": 1}
