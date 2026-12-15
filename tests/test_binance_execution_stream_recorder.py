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


def test_stream_url_routes_public_and_market_streams():
    public = stream_url(["NVDAUSDT", "CRCLUSDT"], "public")
    market = stream_url(["NVDAUSDT", "CRCLUSDT"], "market")
    assert public.startswith("wss://fstream.binance.com/public/stream?streams=")
    assert market.startswith("wss://fstream.binance.com/market/stream?streams=")
    assert "nvdausdt@bookTicker" in public
    assert "nvdausdt@aggTrade" not in public
    assert "nvdausdt@aggTrade" in market
    assert "nvdausdt@bookTicker" not in market
    assert "crclusdt@bookTicker" in public


def test_hourly_gzip_writer_roundtrip(tmp_path):
    writer = HourlyJsonlWriter(tmp_path)
    writer.write({"event": "aggTrade", "x": 1})
    writer.close()
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    with open(files[0], encoding="utf-8") as handle:
        assert json.loads(handle.readline()) == {"event": "aggTrade", "x": 1}


def test_public_stream_can_include_partial_depth():
    from scripts.binance_execution_stream_recorder import stream_url
    url = stream_url(["NVDAUSDT"], "public", depth_levels=20, depth_update_ms=500)
    assert "nvdausdt@bookTicker" in url
    assert "nvdausdt@depth20@500ms" in url


def test_depth_update_normalizes():
    from scripts.binance_execution_stream_recorder import normalize_combined_row
    row = normalize_combined_row({"stream": "nvdausdt@depth20@500ms", "data": {"e": "depthUpdate", "s": "NVDAUSDT", "b": [], "a": []}}, 1.0)
    assert row is not None
    assert row["event"] == "depthUpdate"


def test_mark_price_stream_url_and_normalization():
    market = stream_url(["NVDAUSDT"], "market", include_mark_price=True)
    assert "nvdausdt@aggTrade" in market
    assert "nvdausdt@markPrice@1s" in market
    row = normalize_combined_row({
        "stream": "nvdausdt@markPrice@1s",
        "data": {"e": "markPriceUpdate", "s": "NVDAUSDT", "p": "100", "i": "99.9", "r": "0.0001", "T": 1},
    }, 2.0)
    assert row is not None
    assert row["event"] == "markPriceUpdate"
    assert row["symbol"] == "NVDAUSDT"
