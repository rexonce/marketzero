import json

from scripts.binance_spot_execution_recorder import (
    bstock_symbol,
    parse_book_ticker_rows,
    parse_depth_row,
    record_spot_execution_data,
)


def test_bstock_symbol_normalization():
    assert bstock_symbol("nvda") == "NVDABUSDT"
    assert bstock_symbol("NVDABUSDT") == "NVDABUSDT"
    assert bstock_symbol("NVDAB") == "NVDABUSDT"


def test_parse_book_ticker_rows_filters_tokenized_stocks():
    row = parse_book_ticker_rows([
        {"symbol": "NVDABUSDT", "bidPrice": "100.0", "bidQty": "2", "askPrice": "101.0", "askQty": "3"},
        {"symbol": "BTCUSDT", "bidPrice": "1", "bidQty": "1", "askPrice": "2", "askQty": "1"},
        {"symbol": "BNBUSDT", "bidPrice": "1", "bidQty": "1", "askPrice": "2", "askQty": "1"},
        {"symbol": "TRBUSDT", "bidPrice": "1", "bidQty": "1", "askPrice": "2", "askQty": "1"},
        {"symbol": "BADBUSDT", "bidPrice": "0", "bidQty": "1", "askPrice": "2", "askQty": "1"},
    ], 123)
    assert list(row["symbols"]) == ["NVDA"]
    out = row["symbols"]["NVDA"]
    assert out["token"] == "NVDAB"
    assert out["mid"] == 100.5
    assert round(out["spread_bps"], 5) == 100.0
    assert row["recv_ms"] == 123


def test_parse_depth_row_preserves_levels():
    row = parse_depth_row("NVDABUSDT", {"lastUpdateId": 7, "bids": [["100", "2"]], "asks": [["101", "3"]]}, 123)
    assert row["symbol"] == "NVDA"
    assert row["token"] == "NVDAB"
    assert row["spot_symbol"] == "NVDABUSDT"
    assert row["bids"] == [[100.0, 2.0]]
    assert row["asks"] == [[101.0, 3.0]]
    assert row["last_update_id"] == 7


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def get(self, url, params=None, timeout=None):
        if url.endswith("bookTicker"):
            return FakeResponse([{"symbol": "NVDABUSDT", "bidPrice": "100", "bidQty": "2", "askPrice": "101", "askQty": "3"}])
        return FakeResponse({"lastUpdateId": 1, "bids": [["100", "2"]], "asks": [["101", "3"]]})


def test_recorder_writes_quote_and_depth_rows(tmp_path, monkeypatch):
    fake = FakeSession()
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.requests.Session", lambda: fake)
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.requests.get", fake.get)
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.time.sleep", lambda _: None)
    record_spot_execution_data(tmp_path, ["NVDA"], max_iterations=1)
    path = next(tmp_path.glob("binance_spot_execution_stream_*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["type"] for row in rows] == ["spot_book_ticker", "spot_depth20"]
    assert rows[0]["symbols"]["NVDA"]["mid"] == 100.5
    assert rows[1]["symbol"] == "NVDA"


def test_quote_only_recording_does_not_require_depth_symbols(tmp_path, monkeypatch):
    fake = FakeSession()
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.requests.Session", lambda: fake)
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.time.sleep", lambda _: None)
    record_spot_execution_data(tmp_path, [], max_iterations=1)
    path = next(tmp_path.glob("binance_spot_execution_stream_*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["type"] for row in rows] == ["spot_book_ticker"]


def test_leveraged_compact_row_filters_candidate_universe():
    from scripts.binance_spot_execution_recorder import leveraged_compact_row

    row = {
        "type": "spot_book_ticker",
        "symbols": {"NVDA": {"mid": 1}, "TQQQ": {"mid": 2}, "SQQQ": {"mid": 3}},
    }
    compact = leveraged_compact_row(row)
    assert compact is not None
    assert list(compact["symbols"]) == ["TQQQ", "SQQQ"]
    assert leveraged_compact_row({"type": "spot_depth20", "symbol": "TQQQ"}) is not None
    assert leveraged_compact_row({"type": "spot_depth20", "symbol": "NVDA"}) is None


def test_parse_agg_trades_row_preserves_causal_trade_fields():
    from scripts.binance_spot_execution_recorder import parse_agg_trades_row

    row = parse_agg_trades_row("MU", [{"a": "9", "p": "100.5", "q": "0.2", "f": "4", "l": "5", "T": "1000", "m": True}], 2000)
    assert row["type"] == "spot_agg_trades"
    assert row["symbol"] == "MU"
    assert row["trades"] == [{"agg_id": 9, "price": 100.5, "quantity": 0.2, "first_trade_id": 4, "last_trade_id": 5, "trade_time_ms": 1000, "buyer_maker": True}]


def test_load_last_agg_ids_recovers_restart_cursor(tmp_path):
    from scripts.binance_spot_execution_recorder import load_last_agg_ids

    path = tmp_path / "binance_spot_execution_stream_20261215_21.jsonl"
    rows = [
        {"type": "spot_book_ticker", "symbols": {}},
        {"type": "spot_agg_trades", "symbol": "MU", "trades": [{"agg_id": 8}, {"agg_id": 12}]},
        {"type": "spot_agg_trades", "symbol": "MU", "trades": [{"agg_id": 10}]},
        {"type": "spot_agg_trades", "symbol": "AVGO", "trades": [{"agg_id": 4}]},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert load_last_agg_ids(tmp_path) == {"MU": 12, "AVGO": 4}


def test_alias_restart_uses_canonical_trade_cursor(tmp_path, monkeypatch):
    prior = tmp_path / "binance_spot_execution_stream_20261215_21.jsonl"
    prior.write_text(json.dumps({"type": "spot_agg_trades", "symbol": "NVDA", "trades": [{"agg_id": 12}]}) + "\n")
    fake = FakeSession()
    calls = []

    def fake_trades(session, base, after_agg_id=None, limit=100):
        calls.append((base, after_agg_id))
        return {"type": "spot_agg_trades", "symbol": "NVDA", "trades": []}

    monkeypatch.setattr("scripts.binance_spot_execution_recorder.requests.Session", lambda: fake)
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.fetch_agg_trades_row", fake_trades)
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.time.sleep", lambda _: None)
    record_spot_execution_data(tmp_path, ["NVDABUSDT"], max_iterations=1)
    assert calls == [("NVDA", 12)]


def test_unknown_depth_symbol_does_not_stop_valid_recording(tmp_path, monkeypatch):
    fake = FakeSession()
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.requests.Session", lambda: fake)
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.requests.get", fake.get)
    monkeypatch.setattr("scripts.binance_spot_execution_recorder.time.sleep", lambda _: None)
    record_spot_execution_data(tmp_path, ["NOTREAL", "NVDA"], max_iterations=1)
    path = next(tmp_path.glob("binance_spot_execution_stream_*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert "spot_book_ticker" in [row["type"] for row in rows]
    assert any(row.get("type") == "spot_depth20" and row.get("symbol") == "NVDA" for row in rows)
