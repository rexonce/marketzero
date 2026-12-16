from scripts.binance_spot_race_stream_recorder import normalize_spot_stream_row, spot_stream_url


def test_spot_stream_url_uses_bstock_symbols_and_all_streams():
    url = spot_stream_url(["MUU", "CRM", "BRKB"], depth_levels=5, depth_update_ms=100)
    assert "muubusdt@aggTrade" in url
    assert "crmbusdt@bookTicker" in url
    assert "brkbbusdt@depth5@100ms" in url


def test_normalize_spot_depth_row():
    row = normalize_spot_stream_row(
        {
            "stream": "muubusdt@depth5@100ms",
            "data": {"lastUpdateId": 1, "bids": [["14.4", "1"]], "asks": [["14.5", "1"]]},
        },
        1_700_000_000.0,
    )
    assert row["type"] == "spot_ws_partial_depth"
    assert row["symbol"] == "MUU"
    assert row["spot_symbol"] == "MUUBUSDT"
    assert row["event_ms"] is None


def test_normalize_spot_trade_row_computes_local_lag():
    row = normalize_spot_stream_row(
        {
            "stream": "crmbusdt@aggTrade",
            "data": {"s": "CRMBUSDT", "T": 1_700_000_000_000, "p": "158", "q": "1", "m": True},
        },
        1_700_000_000.125,
    )
    assert row["type"] == "spot_ws_agg_trade"
    assert row["symbol"] == "CRM"
    assert row["local_lag_ms"] == 125


def test_normalize_rejects_non_bstock_symbol():
    assert normalize_spot_stream_row(
        {"stream": "btcusdt@aggTrade", "data": {"s": "BTCUSDT", "T": 1}},
        1.0,
    ) is None


def test_one_second_spot_depth_stream_omits_interval_suffix():
    url = spot_stream_url(["MUU"], depth_levels=5, depth_update_ms=1000)
    assert "muubusdt@depth5/" in url or url.endswith("muubusdt@depth5")
    assert "muubusdt@depth5@1000ms" not in url
