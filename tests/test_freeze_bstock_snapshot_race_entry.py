from scripts.freeze_bstock_snapshot_race_entry import freeze_entry, read_rows, sweep_notional, sweep_quantity


def spot_depth(symbol="CRM", recv_ms=1_000):
    return {
        "type": "spot_ws_partial_depth",
        "symbol": symbol,
        "recv_ms": recv_ms,
        "data": {"bids": [[99.0, 10.0]], "asks": [[100.0, 20.0], [101.0, 20.0]]},
    }


def fut_depth(symbol="CRMUSDT", recv_ms=1_000):
    return {
        "event": "depthUpdate",
        "symbol": symbol,
        "recv_ms": recv_ms,
        "data": {"b": [[99.5, 20.0], [99.4, 20.0]], "a": [[99.6, 20.0]]},
    }


def test_sweep_notional_walks_levels():
    out = sweep_notional([[100.0, 5.0], [101.0, 5.0]], 750.0, "buy_spot")
    assert out["complete"] is True
    assert out["quantity"] > 7.4
    assert len(out["levels"]) == 2


def test_sweep_quantity_walks_levels():
    out = sweep_quantity([[99.0, 5.0], [98.0, 5.0]], 7.0, "short_perp")
    assert out["complete"] is True
    assert out["quantity"] == 7.0
    assert len(out["levels"]) == 2


def test_freeze_entry_freezes_with_exact_causal_depth():
    out = freeze_entry([spot_depth()], [fut_depth()], "CRM", 10_000_000, 1_000, 19.0, 1000.0)
    assert out["status"] == "frozen_entry"
    assert out["entry"]["spot_buy"]["quantity"] == 10.0
    assert out["entry"]["perp_short"]["quantity"] == 10.0
    assert out["freeze_sha256"]


def test_freeze_entry_fails_closed_without_fresh_depth():
    out = freeze_entry([spot_depth(recv_ms=1_000)], [], "CRM", 10_000_000, 200_000, 19.0, 1000.0)
    assert out["status"] == "fail_closed_missing_causal_executable_depth"


def test_futures_recv_unix_is_accepted_as_causal_timestamp():
    fut = fut_depth()
    del fut["recv_ms"]
    fut["recv_unix"] = 1.0
    out = freeze_entry([spot_depth()], [fut], "CRM", 10_000_000, 1_000, 19.0, 1000.0)
    assert out["status"] == "frozen_entry"


def test_spot_symbol_input_is_normalized_to_canonical_base():
    out = freeze_entry([spot_depth()], [fut_depth()], "CRMBUSDT", 10_000_000, 1_000, 19.0, 1000.0)
    assert out["status"] == "frozen_entry"
    assert out["symbol"] == "CRM"
    assert out["perp_symbol"] == "CRMUSDT"


def test_submillisecond_futures_quote_after_decision_is_not_causal():
    fut = fut_depth()
    del fut["recv_ms"]
    fut["recv_unix"] = 1.0005
    out = freeze_entry([spot_depth()], [fut], "CRM", 10_000_000, 1_000, 19.0, 1000.0)
    assert out["status"] == "fail_closed_missing_causal_executable_depth"
    assert out["futures_depth_found"] is False


def test_read_rows_can_full_read_after_tail_fallback(tmp_path):
    path = tmp_path / "tape.jsonl"
    path.write_text('{"a":1}\n{"a":2}\n')
    assert len(read_rows([path], tail_bytes=10)) == 1
    assert len(read_rows([path], tail_bytes=None)) == 2


def test_read_rows_keep_filters_symbols_before_materializing(tmp_path):
    path = tmp_path / "tape.jsonl"
    path.write_text('{"symbol":"CRM","type":"spot_ws_partial_depth"}\n{"symbol":"SPY","type":"spot_ws_partial_depth"}\n')
    rows = read_rows([path], tail_bytes=None, keep=lambda row: row.get("symbol") == "CRM")
    assert [row["symbol"] for row in rows] == ["CRM"]


def test_spot_depth20_rest_rows_are_accepted():
    rest = {
        "type": "spot_depth20",
        "symbol": "CRM",
        "recv_ms": 1_000,
        "bids": [[99.0, 10.0]],
        "asks": [[100.0, 20.0], [101.0, 20.0]],
    }
    out = freeze_entry([rest], [fut_depth()], "CRM", 10_000_000, 1_000, 19.0, 1000.0)
    assert out["status"] == "frozen_entry"
    assert out["entry"]["spot_buy"]["quantity"] == 10.0


def test_quote_cutoff_excludes_same_millisecond_depth_conservatively():
    out = freeze_entry(
        [spot_depth(recv_ms=1_000)],
        [fut_depth(recv_ms=1_000)],
        "CRM",
        10_000_000,
        1_000,
        19.0,
        1000.0,
        quote_cutoff_ms=999,
    )
    assert out["status"] == "fail_closed_missing_causal_executable_depth"
