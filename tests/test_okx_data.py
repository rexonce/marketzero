from marketzero.okx_data import estimate_book_cost


def test_estimate_book_cost_walks_linear_swap_depth():
    book = {
        "bids": [["99.9", "100"], ["99.8", "100"]],
        "asks": [["100.1", "1"], ["100.2", "100"]],
    }
    # ctVal 1 means each contract at 100.1 is $100.1 notional; a $200 buy
    # consumes the first level and part of the second.
    out = estimate_book_cost(book, "buy", 200.0, 1.0)
    assert out["complete"]
    assert abs(out["avg_price"] - (200.0 / ((100.1 / 100.1) + (99.9 / 100.2)))) < 1e-9
    assert 14.0 < out["cost_bps"] < 16.0
    sell = estimate_book_cost(book, "sell", 100.0, 1.0)
    assert sell["cost_bps"] > 0.0
    assert sell["filled_notional"] == 100.0


def test_fetch_funding_history_since_accepts_timezone_start(monkeypatch):
    import pandas as pd
    import marketzero.okx_data as od
    page = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "last_funding_rate": [0.0, 0.0],
    })
    monkeypatch.setattr(od, "fetch_funding_history", lambda *a, **k: page)
    out = od.fetch_funding_history_since("BTCUSDT", "2025-12-31T00:00:00Z")
    assert len(out) == 2


def test_apply_rebalance_band_preserves_small_nonzero_deviations():
    import numpy as np
    from scripts.funding_carry_paper import apply_rebalance_band
    state = np.array([0.100, -0.100, 0.100])
    target = np.array([0.105, -0.105, 0.0])
    out = apply_rebalance_band(target, state, 0.01)
    assert out[0] == state[0]
    assert out[1] == state[1]
    assert out[2] == 0.0


def test_stored_weight_quantization_matches_band_boundary():
    import numpy as np
    from scripts.funding_carry_paper import apply_rebalance_band, stored_weight_vector

    raw_target = np.array([0.0100004])
    state = np.zeros(1)
    stored = stored_weight_vector(raw_target)
    assert stored[0] == 0.01
    assert apply_rebalance_band(stored, state, 0.01)[0] == 0.0


def test_okx_positioning_wrappers_parse_public_rows(monkeypatch):
    import marketzero.okx_data as od

    def fake_get(path, params, timeout=15):
        if path == "/api/v5/public/funding-rate":
            return [{"fundingRate": "0.0001", "fundingTime": "123"}]
        if path == "/api/v5/public/open-interest":
            return [{"oiUsd": "1000.5"}]
        if path == "/api/v5/rubik/stat/contracts/long-short-account-ratio":
            return [["456", "2.5"]]
        return []

    monkeypatch.setattr(od, "_get_json", fake_get)
    assert od.fetch_funding_rate_snapshot("BTCUSDT")["fundingRate"] == "0.0001"
    assert od.fetch_open_interest("BTCUSDT")["oiUsd"] == "1000.5"
    assert od.fetch_long_short_account_ratio("BTCUSDT") == {
        "ts": 456, "long_short_ratio": 2.5,
    }


def test_metrics_snapshot_combines_liquidity_and_positioning(monkeypatch):
    from scripts import okx_metrics_recorder as rec

    monkeypatch.setattr(rec, "fetch_swap_instrument", lambda sym: {"ctVal": "1"})
    monkeypatch.setattr(rec, "fetch_order_book", lambda sym, depth=20: {
        "bids": [["99.9", "10"]], "asks": [["100.1", "10"]], "ts": 1,
    })
    monkeypatch.setattr(rec, "fetch_funding_rate_snapshot", lambda sym: {
        "fundingRate": "0.0001", "settFundingRate": "0.0002",
        "fundingTime": "123", "settState": "settled",
    })
    monkeypatch.setattr(rec, "fetch_open_interest", lambda sym: {"oiUsd": "1000"})
    monkeypatch.setattr(rec, "fetch_long_short_account_ratio", lambda sym: {"long_short_ratio": 2.0})
    monkeypatch.setattr(rec, "fetch_liquidation_orders", lambda sym, limit=20: [{
        "details": [{"sz": "2", "bkPx": "100"}],
    }])
    out = rec.collect_metrics_snapshot(["BTCUSDT"], {}, pause_secs=0.0)
    row = out["assets"][0]
    assert row["next_funding_rate"] == 0.0001
    assert row["settled_funding_rate"] == 0.0002
    assert row["oi_usd"] == 1000.0
    assert row["liquidation_notional_usdt"] == 200.0
    assert row["bid_depth_10bps_usdt"] == 999.0


def test_metrics_snapshot_preserves_row_when_ratio_is_rate_limited(monkeypatch):
    from scripts import okx_metrics_recorder as rec

    monkeypatch.setattr(rec, "fetch_swap_instrument", lambda sym: {"ctVal": "1"})
    monkeypatch.setattr(rec, "fetch_order_book", lambda sym, depth=20: {
        "bids": [["99.9", "10"]], "asks": [["100.1", "10"]], "ts": 1,
    })
    monkeypatch.setattr(rec, "fetch_funding_rate_snapshot", lambda sym: {"fundingRate": "0.0001"})
    monkeypatch.setattr(rec, "fetch_open_interest", lambda sym: {"oiUsd": "1000"})

    def rate_limited(sym):
        raise ValueError("rate limited")

    monkeypatch.setattr(rec, "fetch_long_short_account_ratio", rate_limited)
    monkeypatch.setattr(rec, "fetch_liquidation_orders", lambda sym, limit=20: [])
    out = rec.collect_metrics_snapshot(["BTCUSDT"], {}, pause_secs=0.0)
    row = out["assets"][0]
    assert "error" not in row
    assert row["next_funding_rate"] == 0.0001
    assert row["long_short_ratio"] is None
    assert row["metric_errors"]["long_short_ratio"] == "rate limited"


def test_metrics_snapshot_hides_pending_settlement_rate(monkeypatch):
    from scripts import okx_metrics_recorder as rec

    monkeypatch.setattr(rec, "fetch_swap_instrument", lambda sym: {"ctVal": "1"})
    monkeypatch.setattr(rec, "fetch_order_book", lambda sym, depth=20: {
        "bids": [["99.9", "10"]], "asks": [["100.1", "10"]], "ts": 1,
    })
    monkeypatch.setattr(rec, "fetch_funding_rate_snapshot", lambda sym: {
        "fundingRate": "0.0001", "settFundingRate": "0.0002", "settState": "processing",
    })
    monkeypatch.setattr(rec, "fetch_open_interest", lambda sym: {})
    monkeypatch.setattr(rec, "fetch_long_short_account_ratio", lambda sym: {})
    monkeypatch.setattr(rec, "fetch_liquidation_orders", lambda sym, limit=20: [])
    row = rec.collect_metrics_snapshot(["BTCUSDT"], {}, pause_secs=0.0)["assets"][0]
    assert row["settled_funding_rate"] is None
    assert row["settlement_state"] == "processing"


def test_metrics_snapshot_marks_failed_liquidations_as_missing(monkeypatch):
    from scripts import okx_metrics_recorder as rec

    monkeypatch.setattr(rec, "fetch_swap_instrument", lambda sym: {"ctVal": "1"})
    monkeypatch.setattr(rec, "fetch_order_book", lambda sym, depth=20: {
        "bids": [["99.9", "10"]], "asks": [["100.1", "10"]], "ts": 1,
    })
    monkeypatch.setattr(rec, "fetch_funding_rate_snapshot", lambda sym: {})
    monkeypatch.setattr(rec, "fetch_open_interest", lambda sym: {})
    monkeypatch.setattr(rec, "fetch_long_short_account_ratio", lambda sym: {})

    def failed(sym, limit=20):
        raise ValueError("unavailable")

    monkeypatch.setattr(rec, "fetch_liquidation_orders", failed)
    row = rec.collect_metrics_snapshot(["BTCUSDT"], {}, pause_secs=0.0)["assets"][0]
    assert row["liquidation_count"] is None
    assert row["liquidation_notional_usdt"] is None
    assert row["metric_errors"]["liquidations"] == "unavailable"


def test_okx_klines_keep_quote_volume(monkeypatch):
    import marketzero.okx_data as od

    monkeypatch.setattr(od, "_get_json", lambda path, params=None: [[
        "1704067200000", "100", "101", "99", "100.5", "12", "120", "1206.0", "1",
    ]])
    df = od.fetch_swap_klines("BTCUSDT", bar="4H", limit=1)
    assert float(df.iloc[0]["volume_quote"]) == 1206.0


def test_update_okx_funding_cache_backfills_nonoverlapping_gap(tmp_path, monkeypatch):
    import pandas as pd
    import marketzero.okx_data as od

    cache_dir = tmp_path / "funding"
    cache_dir.mkdir()
    old = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "last_funding_rate": [0.001, 0.001],
    })
    old.to_csv(cache_dir / "btcusdt_funding.csv", index=False)
    fresh = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-02-01", "2026-02-02"]),
        "last_funding_rate": [0.002, 0.002],
    })
    backfill = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-01-02", "2026-01-15", "2026-02-01", "2026-02-02"]),
        "last_funding_rate": [0.001, 0.0015, 0.002, 0.002],
    })
    calls = []
    monkeypatch.setattr(od, "fetch_funding_history", lambda *a, **k: fresh.copy())

    def fake_since(symbol, start, **kwargs):
        calls.append(pd.Timestamp(start))
        return backfill.copy()

    monkeypatch.setattr(od, "fetch_funding_history_since", fake_since)
    out = od.update_okx_funding_cache("BTCUSDT", cache_dir, pause_secs=0.0)
    assert calls == [pd.Timestamp("2026-01-02")]
    got = pd.to_datetime(out["calc_time"]).dt.strftime("%Y-%m-%d").tolist()
    assert got == ["2026-01-01", "2026-01-02", "2026-01-15", "2026-02-01", "2026-02-02"]


def test_fetch_swap_klines_can_request_forward_adjustment(monkeypatch):
    import marketzero.okx_data as od
    seen = {}

    def fake_get(path, params, timeout=15):
        seen.update(params)
        return [["1797004800000", "1", "1", "1", "1", "1", "1", "1", "1"]]

    monkeypatch.setattr(od, "_get_json", fake_get)
    od.fetch_swap_klines("NVDAUSDT", adjust="forward")
    assert seen["adjust"] == "forward"


def test_adjusted_klines_use_separate_cache_path():
    from marketzero.okx_data import okx_klines_cache_path
    plain = okx_klines_cache_path("NVDAUSDT", "cache", bar="4H")
    adjusted = okx_klines_cache_path("NVDAUSDT", "cache", bar="4H", adjust="forward")
    assert plain.name == "nvdausdt_4h.csv"
    assert adjusted.name == "nvdausdt_4h_forward.csv"


def test_fetch_corporate_actions_paginates_and_flattens(monkeypatch):
    import marketzero.okx_data as od
    calls = []

    def fake_get(path, params, timeout=15):
        calls.append(dict(params))
        if "after" not in params:
            return [{"nextAfter": "2", "events": [{"caEventId": "a"}]}]
        return [{"nextAfter": None, "events": [{"caEventId": "b"}]}]

    monkeypatch.setattr(od, "_get_json", fake_get)
    events = od.fetch_corporate_actions("SNXXUSDT")
    assert [e["caEventId"] for e in events] == ["a", "b"]
    assert calls[1]["after"] == "2"


def test_xstock_inst_id():
    from marketzero.okx_data import xstock_inst_id
    assert xstock_inst_id("NVDAUSDT") == "XNVDA-USDT"


def test_fetch_funding_archive_month_parses_zip(monkeypatch):
    import io
    import zipfile
    import marketzero.okx_data as od

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("funding.csv", "instrument_name,funding_rate,funding_time\nNVDA-USDT-SWAP,0.0001,1797004800000\n")
    payload = buf.getvalue()

    class Resp:
        status_code = 200
        content = payload

        def raise_for_status(self):
            return None

    monkeypatch.setattr(od.requests, "get", lambda *a, **k: Resp())
    df = od.fetch_funding_archive_month("NVDAUSDT", 2026, 11)
    assert len(df) == 1
    assert df.iloc[0]["funding_rate"] == 0.0001
    assert str(df.iloc[0]["calc_time"]) == "2026-12-11 16:00:00"


def test_update_klines_cache_backfills_adjusted_start(monkeypatch, tmp_path):
    import pandas as pd
    import marketzero.okx_data as od

    def fake_fetch(symbol, bar="4H", limit=300, adjust=None, after_ms=None):
        base = pd.Timestamp("2026-12-14 16:00") if after_ms is None else pd.to_datetime(int(after_ms), unit="ms") - pd.Timedelta(hours=4)
        rows = []
        for k in range(int(limit)):
            ts = base - pd.Timedelta(hours=4 * k)
            rows.append({
                "date": ts, "open": 1.0, "high": 1.0, "low": 1.0,
                "close": 1.0, "volume": 1.0, "volume_quote": 1.0,
            })
        df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").set_index("date")
        return df

    monkeypatch.setattr(od, "fetch_swap_klines", fake_fetch)
    df = od.update_okx_klines_cache(
        "NVDAUSDT", tmp_path, adjust="forward", start="2026-12-14 00:00"
    )
    assert df.index.min() <= pd.Timestamp("2026-12-14 00:00")
    assert (tmp_path / "nvdausdt_4h_forward.csv").exists()


def test_update_xstock_cache_can_backfill_start(monkeypatch, tmp_path):
    import pandas as pd
    import marketzero.okx_data as od

    def fake_fetch(symbol, bar="4H", limit=300, adjust=None, after_ms=None):
        base = pd.Timestamp("2026-12-14 16:00") if after_ms is None else pd.to_datetime(int(after_ms), unit="ms") - pd.Timedelta(hours=4)
        rows = []
        for k in range(int(limit)):
            ts = base - pd.Timedelta(hours=4 * k)
            rows.append({"date": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "volume_quote": 1.0})
        return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").set_index("date")

    monkeypatch.setattr(od, "fetch_xstock_klines", fake_fetch)
    df = od.update_xstock_klines_cache(
        "NVDAUSDT", tmp_path, adjust="forward", start="2026-12-14 00:00"
    )
    assert df.index.min() <= pd.Timestamp("2026-12-14 00:00")
    assert (tmp_path / "xnvdausdt_4h_forward.csv").exists()


def test_reconstruct_weighted_funding_uses_recent_linear_weights():
    import pandas as pd
    from marketzero.okx_data import reconstruct_weighted_funding_rates
    n = 8 * 60
    premium = pd.DataFrame({
        "calc_time": pd.date_range("2026-01-01", periods=n, freq="min"),
        "premium": [0.0] * (n - 1) + [1.0],
    })
    out = reconstruct_weighted_funding_rates(premium, clamp_rate=0.0)
    expected = n / (n * (n + 1) / 2)
    assert out.iloc[-1]["weighted_premium"] == expected
    assert out.iloc[-1]["funding_rate"] == expected


def test_reconstruct_weighted_funding_applies_interest_clamp():
    import pandas as pd
    from marketzero.okx_data import reconstruct_weighted_funding_rates
    n = 8 * 60
    premium = pd.DataFrame({
        "calc_time": pd.date_range("2026-01-01", periods=n, freq="min"),
        "premium": [0.001] * n,
    })
    out = reconstruct_weighted_funding_rates(premium, interest_rate=0.0)
    assert out.iloc[-1]["funding_rate"] == 0.0005


def test_update_okx_funding_cache_backfills_short_fresh_history(tmp_path, monkeypatch):
    import pandas as pd
    import marketzero.okx_data as od

    fresh = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-03-30"]),
        "last_funding_rate": [0.002],
    })
    backfill = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-30"]),
        "last_funding_rate": [0.001, 0.0015, 0.002],
    })
    monkeypatch.setattr(od, "fetch_funding_history", lambda *a, **k: fresh.copy())
    calls = []
    monkeypatch.setattr(
        od, "fetch_funding_history_since",
        lambda symbol, start, **kwargs: calls.append(pd.Timestamp(start)) or backfill.copy(),
    )
    out = od.update_okx_funding_cache(
        "BTCUSDT", tmp_path, pause_secs=0.0, min_events=3, backfill_start="2026-01-01"
    )
    assert calls == [pd.Timestamp("2026-01-01")]
    assert len(out) == 3


def test_corporate_actions_for_symbol_matches_spot_and_perp():
    from marketzero.okx_data import corporate_actions_for_symbol
    events = [{
        "underlying": "NVDA",
        "instruments": [{"instId": "NVDA-USDT-SWAP"}, {"instId": "XNVDA-USDT"}],
    }, {
        "underlying": "TSLA",
        "instruments": [{"instId": "TSLA-USDT-SWAP"}, {"instId": "XTSLA-USDT"}],
    }]
    got = corporate_actions_for_symbol("NVDAUSDT", events)
    assert len(got) == 1
    assert got[0]["underlying"] == "NVDA"


def test_select_numeric_tier_uses_covering_size():
    from marketzero.okx_data import select_numeric_tier
    tiers = [
        {"tier": "2", "maxSz": "100", "imr": "0.05"},
        {"tier": "1", "maxSz": "10", "imr": "0.02"},
    ]
    assert select_numeric_tier(tiers, 9.0)["tier"] == "1"
    assert select_numeric_tier(tiers, 10.0)["tier"] == "1"
    assert select_numeric_tier(tiers, 11.0)["tier"] == "2"
    assert select_numeric_tier(tiers, 101.0)["tier"] == "2"
    assert select_numeric_tier([], 1.0) == {}


def test_adjusted_history_stale_detects_revised_overlap():
    import pandas as pd
    from marketzero.okx_data import _adjusted_history_stale
    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    old = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=idx)
    same = pd.DataFrame({"close": [101.0, 102.0]}, index=idx[1:])
    revised = pd.DataFrame({"close": [50.5, 51.0]}, index=idx[1:])
    assert not _adjusted_history_stale(old, same)
    assert _adjusted_history_stale(old, revised)
