import json

import pandas as pd
import pytest

from scripts.validate_binance_maker_execution import (
    future_mid_markouts,
    load_depth_midpoints,
    passive_side,
    summarize_markouts,
)


def trades_frame():
    return pd.DataFrame({
        "agg_trade_id": [1, 2, 3],
        "price": [100.0, 100.0, 100.0],
        "quantity": [1.0, 1.0, 2.0],
        "transact_time": [1_000, 2_000, 3_000],
        "is_buyer_maker": [True, False, True],
    })


def test_passive_side_uses_exchange_aggressor_flag():
    assert passive_side(pd.Series([True, False])).tolist() == [1.0, -1.0]


def test_future_mid_markout_signs_and_horizon_alignment():
    midtimes = pd.to_datetime([
        "1970-01-01 00:00:31",
        "1970-01-01 00:00:32",
        "1970-01-01 00:00:33",
    ])
    mids = pd.Series([101.0, 99.0, 101.0], index=midtimes)
    out = future_mid_markouts(trades_frame(), mids, (30,))
    assert len(out) == 3
    assert out.loc[0, "markout_bps"] == pytest.approx(100.0)
    assert out.loc[1, "markout_bps"] == pytest.approx(100.0)
    assert out.loc[2, "markout_bps"] == pytest.approx(100.0)


def test_future_mid_markout_drops_trades_without_future_midpoint():
    mids = pd.Series([101.0], index=pd.to_datetime(["1970-01-01 00:00:31"]))
    out = future_mid_markouts(trades_frame(), mids, (30,))
    assert len(out) == 1
    assert int(out.iloc[0].name) == 0


def test_summarize_markouts_reports_side_balanced_and_weighted_means():
    midtimes = pd.to_datetime(["1970-01-01 00:00:31", "1970-01-01 00:00:32", "1970-01-01 00:00:33"])
    mids = pd.Series([101.0, 99.0, 99.0], index=midtimes)
    out = future_mid_markouts(trades_frame(), mids, (30,))
    summary = summarize_markouts(out)[0]
    assert summary["fills"] == 3
    assert summary["passive_buy_mean_bps"] == pytest.approx(0.0)
    assert summary["passive_sell_mean_bps"] == pytest.approx(100.0)
    assert summary["side_balanced_mean_bps"] == pytest.approx(50.0)
    assert summary["notional_weighted_mean_bps"] == pytest.approx(0.0)


def test_future_mid_markout_supports_microsecond_datetime_index():
    idx = pd.DatetimeIndex(["1970-01-01 00:00:31"], dtype="datetime64[us]")
    mids = pd.Series([101.0], index=idx)
    out = future_mid_markouts(trades_frame(), mids, (30,))
    assert len(out) == 1
    assert out.iloc[0]["markout_bps"] == pytest.approx(100.0)


def test_future_mid_markout_rejects_stale_depth_snapshot():
    idx = pd.to_datetime(["1970-01-01 00:02:01"])
    mids = pd.Series([101.0], index=idx)
    out = future_mid_markouts(trades_frame(), mids, (30,), max_snapshot_delay_seconds=30)
    assert out.empty


def test_one_sided_summary_is_strict_json_serializable():
    idx = pd.to_datetime(["1970-01-01 00:00:31", "1970-01-01 00:00:33"])
    mids = pd.Series([101.0, 101.0], index=idx)
    trades = trades_frame()
    trades["is_buyer_maker"] = True
    out = future_mid_markouts(trades, mids, (30,))
    summary = summarize_markouts(out)[0]
    assert summary["passive_sell_mean_bps"] is None
    json.dumps(summary, allow_nan=False)
