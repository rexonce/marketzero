import numpy as np
import pandas as pd

from marketzero.pit_crypto import load_point_in_time_crypto_universe


def _write_series(path, start, periods):
    idx = pd.date_range(start, periods=periods, freq="4h")
    close = np.linspace(100.0, 100.0 + periods - 1, periods)
    df = pd.DataFrame({
        "open": close,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": np.full(periods, 10.0),
    }, index=idx)
    df.to_csv(path)


def test_point_in_time_loader_keeps_young_and_dead_assets_with_mask(tmp_path):
    _write_series(tmp_path / "aaa_4h.csv", "2024-01-01", 24)
    _write_series(tmp_path / "bbb_4h.csv", "2024-01-03", 10)
    _write_series(tmp_path / "ccc_4h.csv", "2024-01-01", 10)
    with np.errstate(all="ignore"):
        u = load_point_in_time_crypto_universe(
            ["AAA", "BBB", "CCC"], "4h", "2024-01-01", tmp_path,
            use_proxy=False, cache_only=True,
        )
    assert u.n_assets == 3
    assert u.active is not None
    aa, bb, cc = u.symbols.index("AAA"), u.symbols.index("BBB"), u.symbols.index("CCC")
    assert u.active[:, aa].all()
    # BBB starts two days (12 bars) after the calendar start.
    assert not u.active[0, bb]
    assert u.active[12, bb]
    # CCC dies after four bars and remains inactive afterwards.
    assert u.active[9, cc]
    assert not u.active[10, cc]
    assert np.all(u.volume[~u.active] == 0.0)
    assert np.isfinite(u.close).all()
    assert np.isfinite(u.close_to_close_ret).all()


def test_point_in_time_mask_marks_long_internal_gaps_inactive(tmp_path):
    idx = pd.date_range("2024-01-01", periods=16, freq="4h")
    keep = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14]
    close = np.linspace(100.0, 105.0, len(keep))
    df = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": 10.0,
    }, index=idx[keep])
    df.to_csv(tmp_path / "gap_4h.csv")
    _write_series(tmp_path / "aaa_4h.csv", "2024-01-01", 16)
    u = load_point_in_time_crypto_universe(
        ["AAA", "GAP"], "4h", "2024-01-01", tmp_path,
        use_proxy=False, cache_only=True,
    )
    gj = u.symbols.index("GAP")
    assert u.active[4, gj]
    assert not u.active[5:9, gj].any()
    assert u.active[9, gj]
    assert u.close_to_close_ret[9, gj] == 0.0
    assert u.open_to_open_ret[9, gj] == 0.0
    assert u.close_to_open_ret[9, gj] == 0.0

def test_point_in_time_baseline_book_masks_inactive_weights_and_features(tmp_path):
    _write_series(tmp_path / "aaa_4h.csv", "2024-01-01", 30)
    _write_series(tmp_path / "bbb_4h.csv", "2024-01-03", 18)
    _write_series(tmp_path / "ccc_4h.csv", "2024-01-01", 15)
    u = load_point_in_time_crypto_universe(
        ["AAA", "BBB", "CCC"], "4h", "2024-01-01", tmp_path,
        use_proxy=False, cache_only=True,
    )
    from marketzero.meta_portfolio import compute_meta_features
    from marketzero.pit_crypto import build_point_in_time_baseline_book

    book = build_point_in_time_baseline_book(u, max_weight=1.0, max_gross_leverage=1.0)
    beta = book.weights[book.action_names.index("MARKET_BETA")]
    assert np.allclose(beta[~u.active], 0.0)
    active_rows = u.active.any(axis=1)
    assert np.allclose(beta[active_rows].sum(axis=1), 1.0)
    feats, names = compute_meta_features(u, book, execution="close")
    assert np.isfinite(feats).all()
    assert len(names) == feats.shape[1]


def test_point_in_time_mask_does_not_future_bridge_short_gaps(tmp_path):
    idx = pd.date_range("2024-01-01", periods=14, freq="4h")
    keep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13]
    close = np.linspace(100.0, 104.0, len(keep))
    df = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": 10.0,
    }, index=idx[keep])
    df.to_csv(tmp_path / "gap_4h.csv")
    _write_series(tmp_path / "aaa_4h.csv", "2024-01-01", 14)
    u = load_point_in_time_crypto_universe(
        ["AAA", "GAP"], "4h", "2024-01-01", tmp_path,
        use_proxy=False, cache_only=True,
    )
    gj = u.symbols.index("GAP")
    assert u.active[10, gj]
    assert not u.active[11, gj]
    assert u.active[12, gj]
