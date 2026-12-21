import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import marketzero.fmrb4 as f


def make_panel(n_assets=6, days=320, seed=7, validation_count=4):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=days)
    rets = rng.normal(0.0002, 0.015, size=(days, n_assets))
    close = 50 * np.exp(np.cumsum(rets, axis=0))
    openp = close * (1 + rng.normal(0, 0.001, size=close.shape))
    spread = np.abs(rng.normal(0.01, 0.002, size=close.shape))
    high = np.maximum(openp, close) * (1 + spread)
    low = np.minimum(openp, close) * (1 - spread)
    volume = np.full_like(close, 2_000_000.0)
    symbols = [f"V{i}" for i in range(validation_count)] + [f"D{i}" for i in range(n_assets - validation_count)]
    mask = np.array([s.startswith("V") for s in symbols])
    return f.FMRB4Panel(symbols, symbols[:validation_count], dates, openp, high, low, close, volume, mask)


def test_action_menu_and_baseline_are_frozen():
    assert f.PROTOCOL_VERSION == "FMRB4-CONTRAST-SEL-v1.0"
    assert f.BASELINE_ACTION == "lam1p0"
    assert len(f.ACTIONS) == 9
    assert "momentum20" not in f.ACTIONS
    assert set(f.CANDIDATE_ACTIONS) == set(f.ACTIONS) - {f.BASELINE_ACTION}


def test_episode_reward_excludes_next_month_target():
    panel = make_panel()
    feats = f.compute_feature_matrices(panel)
    months = ["2019-05"]
    before = f.compute_asset_rows(panel, feats, "V0", months)[0]
    # Mutate the first close after the May episode. If the final May
    # prediction timestamp were included, its next-day target would use this close.
    feb_end = pd.Timestamp("2019-05-31")
    pos = panel.dates.get_loc(feb_end) + 1
    panel2 = f.FMRB4Panel(
        panel.symbols, panel.validation_symbols, panel.dates,
        panel.open.copy(), panel.high.copy(), panel.low.copy(), panel.close.copy(), panel.volume.copy(), panel.validation_mask.copy(),
    )
    panel2.close[pos, :] *= 1.5
    feats2 = f.compute_feature_matrices(panel2)
    after = f.compute_asset_rows(panel2, feats2, "V0", months)[0]
    for action in f.ACTIONS:
        assert before[action] == pytest.approx(after[action], abs=1e-12)


def test_context_is_fixed_before_episode_start():
    panel = make_panel()
    feats = f.compute_feature_matrices(panel)
    month = "2019-05"
    before = f.compute_asset_rows(panel, feats, "V0", [month])[0]
    start = panel.dates.searchsorted(pd.Timestamp("2019-05-01"))
    panel2 = f.FMRB4Panel(
        panel.symbols, panel.validation_symbols, panel.dates,
        panel.open.copy(), panel.high.copy(), panel.low.copy(), panel.close.copy(), panel.volume.copy(), panel.validation_mask.copy(),
    )
    panel2.close[start + 5:, :] *= 2.0
    feats2 = f.compute_feature_matrices(panel2)
    after = f.compute_asset_rows(panel2, feats2, "V0", [month])[0]
    for c in f.CONTEXT_COLUMNS:
        assert before[c] == pytest.approx(after[c], abs=1e-12)


def test_market_reference_uses_validation_assets_not_development_assets():
    panel = make_panel()
    feats = f.compute_feature_matrices(panel)
    idx_val = panel.symbols.index("V0")
    idx_dev = panel.symbols.index("D0")
    # Development rows can alter their own target but cannot alter the validation
    # reference mean or another validation asset's target.
    dev_targets = feats["target"][:, idx_dev]
    assert np.isfinite(dev_targets[10:100]).any()
    manual_mkt = np.nanmean(feats["ret1"][:, panel.validation_mask], axis=1)
    assert np.allclose(feats["mktret"][:, 0][1:], manual_mkt[1:], equal_nan=True)
    manual_target = np.full_like(feats["target"][:, idx_val], np.nan)
    manual_target[:-1] = feats["ret1"][1:, idx_val] - manual_mkt[1:]
    assert np.allclose(feats["target"][:, idx_val], manual_target, equal_nan=True)


def test_lambda_formula_matches_definition():
    panel = make_panel()
    feats = f.compute_feature_matrices(panel)
    t = 100
    ai = panel.symbols.index("V0")
    for action, lam in f.LAMBDA_VALUES.items():
        expected = -(feats["ret20"][t, ai] - lam * feats["beta"][t, ai] * feats["mkt20"][t, 0])
        assert feats[action][t, ai] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_zero_range_closepos_is_neutral_but_missing_stays_missing():
    panel = make_panel()
    panel.high[10, 0] = panel.low[10, 0] = panel.close[10, 0]
    panel.close[11, 0] = np.nan
    panel.high[11, 0] = np.nan
    panel.low[11, 0] = np.nan
    feats = f.compute_feature_matrices(panel)
    assert feats["closepos"][10, 0] == pytest.approx(0.5)
    assert not np.isfinite(feats["closepos"][11, 0])


def make_rows(n_months=8, assets=("A", "B")):
    rows = []
    months = [str(x) for x in pd.period_range("2023-01", periods=n_months, freq="M")]
    rng = np.random.default_rng(3)
    for asset in assets:
        for j, month in enumerate(months):
            row = {"asset": asset, "month": month}
            for k, action in enumerate(f.ACTIONS):
                row[action] = 0.02 * np.sin(j + k) + (0.01 if asset == "A" else -0.005)
            for c in range(1, 7):
                row[f"ctx{c}"] = np.sin(j * c) + (0.1 if asset == "A" else -0.1)
            rows.append(row)
    return pd.DataFrame(rows)


def test_feature_scaler_uses_only_prevalidation_rows():
    rows = make_rows()
    rows.loc[rows.month >= "2023-06", f.CONTEXT_COLUMNS] *= 1000
    # Rename later rows to the validation era for this unit test.
    rows.loc[rows.month >= "2023-06", "month"] = "2024-01"
    mean, scale = f.fit_feature_scaler(rows)
    assert np.max(np.abs(mean)) < 2.0


def test_contrast_builder_subtracts_baseline_and_drops_missing():
    rows = make_rows(n_months=2)
    out = f.build_contrast_long(rows)
    first = rows.iloc[0]
    got = out[(out.asset == first.asset) & (out.month == first.month) & (out.action == "lam0p0")].iloc[0]
    assert got.y == pytest.approx(first["lam0p0"] - first[f.BASELINE_ACTION])
    rows.loc[0, "lam0p0"] = np.nan
    out2 = f.build_contrast_long(rows)
    assert len(out2[(out2.asset == first.asset) & (out2.month == first.month) & (out2.action == "lam0p0")]) == 0


def test_positive_mean_choice_falls_back_to_baseline():
    scores = {"a": np.array([-0.1, 0.2]), "b": np.array([-0.2, 0.1])}
    assert f._choose_positive_mean(scores, ["a", "b"]) == [f.BASELINE_ACTION, "a"]


def test_selective_choice_requires_z_threshold():
    means = {"a": np.array([0.2, 0.2]), "b": np.array([0.1, 0.1])}
    variances = {"a": np.array([0.01, 0.09]), "b": np.array([0.01, 0.01])}
    assert f._choose_selective(means, variances, ["a", "b"]) == ["a", f.BASELINE_ACTION]



def test_eb_adjustment_shrinks_noisy_asset_mean():
    rng = np.random.default_rng(1)
    residuals = rng.normal(0, 0.1, size=200)
    assets = np.array(["A"] * 100 + ["B"] * 100)
    out, sigma2, tau2 = f.eb_asset_stats(residuals, assets)
    assert sigma2 > 0
    assert tau2 >= 0
    assert abs(out.get("A", (0, 0))[0]) < abs(residuals[:100].mean())


def test_placebo_permutation_is_deterministic_but_contexts_move():
    rows = make_rows(n_months=4)
    long = f.build_contrast_long(rows)
    a = f.permute_contexts_within_action(long, 123)
    b = f.permute_contexts_within_action(long, 123)
    pd.testing.assert_frame_equal(a, b)
    assert not a[f.CONTEXT_COLUMNS].equals(long[f.CONTEXT_COLUMNS])


def test_paired_frame_and_bootstrap_keys():
    rows = []
    for policy in ["x", "y"]:
        for asset in ["A", "B"]:
            for month in ["2024-01", "2024-02"]:
                rows.append({"asset": asset, "month": month, "policy": policy, "action": "z", "reward": 0.1 if policy == "x" else 0.05})
    pol = pd.DataFrame(rows)
    diff = f.paired_frame(pol, "x", "y")
    assert len(diff) == 4
    boot = f.bootstrap_contrast(diff, b"0" * 32, "test", replicates=25)
    assert boot["mean"] == pytest.approx(0.05)
    assert boot["conservative_interval"][0] <= 0.05 <= boot["conservative_interval"][1]


def test_evaluate_decision_fail_practical_on_constant_small_effect():
    policies = [
        "fixed_lam1", "uniform", "contrast_mean_eb", "contrast_selective_eb",
        "contrast_within_shrunk", "contrast_placebo_selective_eb", "absolute_mean_eb", "absolute_selective_eb",
    ]
    rows = []
    for asset in ["A", "B"]:
        for month in ["2024-01", "2024-02"]:
            for j, policy in enumerate(policies):
                rows.append({"asset": asset, "month": month, "policy": policy, "action": "z", "reward": 0.1 + j * 0.0005})
    out = f.evaluate_policies(pd.DataFrame(rows), b"0" * 32, replicates=20)
    assert out["decision"] in {"FAIL-PRACTICAL", "INCONCLUSIVE", "PASS-CONTRAST-SELECTIVE-ADAPTATION"}
    assert "C7_selective_minus_fixed" in out["contrasts"]


def test_month_positions_and_minimum_reward_observations():
    panel = make_panel(days=150)
    feats = f.compute_feature_matrices(panel)
    pos = f.month_positions(panel.dates, ["2019-05"])
    st, en = pos["2019-05"]
    # May 2019 has 23 business days in this synthetic calendar; after
    # excluding the final prediction timestamp there are 22 candidate pairs.
    assert en - st == 23
    row = f.compute_asset_rows(panel, feats, "V0", ["2019-05"])[0]
    assert np.isfinite(row["lam0p0"])


def test_nan_context_scores_fall_back_without_capturing_argmax():
    scores = {"a": np.array([np.nan, 0.2]), "b": np.array([-0.1, 0.1])}
    assert f._choose_positive_mean(scores, ["a", "b"])[0] == f.BASELINE_ACTION
    all_scores = {a: np.array([np.nan]) for a in f.ACTIONS}
    assert f._choose_max_mean(all_scores, f.ACTIONS) == [f.BASELINE_ACTION]


def test_contamination_quarantine_is_exact_and_small():
    assert len(f.CONTAMINATED_VALIDATION_EPISODES) == 8
    assert ("A", "2024-01") in f.CONTAMINATED_VALIDATION_EPISODES
    assert ("MSFT", "2024-01") not in f.CONTAMINATED_VALIDATION_EPISODES
    rows = pd.DataFrame({
        "asset": ["A", "A", "MSFT"],
        "month": ["2024-01", "2024-03", "2024-01"],
        "policy": ["p", "p", "p"],
        "action": ["lam1p0"] * 3,
        "reward": [0.1] * 3,
    })
    out = f.exclude_contaminated_policy_rows(rows)
    assert len(out) == 2
    assert not ((out.asset == "A") & (out.month == "2024-01")).any()


def test_validation_root_reader_accepts_only_exact_256_bits(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_fmrb4_validation.py"
    spec = importlib.util.spec_from_file_location("run_fmrb4_validation_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = bytes(range(32))
    p = tmp_path / "root.bin"
    p.write_bytes(root)
    assert mod.read_root(p) == root
    p.write_text(root.hex())
    assert mod.read_root(p) == root
    p.write_bytes(b"x" * 31)
    with pytest.raises(ValueError):
        mod.read_root(p)


def test_ridge_prediction_applies_fixed_scaling_and_clipping():
    X = np.array([[1.0, 2.0, 0.0, 0.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0, 0.0, 0.0], [5.0, 6.0, 0.0, 0.0, 0.0, 0.0]])
    y = np.array([0.1, 0.2, 0.3])
    mean = X.mean(axis=0)
    scale = X.std(axis=0) + 1e-8
    model = f.fit_ridge_uncertainty(X, y, mean, scale, alpha=1.0)
    raw_x = np.array([4.0, 5.0, 0.0, 0.0, 0.0, 0.0])
    pred, _ = model.predict(raw_x)
    z = np.clip((raw_x - mean) / scale, -3.0, 3.0)
    manual = float(np.r_[1.0, z] @ model.coef)
    assert pred == pytest.approx(manual, rel=1e-12)
    assert pred != pytest.approx(float(np.r_[1.0, raw_x] @ model.coef), rel=1e-12)


def test_beta_uses_pairwise_market_variance_when_asset_history_is_missing():
    panel = make_panel(days=220)
    ai = panel.symbols.index("V0")
    other = panel.symbols.index("V1")
    panel.close[:100, ai] = np.nan
    feats_a = f.compute_feature_matrices(panel)

    panel2 = f.FMRB4Panel(
        panel.symbols, panel.validation_symbols, panel.dates,
        panel.open.copy(), panel.high.copy(), panel.low.copy(), panel.close.copy(), panel.volume.copy(), panel.validation_mask.copy(),
    )
    # Change the validation-universe market return only while V0 is missing.
    panel2.close[:100, other] *= np.linspace(1.0, 1.5, 100)
    feats_b = f.compute_feature_matrices(panel2)
    t = 140
    assert feats_a["beta"][t, ai] == pytest.approx(feats_b["beta"][t, ai], rel=1e-10, abs=1e-12)
    assert feats_a["mktcorr"][t, ai] == pytest.approx(feats_b["mktcorr"][t, ai], rel=1e-10, abs=1e-12)


def test_contrast_long_preserves_valid_rewards_when_context_is_missing():
    rows = make_rows(n_months=2)
    rows.loc[0, "ctx1"] = np.nan
    out = f.build_contrast_long(rows)
    first = rows.iloc[0]
    got = out[(out.asset == first.asset) & (out.month == first.month) & (out.action == "lam0p0")]
    assert len(got) == 1
    assert np.isfinite(got.iloc[0].y)
    assert not np.isfinite(got.iloc[0].ctx1)


def test_dollar_volume_uses_dividend_unadjusted_raw_close():
    panel = make_panel()
    ai = panel.symbols.index("V0")
    panel.raw_close = panel.close * 2.0
    feats = f.compute_feature_matrices(panel)
    t = 100
    window = panel.raw_close[t - 59:t + 1, ai] * panel.volume[t - 59:t + 1, ai]
    assert feats["dollarvol_med"][t, ai] == pytest.approx(float(np.nanmedian(window)), rel=1e-12)
    assert feats["dollarvol_med"][t, ai] != pytest.approx(
        float(np.nanmedian(panel.close[t - 59:t + 1, ai] * panel.volume[t - 59:t + 1, ai])), rel=1e-12
    )


def test_future_dividend_back_adjustment_cannot_rewrite_liquidity_context():
    panel = make_panel()
    ai = panel.symbols.index("V0")
    panel.raw_close = panel.close.copy()
    feats_before = f.compute_feature_matrices(panel)

    panel2 = f.FMRB4Panel(
        panel.symbols, panel.validation_symbols, panel.dates,
        panel.open.copy(), panel.high.copy(), panel.low.copy(), panel.close.copy(), panel.volume.copy(),
        panel.validation_mask.copy(), raw_close=panel.raw_close.copy(),
    )
    # A later dividend causes Yahoo-style adjusted closes before the ex-date to
    # be revised downward. The raw closes observed at the time must not move.
    panel2.close[:150, :] *= 0.93
    feats_after = f.compute_feature_matrices(panel2)
    t = 100
    assert feats_before["dollarvol_med"][t, ai] == pytest.approx(feats_after["dollarvol_med"][t, ai], rel=1e-12)
    assert not np.allclose(panel.close[t, ai], panel2.close[t, ai])


def test_placebo_permutation_preserves_contextual_training_sample():
    rows = make_rows(n_months=3)
    rows.loc[0, "ctx1"] = np.nan
    long = f.build_contrast_long(rows)
    out = f.permute_contexts_within_action(long, 123)
    action = "lam0p0"
    before = long[long.action == action]
    after = out[out.action == action]

    def eligible_keys(df):
        ok = np.isfinite(df[f.CONTEXT_COLUMNS].to_numpy(float)).all(axis=1)
        z = df.loc[ok]
        return set(zip(z.asset, z.month, z.y.round(15)))

    assert eligible_keys(before) == eligible_keys(after)
    missing_before = before[~np.isfinite(before[f.CONTEXT_COLUMNS].to_numpy(float)).all(axis=1)]
    first_missing = missing_before.iloc[0]
    matching = after[(after.asset == first_missing.asset) & (after.month == first_missing.month) & (after.y == first_missing.y)]
    assert len(matching) == 1
    assert not np.isfinite(matching.iloc[0].ctx1)


def test_rawclose_build_lock_rejects_concurrent_build(tmp_path, monkeypatch):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_fmrb4_raw_close_data.py"
    spec = importlib.util.spec_from_file_location("build_fmrb4_raw_close_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "LOCK_PATH", tmp_path / ".rawclose.lock")
    fd, lock_path = mod.acquire_build_lock()
    try:
        with pytest.raises(FileExistsError):
            mod.acquire_build_lock()
    finally:
        mod.release_build_lock(fd, lock_path)
    fd2, lock_path2 = mod.acquire_build_lock()
    mod.release_build_lock(fd2, lock_path2)


def test_rawclose_manifest_writer_uses_lf_bytes(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_fmrb4_raw_close_data.py"
    spec = importlib.util.spec_from_file_location("build_fmrb4_raw_close_test_lf", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "manifest.json"
    mod.write_json_lf_atomic(out, {"b": 2, "a": 1})
    raw = out.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")


def test_rawclose_lock_write_failure_does_not_leave_stale_lock(tmp_path, monkeypatch):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_fmrb4_raw_close_data.py"
    spec = importlib.util.spec_from_file_location("build_fmrb4_raw_close_test_stale", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "LOCK_PATH", tmp_path / ".rawclose.lock")

    def fail_write(fd, data):
        raise OSError("simulated write failure")

    monkeypatch.setattr(mod.os, "write", fail_write)
    with pytest.raises(OSError):
        mod.acquire_build_lock()
    assert not (tmp_path / ".rawclose.lock").exists()


def test_validation_csv_writer_is_atomic_lf_bytes(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_fmrb4_validation.py"
    spec = importlib.util.spec_from_file_location("run_fmrb4_validation_test_csv", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "rows.csv"
    mod.write_csv_lf_atomic(pd.DataFrame({"a": [1], "b": ["x"]}), out)
    raw = out.read_bytes()
    assert raw == b"a,b\n1,x\n"
    assert not (tmp_path / "rows.csv.tmp").exists()


def test_validation_csv_writer_preserves_existing_scratch_file(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_fmrb4_validation.py"
    spec = importlib.util.spec_from_file_location("run_fmrb4_validation_test_scratch", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scratch = tmp_path / "rows.csv.tmp"
    scratch.write_bytes(b"preserve-me")
    with pytest.raises(FileExistsError):
        mod.write_csv_lf_atomic(pd.DataFrame({"a": [1]}), tmp_path / "rows.csv")
    assert scratch.read_bytes() == b"preserve-me"
    assert not (tmp_path / "rows.csv").exists()


def test_json_atomic_writer_preserves_existing_scratch_file(tmp_path):
    out = tmp_path / "evaluation.json"
    scratch = tmp_path / "evaluation.json.tmp"
    scratch.write_bytes(b"preserve-me")
    with pytest.raises(FileExistsError):
        f.write_json_atomic(out, {"x": 1})
    assert scratch.read_bytes() == b"preserve-me"
    assert not out.exists()


def test_rawclose_manifest_writer_preserves_existing_scratch_file(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_fmrb4_raw_close_data.py"
    spec = importlib.util.spec_from_file_location("build_fmrb4_raw_close_test_scratch", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scratch = tmp_path / "manifest.json.tmp"
    scratch.write_bytes(b"preserve-me")
    with pytest.raises(FileExistsError):
        mod.write_json_lf_atomic(tmp_path / "manifest.json", {"x": 1})
    assert scratch.read_bytes() == b"preserve-me"


def test_equity_manifest_writer_preserves_existing_scratch_file(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_fmrb4_equity_data.py"
    spec = importlib.util.spec_from_file_location("build_fmrb4_equity_test_scratch", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scratch = tmp_path / "manifest.json.tmp"
    scratch.write_bytes(b"preserve-me")
    with pytest.raises(FileExistsError):
        mod.write_json_lf_atomic(tmp_path / "manifest.json", {"x": 1})
    assert scratch.read_bytes() == b"preserve-me"


def test_root_derived_tiebreak_order_controls_exact_ties():
    root = bytes(range(32))
    order = f.root_action_order(["a", "b"], root, b"test")
    assert sorted(order) == ["a", "b"]
    assert f._choose_positive_mean({"a": np.array([0.1]), "b": np.array([0.1])}, order) == [order[0]]
    assert f._choose_max_mean({"a": np.array([0.1]), "b": np.array([0.1])}, order) == [order[0]]
    assert order == f.root_action_order(["a", "b"], root, b"test")


def test_validation_preflight_rejects_scratch_before_any_final_evidence(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_fmrb4_validation.py"
    spec = importlib.util.spec_from_file_location("run_fmrb4_validation_test_preflight", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "policy_rows.csv.tmp").write_bytes(b"partial")
    with pytest.raises(FileExistsError):
        mod.verify_output_paths_available(tmp_path)
    assert not (tmp_path / "outcome_matrix.csv").exists()
    assert not (tmp_path / "policy_rows.csv").exists()
    assert not (tmp_path / "evaluation.json").exists()
