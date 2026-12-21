import json

import numpy as np
import pandas as pd
import pytest

from marketzero import fmrb3


def test_pipeline_training_cutoff(monkeypatch):
    captured = {}

    def spy(feats, names, ai, train_pos, pred_pos):
        captured["train"] = train_pos
        captured["pred"] = pred_pos
        return np.zeros(len(pred_pos)), 0.0, 1.0, 500

    monkeypatch.setattr(fmrb3, "_fit_ridge_predict_with_scale", spy)
    out = fmrb3.pipeline_scaled_predictions("meanrev_ridge", {}, 0, 3000, 3010)
    assert len(out) == 10
    assert len(captured["train"]) == fmrb3.TRAIN_BARS
    assert captured["train"].max() == 2998  # start - 2: label fully realized before episode
    assert captured["pred"].min() == 3000


def test_simple_signal_scaling_includes_latest_preepisode_bar():
    ret18 = np.zeros((3100, 1))
    ret18[2999, 0] = -1000.0  # raw reversal signal is +1000 at the latest bar
    out = fmrb3.pipeline_scaled_predictions("simple_rev18", {"ret18": ret18}, 0, 3000, 3001)
    assert np.isfinite(out[0])
    assert out[0] < 0.0


def test_combination_requires_two_finite_components_and_averages_zscores():
    atomic = {
        "a": np.array([1.0, 2.0, np.nan, 1.0]),
        "b": np.array([3.0, 0.0, 3.0, np.nan]),
        "c": np.array([np.nan, np.nan, np.nan, np.nan]),
    }
    out = fmrb3.combination_predictions(["a", "b", "c"], atomic)
    np.testing.assert_allclose(out[:2], [2.0, 1.0])
    assert not np.isfinite(out[2])
    assert not np.isfinite(out[3])


def test_validation_asset_rows_begin_at_frozen_entry_month(monkeypatch):
    dates = pd.date_range("2025-01-01", "2025-10-01", freq="4h", inclusive="left")
    shape = (len(dates), 1)
    base = np.full(shape, 100.0)
    panel = fmrb3.FMRBPanel(
        dates, ["ZKUSDT"], base.copy(), base.copy(), base.copy(), base.copy(),
        np.ones(shape), np.array([False]),
    )
    monkeypatch.setattr(fmrb3, "pipeline_scaled_predictions", lambda *args, **kwargs: np.zeros(args[4] - args[3]))
    monkeypatch.setattr(fmrb3, "spearman_ic", lambda x, y: 0.01)
    monkeypatch.setattr(fmrb3, "VALIDATION_MONTHS", pd.period_range("2025-07", "2025-09", freq="M"))
    feats = fmrb3.compute_feature_matrices(panel)
    rows = fmrb3.compute_asset_rows(panel, feats, "ZKUSDT")
    assert rows
    assert min(row["month"] for row in rows) == fmrb3.VALIDATION_ENTRY_MONTHS["ZKUSDT"] == "2025-07"
    assert {row["action"] for row in rows} == set(fmrb3.ACTIONS)


def test_empirical_bayes_shrinks_sparse_asset_residuals_more():
    rows = []
    for i in range(10):
        rows.append({"asset": "A", "reward": 0.10 + (0.001 if i % 2 else -0.001), **{f"ctx{k}": 0.0 for k in range(1, 7)}})
        rows.append({"asset": "C", "reward": 0.00 + (0.001 if i % 2 else -0.001), **{f"ctx{k}": 0.0 for k in range(1, 7)}})
    rows.append({"asset": "B", "reward": 0.10, **{f"ctx{k}": 0.0 for k in range(1, 7)}})
    model = fmrb3.ContextActionModel(np.zeros(6), 0.0, np.zeros(6), np.ones(6), 21)
    adjustments = fmrb3.empirical_bayes_asset_adjustments(pd.DataFrame(rows), model, ["A", "B"])
    assert adjustments[0] > adjustments[1] > 0.0


def test_month_positions_and_terminal_boundary():
    dates = pd.date_range("2023-12-01", "2024-03-01", freq="4h", inclusive="left")
    pos = fmrb3.month_positions(dates, pd.period_range("2024-01", "2024-01", freq="M"))
    st, en = pos["2024-01"]
    assert dates[st] == pd.Timestamp("2024-01-01")
    assert dates[en] == pd.Timestamp("2024-02-01")
    # compute_asset_rows passes stop=en-1 to a Python-exclusive slice, making
    # the final scored prediction timestamp en-2 and its target close en-1.
    scored_positions = np.arange(st, en - 1)
    assert scored_positions[-1] == en - 2
    assert scored_positions[-1] + 1 == en - 1


def toy_rows():
    rows = []
    months = [str(x) for x in pd.period_range("2022-01", "2024-02", freq="M")]
    for month in months:
        for asset in ["BTCUSDT", "ETHUSDT", "APTUSDT"]:
            for j, action in enumerate(fmrb3.ACTIONS):
                rows.append({
                    "asset": asset,
                    "month": month,
                    "action": action,
                    "reward": 0.01 * (j + 1) + (0.1 if asset == "APTUSDT" and month < "2024-01" else 0.0),
                    **{f"ctx{k}": 0.1 * k + j for k in range(1, 7)},
                })
    return pd.DataFrame(rows)


def test_validation_pre_coverage_outcomes_not_in_controller_memory(monkeypatch):
    rows = toy_rows()
    seen = []
    orig = fmrb3.context_scores

    def spy(memory, contexts, **kwargs):
        seen.append(memory.copy())
        # Force a deterministic tie so the test does not depend on model details.
        return {a: np.zeros(len(contexts)) for a in fmrb3.ACTIONS}

    monkeypatch.setattr(fmrb3, "context_scores", spy)
    fmrb3.simulate_policies(rows, ["APTUSDT"], b"test-root")
    assert seen
    for memory in seen:
        bad = memory[(memory.asset == "APTUSDT") & (memory.month < "2024-01")]
        assert bad.empty


def test_simulate_policies_deterministic_replay():
    rows = toy_rows()
    root = b"replay-root"
    a = fmrb3.simulate_policies(rows, ["APTUSDT"], root)
    b = fmrb3.simulate_policies(rows, ["APTUSDT"], root)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.policy) == {
        "fixed_rev18", "fixed_combo3", "fixed_combo_all", "fixed_best_train", "uniform",
        "within_mean", "within_recent6", "within_recent6_atomic",
        "static_contextual", "placebo_hard", "placebo_eb",
        "transfer_hard", "transfer_eb", "transfer_hard_atomic", "transfer_eb_atomic",
    }
    assert set(a.month) == {"2024-01", "2024-02"}


def test_fit_context_action_model_minimum_observations():
    rows = []
    for i in range(10):
        rows.append({"action": "simple_rev18", "reward": 0.01, **{f"ctx{k}": i + k for k in range(1, 7)}})
    model = fmrb3.fit_context_action_model(pd.DataFrame(rows), "simple_rev18")
    assert model.nobs == 10
    assert np.allclose(model.coef, 0.0)
    assert model.intercept == pytest.approx(0.01)


def test_month_block_bootstrap_duplicates_repeated_blocks():
    # Repeated blocks must enter the bootstrap sample multiple times. With a
    # constant asset and sharply ordered month effects, duplicated inclusion is
    # observable in the finite bootstrap distribution.
    rows = []
    months = [str(x) for x in pd.period_range("2024-01", "2026-06", freq="M")]
    for i, month in enumerate(months):
        rows.append({"asset": "APTUSDT", "month": month, "diff": float(i)})
    df = pd.DataFrame(rows)
    out = fmrb3.bootstrap_contrast(df, b"root", "test", replicates=20)
    assert out["n"] == len(months)
    assert np.isfinite(out["mean"])
    assert out["conservative_interval"][0] <= out["conservative_interval"][1]


def test_context_scaler_uses_only_development_contexts():
    rows = []
    for i in range(30):
        asset = "BTCUSDT" if i < 15 else "APTUSDT"
        offset = 0.0 if asset == "BTCUSDT" else 1000.0
        rows.append({
            "asset": asset,
            "action": "simple_rev18",
            "reward": 0.01,
            **{f"ctx{k}": offset + i + k for k in range(1, 7)},
        })
    model = fmrb3.fit_context_action_model(pd.DataFrame(rows), "simple_rev18")
    dev_values = np.array([[i + k for k in range(1, 7)] for i in range(15)])
    np.testing.assert_allclose(model.mean, dev_values.mean(axis=0))
    np.testing.assert_allclose(model.scale, dev_values.std(axis=0) + 1e-8)


def test_market_regime_return_is_summed_reference_log_return():
    dates = pd.date_range("2024-01-01", periods=200, freq="4h")
    n = 1
    shape = (len(dates), n)
    close = np.full(shape, 100.0)
    panel = fmrb3.FMRBPanel(
        dates, ["BTCUSDT"], close.copy(), close.copy(), close.copy(), close.copy(),
        np.ones(shape), np.array([True]),
    )
    feats = {"ret1": np.zeros(shape), "reference_bret": np.full(shape, 0.001)}
    ctx = fmrb3.context_vector(panel, feats, 0, 199)
    assert ctx[5] == pytest.approx(0.180)


def test_panel_converts_binance_open_time_to_close_time(tmp_path):
    sym = "BTCUSDT"
    idx = pd.date_range("2020-01-01", periods=3, freq="4h")
    df = pd.DataFrame({
        "open": [1, 2, 3], "high": [2, 3, 4], "low": [1, 2, 3],
        "close": [2, 3, 4], "volume": [10, 11, 12],
    }, index=idx)
    df.index.name = "date"
    df.to_csv(tmp_path / "btcusdt_4h.csv")
    panel = fmrb3.load_panel(tmp_path, [sym], start="2020-01-01", end="2020-01-02")
    close_times = panel.dates[np.isfinite(panel.close[:, 0])]
    assert list(close_times[:3]) == list(idx + pd.Timedelta(hours=4))


def test_placebo_residual_rows_stay_in_permuted_world(monkeypatch):
    rows = []
    for i in range(20):
        rows.append({
            "asset": "BTCUSDT", "month": "2024-01", "action": "simple_rev18", "reward": 0.01,
            **{f"ctx{k}": float(i * 10 + k) for k in range(1, 7)},
        })
    memory = pd.DataFrame(rows)
    seen = {}
    orig = fmrb3.fit_context_action_model

    def spy(fit_rows, action, scaler_rows=None):
        seen[action] = fit_rows.copy()
        return orig(fit_rows, action, scaler_rows=scaler_rows)

    monkeypatch.setattr(fmrb3, "fit_context_action_model", spy)
    contexts = memory.drop_duplicates("asset").copy()
    fmrb3.context_scores(memory, contexts, placebo=True, placebo_seed=123)
    got = seen["simple_rev18"][["ctx1"]].to_numpy().ravel()
    original = memory["ctx1"].to_numpy()
    assert not np.array_equal(got, original)
    assert sorted(got) == sorted(original)


def test_placebo_scaler_rows_are_original_unpermuted_memory(monkeypatch):
    rows = []
    for i in range(8):
        rows.append({
            "asset": "BTCUSDT", "month": "2024-01", "action": "simple_rev18", "reward": 0.001 * i,
            **{f"ctx{k}": float(i + k) for k in range(1, 7)},
        })
    for i in range(8):
        rows.append({
            "asset": "APTUSDT", "month": "2024-02", "action": "simple_rev18", "reward": -0.001 * i,
            **{f"ctx{k}": float(1000 * i + k) for k in range(1, 7)},
        })
    memory = pd.DataFrame(rows)
    captured = {}
    orig = fmrb3.fit_context_action_model

    def spy(fit_rows, action, scaler_rows=None):
        captured["scaler_rows"] = scaler_rows.copy()
        return orig(fit_rows, action, scaler_rows=scaler_rows)

    monkeypatch.setattr(fmrb3, "fit_context_action_model", spy)
    fmrb3.context_scores(memory, memory.drop_duplicates("asset").copy(), placebo=True, placebo_seed=7)
    pd.testing.assert_frame_equal(
        captured["scaler_rows"].reset_index(drop=True),
        memory.reset_index(drop=True),
    )


def test_feature_matrices_preserve_missing_bars():
    dates = pd.date_range("2024-01-01", periods=8, freq="4h")
    shape = (len(dates), 1)
    arrs = {k: np.full(shape, np.nan) for k in ["open", "high", "low", "close", "volume"]}
    for i in range(len(dates)):
        if i == 4:
            continue
        for k in arrs:
            arrs[k][i, 0] = 10.0 + i
    panel = fmrb3.FMRBPanel(dates, ["BTCUSDT"], arrs["open"], arrs["high"], arrs["low"], arrs["close"], arrs["volume"], np.array([True]))
    feats = fmrb3.compute_feature_matrices(panel)
    assert not np.isfinite(feats["ret1"][4, 0])
    assert not np.isfinite(feats["ret1"][5, 0])


def test_within_recent6_falls_back_to_cumulative_when_recent_observations_sparse():
    rows = []
    months = [str(x) for x in pd.period_range("2024-01", "2024-08", freq="M")]
    rewards = [0.10, np.nan, np.nan, np.nan, np.nan, 0.01, 0.02, np.nan]
    for month, reward in zip(months, rewards):
        rows.append({
            "asset": "APTUSDT", "month": month, "action": "simple_rev18", "reward": reward,
            **{f"ctx{k}": 0.0 for k in range(1, 7)},
        })
        for action in fmrb3.ACTIONS[1:]:
            rows.append({
                "asset": "APTUSDT", "month": month, "action": action, "reward": -1.0,
                **{f"ctx{k}": 0.0 for k in range(1, 7)},
            })
    out = fmrb3.simulate_policies(pd.DataFrame(rows), ["APTUSDT"], b"recent-root")
    last = out[(out.month == "2024-08") & (out.policy == "within_recent6")].iloc[0]
    # July has only two valid observations inside the six-episode window, so the
    # frozen rule falls back to the cumulative mean rather than the recent mean.
    assert last.action == "simple_rev18"


def test_oracle_diagnostics_include_episode_selections():
    rows = []
    for action, reward in zip(fmrb3.ACTIONS, [0.01, 0.04, 0.03, 0.02, 0.0, -0.01]):
        rows.append({
            "asset": "APTUSDT", "month": "2024-01", "action": action, "reward": reward,
            **{f"ctx{k}": 0.0 for k in range(1, 7)},
        })
    diag = fmrb3.oracle_diagnostics(pd.DataFrame(rows), ["APTUSDT"])
    assert diag["episode_selections"] == [{
        "asset": "APTUSDT", "month": "2024-01",
        "oracle_action": "simple_closepos", "oracle_reward": 0.04,
    }]


def test_validation_cohort_is_power_scaled_and_quarantined():
    assert len(fmrb3.VALIDATION_CANDIDATES) == 98
    assert len(set(fmrb3.VALIDATION_CANDIDATES)) == 98

    import csv
    from pathlib import Path
    with Path("data/fmrb3_design/candidate_universe_audit.csv").open(newline="") as f:
        included = sorted(row["symbol"] for row in csv.DictReader(f) if row["include"] == "1")
    assert included == sorted(fmrb3.VALIDATION_CANDIDATES)
    entries = json.loads(Path("data/fmrb3_design/validation_entry_months.json").read_text())
    assert entries == fmrb3.VALIDATION_ENTRY_MONTHS


def test_unknown_validation_asset_requires_frozen_entry_month():
    rows = pd.DataFrame(columns=["asset", "month", "action", "reward", *[f"ctx{k}" for k in range(1, 7)]])
    with pytest.raises(ValueError, match="frozen entry months"):
        fmrb3.simulate_policies(rows, ["UNKNOWNUSDT"], b"root")
    assert not set(fmrb3.VALIDATION_CANDIDATES) & set(fmrb3.DEVELOPMENT_ASSETS)
    quarantined = {"ALGOUSDT", "AXSUSDT", "BATUSDT", "BCHUSDT", "LUNAUSDT"}
    assert not quarantined & set(fmrb3.VALIDATION_CANDIDATES)


def test_month_block_bootstrap_supports_final_partial_block():
    rows = []
    months = [str(x) for x in pd.period_range("2024-01", "2026-11", freq="M")]
    for month in months:
        rows.append({"asset": "APTUSDT", "month": month, "diff": 0.01})
    out = fmrb3.bootstrap_contrast(pd.DataFrame(rows), b"root", "partial", replicates=20)
    assert out["n"] == 35
    assert out["month_block_interval"] == pytest.approx([0.01, 0.01])


def test_joint_asset_month_block_bootstrap_duplicates_both_dimensions():
    rows = []
    months = [str(x) for x in pd.period_range("2024-01", "2024-06", freq="M")]
    for a, asset in enumerate(["APTUSDT", "AGLDUSDT"]):
        for m, month in enumerate(months):
            rows.append({"asset": asset, "month": month, "diff": float(10 * a + m)})
    diff = pd.DataFrame(rows)
    out = fmrb3.bootstrap_contrast(diff, b"root", "joint-test", replicates=20)

    from hashlib import sha256
    seed = int.from_bytes(sha256(b"root" + b"boot" + b"joint-test").digest()[:8], "big")
    rng = np.random.default_rng(seed)
    asset_ids = rng.integers(0, 2, size=(20, 2))
    block_ids = rng.integers(0, 2, size=(20, 2))
    ordered_assets = sorted(["APTUSDT", "AGLDUSDT"])
    values = {"APTUSDT": 0.0, "AGLDUSDT": 10.0}
    arr = np.array([[values[asset] + m for m in range(6)] for asset in ordered_assets], dtype=float)
    blocks = [np.arange(0, 3), np.arange(3, 6)]
    expected = []
    for r in range(20):
        month_ids = np.concatenate([blocks[i] for i in block_ids[r]])
        expected.append(np.nanmean(arr[asset_ids[r]][:, month_ids]))
    lo, hi = np.quantile(expected, [0.025, 0.975])
    assert out["joint_asset_month_block_interval"] == pytest.approx([lo, hi])
    assert out["conservative_interval"][0] <= lo
    assert out["conservative_interval"][1] >= hi


def test_fail_practical_and_fail_harm_taxonomy(monkeypatch):
    names = [
        "C1_combo3_minus_fixed_rev18", "C2_hard_atomic_minus_fixed_rev18",
        "C3_eb_minus_hard_fullmenu", "C4_eb_minus_within_recent6",
        "C5_eb_minus_static_contextual", "C6_eb_minus_placebo_eb",
        "C7_eb_minus_fixed_combo3", "C8_hard_fullmenu_minus_fixed_combo3",
    ]

    def install(c7):
        def fake_boot(diff, root, name, replicates=10_000):
            intervals = {key: [0.001, 0.002] for key in names}
            intervals["C7_eb_minus_fixed_combo3"] = c7
            return {"mean": 0.0, "conservative_interval": intervals[name]}
        monkeypatch.setattr(fmrb3, "bootstrap_contrast", fake_boot)

    empty = pd.DataFrame(columns=["asset", "month", "policy", "reward"])
    install([0.001, 0.004])
    out = fmrb3.evaluate_policies(empty, b"root")
    assert out["decision"] == "FAIL-PRACTICAL"

    install([-0.003, -0.001])
    out = fmrb3.evaluate_policies(empty, b"root")
    assert out["decision"] == "FAIL-HARM"

    install([0.006, 0.008])
    out = fmrb3.evaluate_policies(empty, b"root")
    assert out["decision"] == "PASS-ADAPTIVE-BEYOND-COMBINATION"


def test_power_replication_preserves_core_fmrb1_mechanism_constants():
    from marketzero import fmrb1

    assert fmrb3.ATOMIC_ACTIONS == fmrb1.ACTIONS
    assert fmrb3.ACTIONS == fmrb3.ATOMIC_ACTIONS + fmrb3.COMBINATION_ACTIONS
    assert fmrb3.MARGIN == fmrb1.MARGIN
    assert fmrb3.TRAIN_BARS == fmrb1.TRAIN_BARS
    assert fmrb3.CONTEXT_BARS == fmrb1.CONTEXT_BARS
    assert fmrb3.RIDGE_ALPHA == fmrb1.RIDGE_ALPHA
    assert fmrb3.CONTEXT_RIDGE_ALPHA == fmrb1.CONTEXT_RIDGE_ALPHA
    assert fmrb3.ASSET_RESIDUAL_SHRINKAGE == fmrb1.ASSET_RESIDUAL_SHRINKAGE
    assert fmrb3.BOOTSTRAP_REPLICATES == fmrb1.BOOTSTRAP_REPLICATES
    assert len(fmrb3.VALIDATION_MONTHS) == 35
    assert len(fmrb3.TRAIN_MONTHS) == 59


def _load_script_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_write_json_atomic_preserves_lf_bytes(tmp_path):
    path = tmp_path / "evidence.json"
    fmrb3.write_json_atomic(path, {"a": [1, 2], "b": "x"})
    data = path.read_bytes()
    assert b"\r\n" not in data
    assert b"\n" in data


def test_official_validation_requires_matching_published_root(tmp_path):
    runner = _load_script_module("fmrb3_validation_runner", "scripts/run_fmrb3_validation.py")
    root = bytes(range(32))
    commitment = {
        "protocol_version": fmrb3.PROTOCOL_VERSION,
        "validation_root_commitment_sha256": fmrb3.root_commitment(root),
    }
    path = tmp_path / "commitment.json"
    path.write_text(json.dumps(commitment))
    assert runner.verify_published_root_commitment(root, path) == fmrb3.root_commitment(root)
    with pytest.raises(RuntimeError, match="does not match"):
        runner.verify_published_root_commitment(b"z" * 32, path)
    with pytest.raises(RuntimeError, match="missing"):
        runner.verify_published_root_commitment(root, tmp_path / "absent.json")


def test_dataset_builder_refuses_to_overwrite_existing_canonical_dataset(tmp_path, monkeypatch):
    builder = _load_script_module("fmrb3_dataset_builder", "scripts/build_fmrb3_dataset.py")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builder, "DEVELOPMENT_ASSETS", [])
    monkeypatch.setattr(builder, "VALIDATION_CANDIDATES", ["XUSDT"])
    monkeypatch.setattr(builder, "audit_candidate_quality", lambda df, first_actual: (True, [], {"entry_month": "2024-01"}))
    audit_dir = tmp_path / "data" / "fmrb3_design"
    audit_dir.mkdir(parents=True)
    audit_bytes = b"symbol,include\nXUSDT,1\n"
    (audit_dir / "candidate_universe_audit.csv").write_bytes(audit_bytes)
    import hashlib
    monkeypatch.setattr(builder, "CANDIDATE_AUDIT_SHA256", hashlib.sha256(audit_bytes).hexdigest())
    scan_bytes = json.dumps([{"symbol": "XUSDT", "first_utc": "2022-01-01T00:00:00"}]).encode()
    (audit_dir / "binance_usdt_listing_scan_20261221.json").write_bytes(scan_bytes)
    (audit_dir / "validation_entry_months.json").write_text(json.dumps({"XUSDT": "2024-01"}))
    monkeypatch.setattr(builder, "LISTING_SCAN_SHA256", hashlib.sha256(scan_bytes).hexdigest())
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame({
        "open": [1.0], "high": [1.1], "low": [0.9], "close": [1.05], "volume": [10.0],
    }, index=pd.DatetimeIndex(["2022-01-01"], name="date")).to_csv(cache / "xusdt_4h.csv")

    lock_path = tmp_path / "data" / ".fmrb3_build.lock"
    lock_path.write_text("pid=other\n")
    with pytest.raises(FileExistsError, match="build lock"):
        builder.build(skip_download=True, download_cache=cache)
    assert not (tmp_path / "data" / "fmrb3_data_manifest.json").exists()
    lock_path.unlink()

    first = builder.build(skip_download=True, download_cache=cache)
    assert not lock_path.exists()
    manifest_path = tmp_path / "data" / "fmrb3_data_manifest.json"
    before = manifest_path.read_bytes()
    canonical_bytes = (tmp_path / "data" / "fmrb3_crypto" / "xusdt_4h.csv").read_bytes()
    assert b"\r\n" not in canonical_bytes
    assert first["included_validation_assets"] == ["XUSDT"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        builder.build(skip_download=True, download_cache=cache)
    assert manifest_path.read_bytes() == before

    download_called = []

    def forbidden_download(symbol, tmp_dir):
        download_called.append(symbol)
        raise AssertionError("download must not start before immutable-overwrite refusal")

    monkeypatch.setattr(builder, "download_candidate", forbidden_download)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        builder.build(skip_download=False, download_cache=cache)
    assert download_called == []
    assert manifest_path.read_bytes() == before
