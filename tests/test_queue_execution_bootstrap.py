import json

from scripts.analyze_queue_execution_bootstrap import analyze, moving_block_bootstrap


def test_moving_block_bootstrap_uses_validation_threshold():
    rows = []
    for i in range(80):
        rows.append({
            "start_ms": i * 30_000,
            "filled": i % 3 != 0,
            "execution_savings_vs_taker_bps": 1.0 if i % 4 else -0.5,
            "score_ridge_execution_savings": 100.0 if i % 10 == 0 else 0.0,
        })
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 50.0, 1200.0, 20, seed=1)
    assert result["episodes"] == 8
    assert result["bootstrap_samples_used"] > 0
    assert result["mean_ci95_moving_block"] is not None


def test_analyze_reads_validation_frozen_threshold(tmp_path):
    episodes = tmp_path / "episodes.jsonl"
    validation = tmp_path / "validation.json"
    rows = [{"start_ms": i * 30_000, "filled": True, "execution_savings_vs_taker_bps": 1.0, "score_ridge_execution_savings": float(i)} for i in range(30)]
    episodes.write_text("".join(json.dumps(row) + "\n" for row in rows))
    validation.write_text(json.dumps({"policy": [{"policy": "top10_ridge_execution_savings", "validation_threshold": 27.0}]}))
    result = analyze(episodes, validation, "ridge_execution_savings", 600.0, 5)
    assert result["validation_threshold"] == 27.0
    assert result["episodes"] == 3


def test_analyze_filters_split_aware_exports_to_holdout_rows(tmp_path):
    episodes = tmp_path / "episodes.jsonl"
    validation = tmp_path / "validation.json"
    rows = []
    for i, split in enumerate(("train", "validation", "purged_boundary_gap", "test")):
        rows.append({"start_ms": i * 30_000, "split": split, "filled": True, "execution_savings_vs_taker_bps": 1.0, "score_ridge_execution_savings": 100.0})
    episodes.write_text("".join(json.dumps(row) + "\n" for row in rows))
    validation.write_text(json.dumps({"policy": [{"policy": "top10_ridge_execution_savings", "validation_threshold": 50.0}]}))
    result = analyze(episodes, validation, "ridge_execution_savings", 600.0, 5)
    assert result["episodes"] == 1


def test_bootstrap_never_splits_simultaneous_side_pairs():
    rows = []
    for i in range(30):
        for side, value in (("buy", 1.0), ("sell", -1.0)):
            rows.append({"start_ms": i * 30_000, "side": side, "filled": True, "execution_savings_vs_taker_bps": value, "score_ridge_execution_savings": 1.0})
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 0.5, 300.0, 20, seed=2)
    assert result["mean_execution_savings_vs_taker_bps"] == 0.0
    assert result["mean_ci95_moving_block"] == [0.0, 0.0]


def test_bootstrap_blocks_do_not_span_capture_outages():
    rows = []
    for ts in (0, 30_000, 500_000, 530_000):
        rows.append({"start_ms": ts, "filled": True, "execution_savings_vs_taker_bps": 1.0, "score_ridge_execution_savings": 1.0})
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 0.5, 1200.0, 5, seed=3)
    assert result["time_block_count"] == 2


def test_unlabeled_timeout_still_counts_in_fill_rate():
    rows = [
        {"start_ms": 0, "filled": True, "execution_savings_vs_taker_bps": 1.0, "score_ridge_execution_savings": 1.0},
        {"start_ms": 0, "filled": False, "execution_savings_vs_taker_bps": None, "score_ridge_execution_savings": 1.0},
    ]
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 0.5, 300.0, 5, seed=4)
    assert result["fill_rate"] == 0.5
    assert result["execution_label_coverage"] == 0.5


def test_probe_spacing_is_inferred_instead_of_splitting_regular_capture():
    rows = [{"start_ms": i * 60_000, "filled": True, "execution_savings_vs_taker_bps": 1.0, "score_ridge_execution_savings": 1.0} for i in range(12)]
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 0.5, 600.0, 5, seed=5)
    assert result["time_block_count"] == 2


def test_single_informative_block_does_not_report_false_precision():
    rows = [{"start_ms": 0, "filled": True, "execution_savings_vs_taker_bps": 1.0, "score_ridge_execution_savings": 1.0}]
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 0.5, 1200.0, 5, seed=6)
    assert result["informative_time_block_count"] == 1
    assert result["uncertainty_available"] is False
    assert result["mean_ci95_moving_block"] is None
    assert result["bootstrap_prob_mean_positive"] is None


def test_repeated_skipped_probes_do_not_become_slower_sampling_grid():
    rows = [{"start_ms": ts, "filled": True, "execution_savings_vs_taker_bps": 1.0, "score_ridge_execution_savings": 1.0} for ts in (0, 120_000, 300_000, 540_000)]
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 0.5, 1200.0, 5, seed=7)
    assert result["max_continuous_start_gap_seconds"] < 100.0
    assert result["time_block_count"] == 4
