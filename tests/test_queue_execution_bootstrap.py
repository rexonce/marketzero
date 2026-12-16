import json

from scripts.analyze_queue_execution_bootstrap import analyze, moving_block_bootstrap


def test_moving_block_bootstrap_uses_validation_threshold():
    rows = []
    for i in range(80):
        rows.append({
            "start_ms": i * 30_000,
            "filled": i % 3 != 0,
            "execution_savings_vs_taker_bps": 1.0 if i % 4 else -0.5,
            "score_ridge_execution_savings": float(i),
        })
    result = moving_block_bootstrap(rows, "ridge_execution_savings", 72.0, 1200.0, 20, seed=1)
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
