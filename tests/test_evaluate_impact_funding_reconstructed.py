from pathlib import Path

import pandas as pd

from scripts.evaluate_impact_funding_reconstructed import evaluate_reconstructed, load_reconstructed_actuals


def test_reconstructed_actual_loading_and_metrics(tmp_path):
    pd.DataFrame({"calc_time": [1000], "last_funding_rate": [0.0001]}).to_csv(tmp_path / "nvdausdt_funding_reconstructed.csv", index=False)
    actuals = load_reconstructed_actuals(tmp_path, {"NVDA"}, {1000})
    assert actuals[("NVDA", 1000)] == 1.0
    freeze = {
        "cutoff_ms": 100,
        "cutoff_utc": "cutoff",
        "symbols": {
            "NVDA": {
                "next_funding_ms": 1000,
                "missing_capture_weight_fraction": 0.0,
                "observed_capture_weight_fraction": 0.5,
                "forecasts_bps": {"model": 2.0},
            }
        },
    }
    result = evaluate_reconstructed([freeze], actuals)
    assert result["evaluations"][0]["forecasts"]["model"]["error_bps"] == 1.0
    metric = result["metrics"][0]
    assert metric["mae_bps"] == 1.0
    assert metric["coverage_class"] == "interval_files_complete"



def test_cli_rejects_reconstructed_input_as_output(tmp_path):
    import subprocess
    import sys

    archive = tmp_path / "nvdausdt_funding_reconstructed.csv"
    archive.write_text("calc_time,last_funding_rate\n")
    freeze = tmp_path / "freeze.jsonl"
    freeze.write_text("")
    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_impact_funding_reconstructed.py",
            "--freeze-state", str(freeze),
            "--reconstructed-dir", str(tmp_path),
            "--out", str(archive),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert archive.read_text() == "calc_time,last_funding_rate\n"



def test_empty_reconstructed_archive_is_skipped(tmp_path):
    (tmp_path / "nvdausdt_funding_reconstructed.csv").write_text("")
    assert load_reconstructed_actuals(tmp_path, {"NVDA"}, {1000}) == {}
