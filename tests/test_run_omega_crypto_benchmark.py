import numpy as np
import pandas as pd

from scripts.run_omega_crypto_benchmark import build_run


def test_omega_benchmark_builds_append_only_fingerprint(tmp_path):
    rng = np.random.default_rng(7)
    n = 260
    opens = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.004, n)))
    frame = pd.DataFrame({
        "date": opens,
        "open": close * (1 + rng.normal(0, 0.0005, n)),
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
        "volume": rng.uniform(10, 100, n),
    })
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    csv = tmp_path / "testusdt_1h.csv"
    frame.to_csv(csv, index=False)
    row = build_run([csv], "1h", "2024-01-11T11:00:00Z", [1], 2, ("4h",))
    assert row["event_type"] == "omega_crypto_benchmark_v0_1"
    assert row["completed_symbols"] == 1
    assert row["error_symbols"] == 0
    result = row["results"]["TESTUSDT"]
    assert result["experiments"][0]["oos_rows"] > 0
    assert len(row["run_sha256"]) == 64
