import json

import numpy as np
import pandas as pd

from scripts.validate_binance_funding_forecast import FEATURE_COLUMNS


def install_regime_fakes(monkeypatch, tmp_path, eval_boundary, target_value=0.01, train_target=0.01):
    import scripts.validate_binance_funding_regime_shift as regime

    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    universe = tmp_path / "universe.json"
    universe.write_text(json.dumps({"overlap_symbols": symbols}))
    monkeypatch.setattr(regime, "load_panels", lambda root, syms, start, end: {x: object() for x in syms})
    monkeypatch.setattr(regime, "spot_volume_frame", lambda root, base: (_ for _ in ()).throw(RuntimeError("unused")))
    monkeypatch.setattr(regime, "monthly_premium_frame", lambda root, base: (_ for _ in ()).throw(RuntimeError("unused")))
    monkeypatch.setattr(regime, "robust_median_spot_volume", lambda root, base, boundary: 1_000_000.0)

    def fake_build(panels, volume_frames, boundaries, premium_frames, include_target=True):
        rows = []
        for boundary in boundaries:
            is_eval = pd.Timestamp(boundary) == eval_boundary
            for symbol in symbols:
                rows.append({
                    "boundary": pd.Timestamp(boundary), "symbol": symbol,
                    "target": target_value if is_eval else train_target,
                    "target_coverage": 1.0, "fund7": 0.01, "fund14": 0.01,
                    **{column: 0.0 for column in FEATURE_COLUMNS},
                })
        return pd.DataFrame(rows)

    class StaticModel:
        def predict(self, frame):
            return frame["fund7"].to_numpy(dtype=float)

    monkeypatch.setattr(regime, "build_weekly_funding_features", fake_build)
    monkeypatch.setattr(regime, "train_funding_forecast_model", lambda features: (StaticModel(), features))
    return regime, universe


def test_regime_validation_skips_boundary_with_no_observed_outcomes(monkeypatch, tmp_path):
    eval_boundary = pd.Timestamp("2026-12-03")
    regime, universe = install_regime_fakes(monkeypatch, tmp_path, eval_boundary, target_value=np.nan)
    out = regime.evaluate_forecast_boundaries(
        tmp_path, universe, eval_boundary, [eval_boundary], train_end=pd.Timestamp("2026-12-15")
    )
    assert out["results"] == []


def test_regime_validation_requires_six_weeks_with_usable_targets(monkeypatch, tmp_path):
    eval_boundary = pd.Timestamp("2026-12-03")
    regime, universe = install_regime_fakes(monkeypatch, tmp_path, eval_boundary, train_target=np.nan)
    out = regime.evaluate_forecast_boundaries(
        tmp_path, universe, pd.Timestamp("2026-12-15"), [eval_boundary], train_end=pd.Timestamp("2026-12-15")
    )
    assert out["results"] == []
    assert out["train_rows_by_boundary"] == {}
