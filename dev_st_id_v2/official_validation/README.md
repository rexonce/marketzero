# DEV-ST-ID-v2 Official Validation Outcome (Archive)

Single official preregistered evaluation, executed 2026-12-22 (UTC) against frozen
preregistration sha256 `e67bce8b09e77290755a5941e57bb94c428b9c40975166509ca63c7f35f01f36`
(byte-identical to freeze manifest), implementation R9 unchanged.

## Headline results

- `logs/run_status.json`: status COMPLETED, zero failures, zero warnings
- `analysis/calibration.json`: **CALIBRATION-PASS** — C_hat 1.56720 vs analytic C* 1.55598,
  CI95 [1.54069, 1.59371] strictly inside the preregistered tolerance band (1.45598, 1.65598)
- `analysis/classification.json`: integrity PASS, direction POSITIVE, magnitude POSITIVE-PRACTICAL
- Late-arm paired differences exactly 0.0 across all 8192 blocks (no post-horizon information leakage)
- `geometric3` correctly flagged STRUCTURAL-SHORTCUT; `pair_abs12` LOCAL-INFERENCE-SUFFICIENT in T rows

## Scope discipline

Calibration success evidences the correctness of the *measurement machinery* — it is not
evidence of emergent intelligence or profitability. Raw evidence (4.6 GB episodes/provenance)
is retained outside the repository; file-level hashes are in `manifest/sha256_manifest.json`.
