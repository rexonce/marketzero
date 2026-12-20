# Causal order-book representation pilot — 2026-12-20

Validation-only research. This document does **not** claim trading alpha and does not authorize live trading.

## External research constraints used

- **VOMA-style order-book masking:** naive temporal-patch masked autoencoding can be trivial on near-stationary limit-order books and can transfer worse than no pretraining. The pilot therefore masks whole price levels across time, uses per-window normalization, compares against an identical random encoder, and adds a same-time adjacent-level interpolation baseline.
- **Financial image-SSL research:** strong image representations do not automatically imply trading alpha; temporal-order-violating augmentations are dangerous. This pilot therefore uses no flip/shuffle augmentation and evaluates only chronological frozen probes.
- **AlphaQCM/formulaic-alpha research:** alpha discovery is non-stationary and reward-sparse; synergistic sets matter more than isolated factor IC, uncertainty-guided exploration can help, human-designed alphas are useful seeds, and expanding test windows degrade unless models are refit. This reinforces walk-forward refitting and synergistic pool evaluation rather than one-factor promotion.

## Causal implementation

`marketzero/lob_ssl.py` builds windows only from completed order-book events:

- input tensor: bid levels best-to-deep followed by ask levels best-to-deep;
- channels: mid-relative price offset in bp and `log1p(quantity)`;
- per-window channel normalization using only levels visible under the mask;
- tube masking removes the same randomly selected price levels across all time;
- labels use a later order-book mid within bounded event-time **and receipt-time** delay;
- train/test splitting is chronological, with a purge at least as large as the maximum future-label delay and with holdout windows required to begin after the boundary;
- the pretrained encoder is compared with the identical randomly initialized encoder, not with an unrelated baseline;
- window caches are fingerprinted by exact input-file hashes, the preprocessing source, and the capture-loader source.

`scripts/train_lob_ssl_pilot.py` appends fingerprinted `lob_ssl_pilot_v0_1` JSONL rows with input/source hashes, exact configuration, reconstruction controls, frozen-probe metrics, caveats, and `live_trading_authorized=false`.

The earliest apparent positive result was deliberately superseded after adversarial review exposed masked-level normalization leakage, receipt-time label leakage, stale-cache risk, and overlapping train/holdout inputs. Those failures were fixed before the results below. This is part of the validation result, not an implementation detail.

## Scaled weekday pilot

Canonical current validation row: `91be54416ff6f37b4ce0de07c44bdee25be6e061609e8ab03d0d154855f82ae0`.

Data was eight hours (`2026-12-16` 14:00–21:59 UTC files) of weekday Binance equity-perp depth20 tape for `SOXL/SOXS/TQQQ/SQQQ/QQQ/MU/INTC/SNDK`, producing 24,176 stride-16 windows. This is not a consolidated event-level equity book and is deliberately treated as a laboratory, not production market data. The holdout is chronological and nonoverlapping at the input level.

| measurement | random encoder | interpolation | pretrained encoder |
|---|---:|---:|---:|
| masked reconstruction MSE, test | 1.83000 | 0.80866 | 0.50034 |
| price-offset interpolation MSE, test | — | 0.13938 | — |
| quantity interpolation MSE, test | — | 1.47794 | — |

The pretrained encoder genuinely learns reconstruction beyond both the random encoder and simple cross-level interpolation. Reconstruction is not directional prediction:

| frozen probe, test | random encoder | pretrained encoder | pretrained minus random |
|---|---:|---:|---:|
| future-return Pearson IC | +0.00589 | +0.01468 | +0.00879 |
| future-return rank IC | -0.00477 | +0.01196 | +0.01672 |
| future-return R² vs train mean | -0.02073 | -0.02732 | worse |
| balanced direction accuracy | 0.52093 | 0.51890 | -0.00299 |
| direction macro-F1 | 0.51792 | 0.51755 | approximately zero |

The pretrained-minus-random Pearson-IC bootstrap mean was `+0.00848`, but the diagnostic temporal-block interval was `[-0.01042, +0.02631]`, including zero. Direction metrics did not improve.

The volatility result is stronger and independently matches the central positive VOMA finding:

| volatility probe, test | random encoder | pretrained encoder | pretrained minus random |
|---|---:|---:|---:|
| contemporaneous window-volatility Pearson | 0.65141 | 0.68719 | +0.03578 |
| contemporaneous window-volatility rank | 0.69841 | 0.74992 | +0.05151 |
| contemporaneous window-volatility R² | 0.52096 | 0.57659 | +0.05563 |
| future 10-second volatility Pearson | 0.53985 | 0.58551 | +0.04566 |
| future 10-second volatility rank | 0.58267 | 0.64082 | +0.05815 |
| future 10-second volatility R² | 0.38811 | 0.45912 | +0.07101 |

Even the random encoder already carries substantial volatility information, so these are incremental representation gains, not evidence that pretraining created the volatility signal. They are relevant to execution timing and risk state, not proof of directional alpha.

## Regime sensitivity

A fixed weekend run (`674980a49c`, 5,005 windows) had a larger pretrained-minus-random return-Pearson delta (`+0.06477`, diagnostic interval `[+0.03255,+0.09248]`). Weekday three-hour runs were neutral to negative, and the eight-hour scaled run above remained small and interval-crossing despite both more unique data and more compute. Weekend depth tape is generated while the underlying TradFi index is in order-book EWMA mode, so the positive weekend transfer is regime-specific and cannot be generalized to weekday execution.

## Falsification-first interpretation

1. The self-supervised objective is learnable and not merely trivial interpolation.
2. Masked pretraining improves volatility decodability and short-horizon volatility prediction over the identical random encoder.
3. The learned reconstruction does **not** yet transfer into robust short-horizon directional return prediction.
4. This independently reproduces both sides of the VOMA warning in our market data: reconstruction can look successful, volatility is the main transferable quantity, and directional return transfer remains weak.
5. Because the scaled run used fixed epochs, more data also meant more compute; nevertheless, the weak directional result is conservative evidence against a simple scaling rescue, not proof of a pure data-scaling law.
6. The correct next iterations are not trading. They are data/objective iterations: richer event-level books, trade-flow channels, multi-day unique data, alternative masks/objectives, and execution-constrained downstream evaluation.
7. No executable alpha, paper-trading promotion, or superintelligence claim is justified by this pilot.
