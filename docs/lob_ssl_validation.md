# Causal order-book representation pilot — 2026-12-20

Validation-only research. This document does **not** claim trading alpha and does not authorize live trading.

## External research constraints used

- **VOMA-style order-book masking:** naive temporal-patch masked autoencoding can be trivial on near-stationary limit-order books and can transfer worse than no pretraining. The pilot therefore masks whole price levels across time, uses per-window normalization, compares against an identical random encoder, and adds a same-time adjacent-level interpolation baseline.
- **Financial image-SSL research:** strong image representations do not automatically imply trading alpha; temporal-order-violating augmentations are dangerous. This pilot therefore uses no flip/shuffle augmentation and evaluates only chronological frozen probes.
- **JEPA feasibility research:** a leak-controlled Time-Series JEPA study across tick LOB data, bars, news, and crypto funding reports the same dissociation we must test for: self-supervision can work while never beating a simple linear baseline or transaction costs. In its LOB arm, linear order-flow imbalance slightly beats frozen JEPA and supervised deep models; the signal decays within seconds and liquidity-taking economics are negative. Its latent-volatility/energy channel is likewise weaker than trailing realized volatility. Source: <https://bryanvine.github.io/jepa-trader/>. This is a feasibility study, not peer-reviewed proof, but its controls are directly relevant.
- **LOBench representation benchmark:** frozen LOB encoders can match end-to-end downstream training and can transfer across China A-share datasets, supporting representation learning as a research direction. Those tasks are reconstruction, trend classification, and imputation — not net-of-cost trading validation — so they do not contradict the stricter execution-first conclusion. Source: <https://arxiv.org/html/2505.02139v1>.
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

Canonical current validation row: `cc5fdc09e5222f8b8e938eb0b82090b01828f8a2a61255021165c05c1c657488`.

Data was eight hours (`2026-12-16` 14:00–21:59 UTC files) of weekday Binance equity-perp depth20 tape for `SOXL/SOXS/TQQQ/SQQQ/QQQ/MU/INTC/SNDK`, producing 24,176 stride-16 windows. This is not a consolidated event-level equity book and is deliberately treated as a laboratory, not production market data. The holdout is chronological and nonoverlapping at the input level.

| measurement | random encoder | interpolation | pretrained encoder |
|---|---:|---:|---:|
| masked reconstruction MSE, test | 1.83000 | 0.80866 | approximately 0.500 |
| price-offset interpolation MSE, test | — | 0.13938 | — |
| quantity interpolation MSE, test | — | 1.47794 | — |

The pretrained encoder genuinely learns reconstruction beyond both the random encoder and simple cross-level interpolation. Reconstruction is not directional prediction:

| frozen probe, test | random encoder | pretrained encoder | pretrained minus random |
|---|---:|---:|---:|
| future-return Pearson IC | +0.00589 | approximately +0.0155 | +0.00957 |
| future-return rank IC | -0.00477 | approximately +0.0125 | +0.01730 |
| future-return R² vs train mean | -0.02073 | negative | worse |
| balanced direction accuracy | 0.52093 | lower | -0.00206 |
| direction macro-F1 | 0.51792 | approximately unchanged | approximately zero |

The pretrained-minus-random Pearson-IC bootstrap mean was `+0.00920`, but the diagnostic temporal-block interval was `[-0.00991, +0.02723]`, including zero. Direction metrics did not improve.

The first volatility comparison appeared positive against the random encoder, reproducing one part of VOMA:

| volatility probe, test | random encoder | pretrained encoder | pretrained minus random |
|---|---:|---:|---:|
| contemporaneous window-volatility Pearson | 0.65141 | approximately 0.686 | +0.03445 |
| contemporaneous window-volatility R² | 0.52096 | approximately 0.574 | +0.05331 |
| future 10-second volatility Pearson | 0.53985 | 0.58463 | +0.04478 |
| future 10-second volatility rank | 0.58267 | 0.63988 | +0.05722 |
| future 10-second volatility R² | 0.38811 | 0.45774 | +0.06962 |

However, the mandatory simple baseline reverses the practical interpretation. A one-feature ridge using only trailing window realized volatility predicts future volatility much better:

| future-volatility model, test | Pearson | rank | R² vs train mean |
|---|---:|---:|---:|
| pretrained 128-dimensional encoder probe | 0.58463 | 0.63988 | 0.45774 |
| trailing window-volatility ridge | 0.73351 | 0.78392 | 0.66162 |
| pretrained minus trailing baseline | -0.14887 | -0.14404 | -0.20389 |

Therefore the volatility result is **not currently useful representation evidence** in the strong sense. The encoder preserves some volatility information, but less than the trivial trailing-volatility feature already available without deep learning. This exactly mirrors the JEPA feasibility warning that non-directional channels can be real yet dominated by volatility clustering.

## Simple order-flow baseline on the same tape

A separate causal baseline (`artifacts/deep_orderflow_weekday_scaled_20261216.json`, 386,676 observations) confirms that simple current-book state carries real but very short-lived directional information. Across seven liquid symbols, mean Spearman IC for top-of-book depth imbalance / microprice deviation was about `+0.090` at 5 seconds, `+0.063` at 10 seconds, and `+0.038` at 30 seconds. Top-minus-bottom quintile differences in the best cases were only about `1.4–2.2bp` at short horizons. This is predictive evidence, not executable PnL: crossing spread/fees can consume the entire edge, matching the JEPA study's liquidity-taking result. Volume-intensity relations at longer horizons are treated as volatility/regime hypotheses, not directional alpha.

## Regime sensitivity

A fixed weekend run (`674980a49c`, 5,005 windows) had a larger pretrained-minus-random return-Pearson delta (`+0.06477`, diagnostic interval `[+0.03255,+0.09248]`). Weekday three-hour runs were neutral to negative, and the eight-hour scaled run above remained small and interval-crossing despite both more unique data and more compute. Weekend depth tape is generated while the underlying TradFi index is in order-book EWMA mode, so the positive weekend transfer is regime-specific and cannot be generalized to weekday execution.

## Falsification-first interpretation

1. The self-supervised objective is learnable and not merely trivial interpolation.
2. Masked pretraining improves volatility decodability over the identical random encoder.
3. It does **not** beat the trailing-volatility ridge, so the volatility gain is not yet useful.
4. The learned reconstruction does **not** transfer into robust short-horizon directional return prediction.
5. Simple current-book imbalance is the strongest directional baseline so far, but its predicted moves are smaller than realistic liquidity-taking costs.
6. This independently reproduces the central external-research warning: representation learning can work while the economically capturable signal remains near-linear, near-Markovian, and cost-dominated.
7. Because the scaled run used fixed epochs, more data also meant more compute; nevertheless, the weak directional result is conservative evidence against a simple scaling rescue, not proof of a pure data-scaling law.
8. The correct next iterations are not trading. They are data/objective iterations: richer event-level books, causal trade-flow channels, multi-day unique data, simple-linear baselines, cross-sectional context, alternative masks/objectives, and execution-constrained downstream evaluation.
9. No executable alpha, paper-trading promotion, or superintelligence claim is justified by this pilot.
