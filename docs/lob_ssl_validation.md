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
- per-window channel normalization only inside the causal window;
- tube masking removes the same randomly selected price levels across all time;
- labels use a later order-book mid within a bounded delay;
- train/test splitting is chronological with a purge at least as large as the maximum future-label delay;
- the pretrained encoder is compared with the identical randomly initialized encoder, not with an unrelated baseline.

`scripts/train_lob_ssl_pilot.py` appends fingerprinted `lob_ssl_pilot_v0_1` JSONL rows with input/source hashes, exact configuration, reconstruction controls, frozen-probe metrics, caveats, and `live_trading_authorized=false`.

## First controlled pilot

Canonical validation row: `5fe77074eb110021ed0af53a8ce461881154ce7a3c066c4a83dee2da3018c4c6`.

Data was two hours (`2026-12-20` 10:00–11:59 UTC files) of weekend Binance equity-perp depth20 tape for `SOXL/SOXS/TQQQ/SQQQ/QQQ/MU/INTC/SNDK`. This is not a consolidated event-level equity book and is deliberately treated as a laboratory, not production market data.

| measurement | random encoder | interpolation | pretrained encoder |
|---|---:|---:|---:|
| masked reconstruction MSE, test | 1.48224 | 0.75754 | 0.35962 |
| price-offset interpolation MSE, test | — | 0.11613 | — |
| quantity interpolation MSE, test | — | 1.39896 | — |

The pretrained encoder genuinely learns reconstruction beyond both the random encoder and simple cross-level interpolation. However reconstruction is not prediction:

| frozen probe, test | random encoder | pretrained encoder |
|---|---:|---:|
| Pearson return IC | -0.03614 | +0.00108 |
| rank return IC | -0.02537 | +0.01147 |
| balanced direction accuracy | 0.54941 | 0.54864 |
| direction macro-F1 | 0.51283 | 0.50102 |

The pretrained-minus-random Pearson-IC bootstrap mean was `+0.03517`, but the diagnostic temporal-block interval was `[-0.00107, +0.07221]`, including zero. Direction metrics did not improve. A ten-epoch run also did not solve transfer: pretrained Pearson/rank IC were only about `+0.0089/+0.0084`, while direction metrics deteriorated.

## Falsification-first interpretation

1. The self-supervised objective is learnable and not merely trivial interpolation.
2. The learned reconstruction does **not** yet transfer into robust short-horizon return prediction.
3. This independently reproduces the central VOMA warning in our market data: masked order-book reconstruction can look successful while adding little or no predictive representation.
4. The correct next iterations are not trading. They are data/objective iterations: richer event-level books, trade-flow channels, multi-day unique data, alternative masks/objectives, and execution-constrained downstream evaluation.
5. No executable alpha, paper-trading promotion, or superintelligence claim is justified by this pilot.
