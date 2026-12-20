# MarketZero superintelligence research handoff

**As of:** 2026-12-20 13:20 UTC  
**Audience:** an expert quantitative researcher / ML systems researcher asked to help push the project forward  
**Status:** research-only. No live trading is authorized, no exchange credentials are used, and no executable alpha has been validated.

خلاصه‌ی فارسی: این سیستم هنوز یک «super intelligence» واحد نیست، ولی تبدیل به یک آزمایشگاه خودکار و causal شده که مکانیک صرافی را خیلی دقیق می‌فهمد، فرضیه می‌سازد، قبل از نتیجه فریز می‌کند، بعد با داده‌ی واقعی falsify می‌کند. مهم‌ترین پیشرفت واقعی ما شناخت دقیق funding/corporate-action/leveraged-ETF mechanics است، نه deep directional alpha. مهم‌ترین نتیجه‌ی منفی این است که deep/order-book models فعلاً baselineهای ساده را بعد از هزینه شکست نمی‌دهند. مهم‌ترین مسیر امیدوارکننده structural inefficiency در tokenized equity/leveraged perpetuals است، نه liquidity-taking HFT.

---

## 1. Mission and non-negotiable constraints

The user's long-term objective is a closed-loop system approaching superhuman stock-market trading intelligence:

1. deeply research external literature and exchange mechanics;
2. generate hypotheses autonomously;
3. freeze predictions/policies immutably before outcomes;
4. verify them exactly afterward;
5. falsify weak ideas aggressively;
6. iterate toward research-only paper trading first, and only much later any real-money decision.

Current hard constraints:

- **No live trading.** No real orders, no credentials, no user capital.
- **Rule zero: no lookahead.** Every feature/decision at time `t` must use only data available at or before `t`.
- **Suspiciously good results are bugs until proven otherwise.**
- **Append-only immutable artifacts.** Frozen rows must not be overwritten. Corrections are new versioned rows.
- **Cost realism is mandatory.** Spread, visible depth, fees, funding, margin, queue/adverse selection, corporate-action eligibility, and capacity must be included before any alpha claim.
- **Self-modifying source code is not part of the approved design.** The system can improve its research artifacts, hypotheses, memory, and validation workflow, but should not autonomously rewrite itself without review.

The central loop report is `/home/ubuntu/marketzero_singularity_loop_review.md` and the repo copy is `docs/singularity_loop_review.md`. It contains about 600 timestamped iterations. This handoff distills the current state rather than replacing that evidence log.

---

## 2. What the system actually is today

MarketZero is **not** one large end-to-end neural network and not yet an autonomous superintelligence. It is a hybrid research organism:

| component | status | role |
|---|---|---|
| causal data capture | active | websockets for futures depth/mark/trades, bStock spot depth/trades, leverage brackets, issuer distributions, chain multiplier events |
| immutable experiment freezer | active | writes timestamped JSONL forecasts/policies before outcomes |
| funding mechanics engine | active / partially validated | reconstructs Binance equity-perp premium index and funding mechanics |
| forward paper-position monitors | active but incomplete coverage | leveraged-decay and residual-hedged shadows |
| Omega validation hierarchy | merged initial version | causal multi-timeframe features + simple walk-forward benchmark gatekeeper |
| DeepLOB/GRU microstructure models | trained but inactive | predictive IC exists, execution economics fail |
| VOMA-style order-book SSL pilot | merged research-only pilot | reconstruction learns; no useful downstream alpha yet |
| alpha-discovery / meta-portfolio research | historical infrastructure | not validated for current deployment |
| external literature ingestion | active | VOMA, JEPA, LOBench, image-SSL, AlphaQCM, market microstructure, tokenized-equity corporate actions |

Important model sizes:

- funding ridge model previously tested: about **23 coefficients**;
- DeepLOB microstructure model: small CNN/LSTM, about **62k parameters** depending on exact one-hot feature count;
- GRU control: about **24–26k parameters**;
- VOMA-style transformer pilot: about **705k parameters**;
- no billion-parameter or foundation-scale market model exists here.

The system is semi-autonomous: it proposes and tests hypotheses inside user-specified safety constraints, but it is not self-aware, not self-modifying, and not yet economically validated.

---

## 3. Current scientific verdict

### 3.1 Real capabilities already demonstrated

1. **Causal experimental discipline exists.** Forecasts and policies are frozen before outcomes and evaluated afterward.
2. **Exchange mechanism reconstruction is strong.** Binance funding mechanics, leverage-dependent impact notional, weekend orderbook-EWMA behavior, and piecewise premium logic are now much better understood than at project start.
3. **One exchange parameter was reverse-engineered accurately.** Weekend/holiday Price Index EWMA appears to use alpha `0.001` per second, equivalent to about `0.058264` per minute and half-life about `11.55` minutes. This is inferred from immutable tape, not officially published.
4. **Funding forecasting can be measured causally.** Reconstructed historical validation shows strong short-horizon performance in clean coverage, but long-horizon evidence is still sparse and overlapping.
5. **Corporate-action seams are real mechanical phenomena.** Exact chain precommitments can precede venue API recognition by tens of minutes, and multiplier adjustments can create large treatment/control differences.
6. **Order-book self-supervision genuinely learns reconstruction.** The masked encoder beats random and interpolation controls on reconstruction.
7. **Simple order-book imbalance really predicts short-term mid moves.** Mean IC around +0.09 at 5 seconds in the current weekday tape.

### 3.2 Hard negative results

1. **No validated executable alpha exists.**
2. **Deep directional models are inactive because execution economics fail.**
3. **DeepLOB/GRU IC does not survive spread-based taker execution.** The signal is real but cost-dominated.
4. **Passive execution is not free.** End-of-queue fills are adversely selected; an initially positive replication did not survive cross-sectional liquidity audit.
5. **Omega hierarchy/interactions do not robustly beat simple base models.** In the 21-symbol crypto benchmark, mean accuracy was prior `0.5091`, base `0.5222`, hierarchy `0.5175`, interactions `0.5183`; hierarchy beat base Brier in only 3/21 and interactions in only 1/21. One symbol errored and was recorded, not hidden.
6. **The VOMA-style SSL encoder does not beat the trailing-volatility baseline.** It improves volatility decoding over an identical random encoder, but a one-feature trailing-volatility ridge is much better.
7. **Directional transfer of the SSL encoder is weak/inconclusive.** Bootstrap intervals include zero and direction metrics do not improve.
8. **A positive weekend representation result does not generalize.** Weekend Binance equity perps use orderbook-EWMA index mode and are a different regime.

### 3.3 Most important strategic conclusion

The best current path is **not** “train a bigger neural net on price/order-book data.” External research and local evidence both say the accessible directional signal is often near-linear, near-Markovian, short-lived, and spread-dominated.

The more promising path is structural market inefficiency:

- funding-rate mechanics in tokenized equity/leveraged perpetuals;
- corporate-action multiplier/ex-date processing seams;
- leveraged ETF decay, financing, distributions, and rebalance flows;
- cross-sectional relative value and venue fragmentation;
- execution-aware, capacity-aware low-turnover strategies.

Deep learning should be used where it can beat simple baselines in representation, risk, execution, or regime/state estimation — not as a substitute for structural edge.

---

## 4. Funding-rate intelligence: current detailed state

### 4.1 Mechanism understood so far

For Binance equity/leveraged perpetual funding:

- funding is based on a linearly time-weighted average of Premium Index observations over an 8-hour interval;
- minute positions closer to settlement receive larger triangular weights;
- the funding deadband means small absolute average premium produces exactly zero funding;
- positive funding is income to shorts and cost to longs; negative funding is the reverse;
- TradFi interest-rate component is effectively zero in the current implementation;
- since 2026-12-03, off-hours raw Premium Index points are multiplied by `0.5` before averaging;
- during underlying market closure/weekend/holiday, the equity TradFi Price Index switches to an orderbook-derived Impact Mid Price EWMA mode;
- premium is piecewise: if the Price Index is inside the impact bid/ask band, premium is exactly zero; there is no negative half-spread equilibrium;
- Impact Margin Notional is leverage-dependent: operationally `IMN = 200 USDT / initial-margin-rate at maximum leverage`, approximated as `200 * max leverage` for tier-1 brackets.

Examples of current leverage/IMN mapping discovered from public brackets:

- SKDD/SKUU/TQQQ/SQQQ/MVLL: 20x, about `$4,000` IMN;
- SOXS/INTC/INTW/MUU/SNXX/QQQ: 25x, about `$5,000` IMN;
- SOXL/MRVL/MU/SKHY: 50x, about `$10,000` IMN;
- SNDK: 75x, about `$15,000` IMN.

Leverage bracket snapshots are now recorded hourly in:

- `/home/ubuntu/repos/marketzero/artifacts/binance_leverage_bracket_snapshots.jsonl`

### 4.2 Measured weekend EWMA parameter

High-frequency alignment of immutable depth and mark tapes produced:

- regression alpha: `0.000998` per second;
- median ratio: `0.0009995` per second;
- correlation: about `0.994`;
- inferred exact operating parameter: probably `0.001` per second;
- equivalent minute alpha: `1 - (1 - 0.001)^60 ≈ 0.058264`;
- half-life: about `11.55` minutes.

This is one of the cleanest measurements in the project, but it remains an inference rather than an official constant.

### 4.3 Historical/forward validation so far

Key reconstructed results:

- Deduplicated clean-coverage reconstructed validation for `offhours_30m_median_weighted`: MAE `0.201bp`, bias `-0.073bp` over 70 symbol-settlement pairs.
- In 21 reconstructed nonzero events (`abs(actual) >= 0.5bp`), sign was correct 21/21 for that variant.
- This is encouraging but not statistically strong: rows overlap and many rows were short-horizon.
- At the one long-horizon 2026-12-17 16:00 UTC case, SKDD actual reconstructed funding was `-7.784bp`; ensemble mean forecast `-8.994bp` (error `-1.210bp`), off-hours median `-5.452bp` (error `+2.332bp`).
- Custom minute-impact `mean60` at the same boundary forecast `-6.502bp` for SKDD, error `+1.282bp`.
- One boundary is not validation.

Important anti-overclaim correction:

- A direct audit showed that using the stream's displayed/proxy rate as the evaluation target is partially circular because it is itself a trailing estimate.
- Reconstructed independent actuals are preferred.
- Clean-coverage mature impact forecast errors after re-evaluation were approximately `0.233bp` below 1h, `0.311bp` at 1–2h, `0.400bp` at 2–4h, `0.518bp` at 4–8h, but correlation at long horizon was weak and many outcomes are zero.

### 4.4 Active experiment today: 2026-12-20 16:00 UTC boundary

Boundary timestamp:

- `1797782400000` = `2026-12-20T16:00:00Z`.

Immutable forecast file:

- `/home/ubuntu/repos/marketzero/artifacts/impact_premium_funding_forecast_freeze.jsonl`

Forecast models:

- `zero_future`
- `last1`
- `mean15`
- `mean60`
- `interval_mean`
- `ewma_orderbook`
- `ewma_orderbook_piecewise`
- `ewma_momentum_piecewise`
- `displayed_persistence`

Current freeze status at 13:00 UTC:

- horizon 300 minutes: 96 rows frozen at 11:00;
- horizon 240 minutes: 144 rows frozen at 12:00;
- horizon 180 minutes: 144 rows frozen at 13:00;
- later horizons 120/60/30/15 should freeze at 14:00/15:00/15:30/15:45 if the tailer stays healthy.

All current rows are `diagnostic_incomplete_interval` because a VM sleep/capture gap removed the first part of the funding interval. They are valid model-evaluation observations, not executable evidence.

At 13:00 coverage was about `0.585` of elapsed minutes, but unknown weight fraction was about `0.679` because triangular weighting emphasizes later positions and the first interval minutes are missing.

At 12:50–12:59 the market produced extreme weekend laboratory conditions:

- SOXS premium moved roughly from `+11.2bp` to `-20.2bp` and back toward `-1.9bp` within minutes;
- SOXL moved roughly symmetrically from `-13.1bp` to `+14.6bp` and back toward `+0.36bp`;
- SQQQ moved smaller but nonzero, around `-1bp` to `+1.65bp`.

Despite this, 13:00 frozen model predictions were mostly exactly zero because the triangularly weighted average remains inside the funding deadband and the piecewise EWMA projection expects reversion toward the impact band. This is a good falsification test.

Evaluation command planned after settlement:

```bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis
python scripts/evaluate_funding_forecast_crosscheck.py \
  --settlement-ms 1797782400000 \
  --out /home/ubuntu/repos/marketzero/artifacts/funding_forecast_crosscheck_eval_20261220_1600.json
```

The script compares simple displayed forecasts, mature impact forecasts, and custom minute-impact forecasts against final pre-boundary `markPriceUpdate` evidence, requiring post-boundary target confirmation and maximum proxy age 90 seconds.

### 4.5 Funding questions for the expert

1. Is the implementation of triangular time weighting plus the `0.5` off-hours coefficient exactly consistent with Binance's specification? In particular, coefficients multiply raw premium contributions but not the denominator because the official rule scales the premium points themselves.
2. Is final pre-settlement websocket `markPriceUpdate.r` truly the settled funding rate, or only the final estimate? It needs independent archive reconstruction cross-validation.
3. How should overlapping forecast rows be statistically treated? They are repeated observations, not independent samples.
4. Can the orderbook-EWMA parameter/behavior change by symbol, time, or venue risk state? Is alpha exactly constant?
5. How should missing minutes be modeled without flattering the forecaster? Current gaps are zero-imputed conservatively, but perhaps structural interpolation is more realistic if clearly labeled.
6. Does the extreme weekend reflexive orderbook-EWMA regime create predictable funding/carry or only untradeable noise?

---

## 5. Corporate actions, bStock multipliers, and snapshot races

### 5.1 CRM result

CRM activated exactly at the expected 01:00 UTC boundary. Real trades appeared about one second after the boundary. However visible depth was insufficient for the frozen `$1000` research shadow. Interpretation:

- precommitment/snapshot information is economically relevant;
- market reaction exists but is late/partial;
- capacity/queue position, not signal existence, is the binding constraint;
- for a small roughly `19bp` credit, the trade was not economic after realistic execution.

Rule learned: **no exact pending multiplier, no entry.**

### 5.2 MUU delayed activation result

Exact chain evidence:

- precommitment tx `0xba7909ed16fee52cb88bfd6a7d67aa5ecbcc8d776bc7e129e7b9f770f94a5787` at `2026-12-17T07:23:11Z`;
- effective `07:30:00Z`;
- cumulative multiplier moved `1.0039519680686277 -> 1.0378163437016619`;
- ratio increment `337.3107bp`;
- public RWA API reflected it only around `08:51:26Z`, about 81 minutes later.

Market interpretation:

- MUU perp did not make a wealth-neutral activation jump;
- after 30 minutes its movement was consistent with underlying MU rather than a `337bp` adjustment;
- frozen `$10k` long-bStock/short-perp measurement produced mechanical treatment-control differences of about `$378` at +60s/+5m, `$377` at +30m, `$390` at +2h, with visible exit depth complete at those timestamps.

Critical caveat: this is **not validated executable alpha**. Public data cannot prove customer entitlement, post-record eligibility, operator internal adjustment, withdrawal recognition, queue position, or saleability. Operator burn reduced but did not eliminate excess supply: final pre-activation supply `149,785.42155814` versus record supply `138,440.47121687`.

### 5.3 Leveraged ETF distributions

The system now tracks issuer distribution calendars, official holdings, exact chain precommitments, bStock supply/holders, spot/futures depth, and race tape. The important forward windows are around 2026-12-23 and 2026-12-29 ex-dates.

The hypothesis is narrow:

- not “free dividends exist”;
- rather whether Binance's bStock/perp complex under-adjusts ex-date basis/processing enough that net reinvested distributions exceed execution cost, funding/basis drift, withholding/tax treatment, liquidity constraints, and extra-unit hedge drift.

Tax/legal research changed the prior: properly designated RIC capital-gain distributions can be gross for foreign shareholders rather than automatically 70% net; ordinary investment income can still face withholding. Exact event treatment must be measured.

A major external-research update after the first version of this handoff strengthens the theoretical basis for this experiment. The arXiv:2610.22839 preprint *Basis-Only Funding Is Not Dividend Fair* proves that continuous premium-index funding cannot replicate a predictable dividend atom across arbitrary holding intervals. Dividend fairness requires an explicit event credit/payment, total-return mark, dividend accrual account, or another mechanism carrying the same atom. Binance implements such an atom for ordinary equity perpetuals, but its current methodology explicitly excludes leveraged ETFs from special dividend funding. Therefore a long-bStock/short-leveraged-perp pair is a coherent settlement-mismatch test: the bStock side may receive multiplier/reinvestment economics while the short perpetual benefits from the ex-price drop without paying a symmetric special-funding adjustment. This is still only a hypothesis because pre-event basis compensation, eligibility, withholding, queue/capacity, and hedge drift can erase it.

There is also an exact-formula discrepancy to test: the paper reports observed Binance atoms as approximately `-D/(Mark-D)`, while the currently published Binance methodology states `-D/M` with `M` the real-time mark at execution. They are close for small dividends but not identical; exact event rows should discriminate them.

### 5.4 Expert questions

1. Is there any legitimate way to verify customer entitlement/saleability without placing real trades?
2. How should queue position/cancellation priority be estimated from public depth+trade tape?
3. What is the correct causal design to separate operator inventory management from user harvestable edge?
4. Are these corporate-action seams scalable, or only small operator-inventory artifacts?
5. Are there compliance/venue-rule constraints that make even paper-proven seams non-actionable?

---

## 6. Leveraged ETF decay and residual-hedged experiments

### 6.1 Hypothesis

Pairs of leveraged bull/bear perpetuals or leveraged-perp plus underlying hedge may harvest volatility/financing decay. But “volatility decay” is not free alpha: it is partly the cost of convexity/rebalancing and can be dominated by funding and execution.

### 6.2 Historical evidence

- Historical reconstructions on selected tradable pairs showed large gross monthly values, but these were unstable and sensitive to rebalance frequency, corporate-action artifacts, funding, and depth.
- July–November mean pair funding costs were large in some cases: MUU about `0.941bp` per 8h (~`84.7bp`/30d), INTW `1.087bp` (~`97.9bp`/30d), SNXX `0.593bp` (~`53.3bp`/30d), while MVLL was slightly negative-cost/benefit.
- SKH daily funding alone was about `-432.5bp` cumulative in one archive analysis, so financing can dominate naive decay.

### 6.3 Forward freezes

1. `leveraged_decay_perp_forward_v0_1`
   - hash `ca99212184de0c3b9573ea0d97f4a95154b47f819256db71adb57f38a1b66e59`
   - frozen `2026-12-17T04:17:20.561Z`
   - current diagnostic mark around `+44.7bp` on initial leveraged short notional, but funding coverage is incomplete and rebalances were missed during the VM sleep.

2. `residual_hedged_decay_shadow_v0_1`
   - hash `5966eec3d7c038076bce7c0291b06ddbf23f74778f1417573d1198f3923acf1b`
   - frozen `2026-12-17T08:31:11.637Z`
   - short equal-dollar TQQQ/SQQQ and SKUU/SKDD with daily and threshold hedge arms.
   - latest snapshots explicitly `incomplete_coverage`; SKH legs showed positive diagnostic values around `+112bp`, but this is not valid completed PnL because exact funding boundaries are missing and hedge behavior was interrupted.

### 6.4 Expert questions

1. What is the correct financing-adjusted theoretical decomposition of leveraged-pair decay?
2. Should hedging be daily, weekly, volatility-thresholded, funding-gated, or inventory-banded?
3. How should corporate actions/distributions be separated from volatility decay?
4. Is there a capacity-aware low-turnover implementation that survives spot taker fees and perp funding?
5. What sample length is minimally credible given episodic funding tails?

---

## 7. Deep order-flow and execution models

### 7.1 DeepLOB/GRU validation

A causal validation used depth20 snapshots from 2026-12-16 00:00–07:59 UTC, 12 symbols, context 20 events, horizon 20 events, stride 4, chronological split with target-horizon purge.

Data split:

- train 49,284 sequences;
- validation 16,408;
- test 16,445.

Results:

| model | Spearman IC | gross top-bottom bp | top-decile taker net bp | bottom-decile taker net bp | sign accuracy |
|---|---:|---:|---:|---:|---:|
| DeepLOB | 0.1086 | 2.374 | -3.761 | -3.224 | 0.432 |
| GRU | 0.1030 | 2.401 | -3.853 | -2.441 | 0.436 |
| ridge | 0.0674 | 1.725 | -3.699 | -3.042 | 0.430 |

Interpretation:

- direction/ranking signal is real;
- liquidity-taking execution destroys it;
- deep models improve IC over ridge but not enough to matter economically;
- the model is therefore trained but inactive.

### 7.2 Passive execution

External microstructure research and local probes agree:

- queue position is a first-order variable;
- end-of-queue orders can lose money in equilibrium;
- fills cluster during adverse continuation;
- non-fills cluster when price moves favorably away.

A dynamic execution model initially showed mean execution savings around `+1.064bp` versus taker with positive bootstrap CI in a broad sample, but cross-sectional audit falsified it: positive savings came mainly from illiquid symbols such as SNXX/MUU; in liquid subsets such as SPY/SOXL the same policy was negative (about `-0.25bp` in the cited audit). Therefore there is currently no validated execution alpha.

### 7.3 Simple order-flow baseline on scaled weekday tape

New artifact:

- `/home/ubuntu/repos/marketzero/artifacts/deep_orderflow_weekday_scaled_20261216.json`
- 387,479 depth rows;
- 1,319,675 trade rows;
- 386,676 causal observations.

Across seven liquid symbols:

- mean Spearman IC for top-of-book imbalance/microprice deviation about `+0.090` at 5s;
- about `+0.063` at 10s;
- about `+0.038` at 30s;
- best top-minus-bottom quintile moves only about `1.4–2.2bp` at short horizons.

This confirms predictive structure but also confirms cost dominance. It should become a mandatory baseline for any deep model.

---

## 8. VOMA-style order-book self-supervised pilot

### 8.1 Implementation

Files:

- `marketzero/lob_ssl.py`
- `scripts/train_lob_ssl_pilot.py`
- `docs/lob_ssl_validation.md`

Design:

- input tensor: bid levels best-to-deep then ask levels best-to-deep;
- channels: mid-relative price offset bp and `log1p(quantity)`;
- whole price levels masked across time;
- per-window normalization using only visible levels;
- labels bounded in both event time and receipt time;
- chronological split, purged by maximum label delay;
- holdout windows must start after the boundary;
- cache fingerprinted by input hashes and preprocessing source;
- pretrained encoder compared with identical random encoder and adjacent-level interpolation.

Adversarial review caught real leakage before acceptance:

- hidden levels initially leaked through normalization;
- receipt-time label delay needed enforcement;
- caches needed exact preprocessing/input fingerprints;
- overlapping train snapshots had to be removed from holdout.

This is a validation success even though the model result is negative.

### 8.2 Scaled weekday result

Canonical run:

- `cc5fdc09e5222f8b8e938eb0b82090b01828f8a2a61255021165c05c1c657488`
- 8 hours of weekday tape, 2026-12-16 14:00–21:59 UTC;
- 24,176 windows;
- symbols SOXL/SOXS/TQQQ/SQQQ/QQQ/MU/INTC/SNDK.

Reconstruction:

- random encoder MSE about `1.830`;
- interpolation MSE `0.809`;
- pretrained encoder about `0.500`.

Directional transfer:

- pretrained-minus-random Pearson delta only `+0.00957`;
- bootstrap interval `[-0.00991,+0.02723]` includes zero;
- direction metrics do not improve.

Volatility transfer:

- pretrained beats random encoder:
  - future-vol Pearson `0.5846` vs `0.5399`;
  - future-vol R² `0.4577` vs `0.3881`.
- but trailing-window-volatility ridge beats both:
  - Pearson `0.7335`;
  - rank `0.7839`;
  - R² `0.6616`.

Conclusion: currently the SSL representation is not useful beyond trivial volatility clustering. It is a research proof-of-pipeline, not alpha.

### 8.3 Expert questions

1. Is there a fundamentally better self-supervised objective for near-stationary order books than masked reconstruction?
2. Should trade-flow aggressor imbalance be a separate global token/channel, or concatenated after the encoder?
3. Is event-level market-by-order data essential for meaningful representation learning?
4. Can cross-sectional context add information beyond per-symbol near-Markovian state?
5. How should latent energy/volatility be modeled so it does not collapse onto trailing realized volatility?
6. Is there any evidence that representation pretraining helps execution control rather than directional forecasting?

---

## 9. Omega validation system

The user supplied an “Omega” design and code sketches. The useful parts integrated so far:

- causal multi-timeframe hierarchy: higher-timeframe features are available only after that candle actually closes;
- incomplete candles are NaN and gaps are preserved;
- metrics corrected so first-bar losses count in drawdown and Sortino normalization is not artificially inflated;
- simple walk-forward logistic benchmark acts as a gatekeeper.

Crypto benchmark final artifact:

- `/home/ubuntu/repos/marketzero/artifacts/omega_crypto_benchmark.jsonl`
- 21 completed symbols, 1 recorded error (FTTUSDT insufficient history after processing);
- 4 expanding folds, horizon 6 4h bars.

Mean results:

| experiment | mean accuracy | mean Brier |
|---|---:|---:|
| prior | 0.5091 | 0.24987 |
| base | 0.5222 | 0.24920 |
| hierarchy | 0.5175 | 0.25018 |
| interactions | 0.5183 | 0.25167 |

Interpretation:

- base features beat prior modestly;
- hierarchy/interactions do not robustly improve over base;
- interactions look especially overfit by Brier;
- Omega is currently a falsification gate, not a superintelligence.

PRs:

- [PR #43](https://github.com/rexonce/marketzero/pull/43) merged causal hierarchy/metrics baseline;
- [PR #45](https://github.com/rexonce/marketzero/pull/45) merged Omega synthesis;
- [PR #46](https://github.com/rexonce/marketzero/pull/46) merged crypto benchmark.

---

## 10. External research already integrated

### 10.1 VOMA

*Self-Supervised Learning on Limit Order Books: A Video-Style Masked Autoencoder*.

Key lessons implemented:

- temporal patches are trivial in near-stationary books;
- mask whole levels across time;
- per-window normalization is essential;
- unique data matters more than extra compute at fixed data;
- frozen-probe and random-encoder controls are mandatory;
- volatility decodability can improve while other downstream transfer remains absent.

Local replication: reconstruction and random-encoder volatility gain replicated; directional transfer did not; trailing-volatility baseline dominates.

### 10.2 JEPA feasibility study

<https://bryanvine.github.io/jepa-trader/>

Key reported results:

- self-supervised representations can match supervised encoders;
- they never beat simple linear baselines or produce robust net-of-cost edge;
- LOB signal decays within seconds;
- linear OFI is slightly better than JEPA/deep models;
- latent volatility/energy is weaker than trailing volatility;
- cross-sectional Graph-JEPA captures real relative-value structure but remains below linear reversal;
- latent world-model planning barely trades and reaches about zero Sharpe;
- the wall is market efficiency/cost/signal structure, not model capacity.

This is not treated as peer-reviewed truth, but its design is highly relevant and matches local findings.

### 10.3 LOBench

<https://arxiv.org/html/2505.02139v1>

Key lessons:

- standardized representation evaluation matters;
- frozen LOB encoders can match end-to-end training and transfer across some China A-share datasets;
- reconstruction quality relates to downstream task performance;
- but tasks are reconstruction/trend/imputation, not net-of-cost executable trading.

### 10.4 Image-encoded financial SSL

Key lessons:

- LeJEPA strongest overall in that setting;
- SimCLR strongest on multi-asset heatmaps;
- horizontal flips damage temporal ordering;
- tasks often recover sector/factor structure rather than predict returns;
- single splits, survivorship, and structural breaks are major hazards.

### 10.5 AlphaQCM/formulaic alpha discovery

Key lessons:

- discovery is non-stationary, reward-sparse sequential decision-making;
- synergistic alpha sets matter more than isolated factor IC;
- uncertainty/variance-guided exploration helps;
- human expert alpha seeding helps;
- models must refit as new information arrives.

### 10.6 Dividend-fair funding / settlement design

Primary source: <https://arxiv.org/html/2610.22839>, synthesized in `docs/dividend_fair_funding_synthesis.md`.

Key lessons:

- funding in equity perpetuals is both basis control and cash-flow settlement;
- a predictable dividend is an event atom, not a continuous drift;
- no absolutely continuous basis-only funding path can replicate that atom over arbitrary holding intervals;
- fairness requires an explicit event credit, total-return/dividend-adjusted mark, dividend accrual account, or event-time payment;
- venue-native evidence in the preprint shows a discrete Binance atom and no corresponding atom on standard premium-index venues;
- Binance's current methodology excludes leveraged ETFs from special dividend funding, making them the correct forward test bed;
- market efficiency may still erase harvestable edge through pre-event basis compensation, so the theory raises priority but does not prove profit.

---

## 11. Operational infrastructure

Important active capture/recorder processes include:

- futures mark/quote/trade recorder for many equity/leveraged perpetuals;
- futures depth20 recorder at 500ms;
- bStock spot quote/depth/trade recorder;
- low-latency spot race tape;
- impact-premium minute tailer;
- impact-premium funding forecast freezer;
- leverage bracket snapshot loop;
- issuer holdings/distribution recorders;
- exact chain multiplier/precommitment scanners;
- leveraged-decay forward paper monitors.

Important artifacts:

| path | meaning |
|---|---|
| `artifacts/binance_execution_stream/` | futures mark/quote/trade tape |
| `artifacts/binance_execution_depth_stream/` | futures depth20 tape |
| `artifacts/binance_spot_execution_stream/` | spot execution/depth/trades |
| `artifacts/binance_spot_leveraged_depth1s/` | low-latency leveraged spot race tape |
| `artifacts/impact_premium_minute.jsonl` | minute impact/premium rows |
| `artifacts/impact_premium_funding_forecast_freeze.jsonl` | immutable custom funding forecasts |
| `artifacts/binance_impact_funding_forecast_freeze.jsonl` | mature impact forecast freezes |
| `artifacts/funding_rate_forecast_freeze.jsonl` | simple displayed funding freezes |
| `artifacts/binance_leverage_bracket_snapshots.jsonl` | public leverage/IMN snapshots |
| `artifacts/residual_hedged_decay_freeze.jsonl` | residual-hedged forward freeze |
| `artifacts/leveraged_decay_perp_forward_freeze.jsonl` | first leveraged-decay forward freeze |
| `artifacts/lob_ssl_pilot_runs.jsonl` | immutable representation validation rows |
| `artifacts/omega_crypto_benchmark.jsonl` | Omega multi-symbol benchmark |

Known operational problems:

1. VM slept from roughly 2026-12-17 late morning UTC until 2026-12-20 10:04 UTC, creating a capture gap.
2. This invalidates continuous forward-test completeness; affected rows are labeled incomplete.
3. Some impact-minute backfill rows appear duplicated append-only rows (same minute/version duplicated). The reader deduplicates by minute/version, so numerical effect is minimal, but provenance hygiene should improve.
4. Binance REST `fapi` is HTTP451 region-blocked from the VM; websocket market capture works, and some public HTTPS endpoints such as brackets work.
5. Exact leverage tiers can change; static mappings are invalid. Rolling bracket snapshots are mandatory.

---

## 12. GitHub state

Important merged PRs:

- [PR #25](https://github.com/rexonce/marketzero/pull/25) cross-venue basis/funding provenance;
- [PR #28](https://github.com/rexonce/marketzero/pull/28) maker execution markouts;
- [PR #34](https://github.com/rexonce/marketzero/pull/34) same-venue microstructure;
- [PR #35](https://github.com/rexonce/marketzero/pull/35) causal impact-premium funding mechanics;
- [PR #39](https://github.com/rexonce/marketzero/pull/39) archived singularity-loop findings;
- [PR #41](https://github.com/rexonce/marketzero/pull/41) operational research loop;
- [PR #42](https://github.com/rexonce/marketzero/pull/42) leverage-dependent impact measurement;
- [PR #43](https://github.com/rexonce/marketzero/pull/43) Omega causal validation hierarchy;
- [PR #44](https://github.com/rexonce/marketzero/pull/44) leverage observations;
- [PR #45](https://github.com/rexonce/marketzero/pull/45) Omega synthesis;
- [PR #46](https://github.com/rexonce/marketzero/pull/46) Omega benchmark;
- [PR #47](https://github.com/rexonce/marketzero/pull/47) causal order-book masked representations;
- [PR #48](https://github.com/rexonce/marketzero/pull/48) volatility-transfer probes.

A follow-up branch is being prepared for the trailing-volatility baseline and research synthesis because part of the report commit missed the first rapid merge window.

---

## 13. Immediate experimental calendar

### Today, 2026-12-20

1. 14:00 UTC: verify horizon-120 funding forecast freeze.
2. 15:00 UTC: verify horizon-60 freeze.
3. 15:30 UTC: verify horizon-30 freeze.
4. 15:45 UTC: verify horizon-15 freeze.
5. 16:00 UTC: funding settlement boundary.
6. 16:05 UTC: run exact crosscheck evaluation, append result to report/GitHub, compare all models, especially:
   - causal horizon dependence;
   - MAE/RMSE/bias;
   - sign capture on nonzero events;
   - large nonzero events;
   - whether piecewise/momentum EWMA beats simple baselines;
   - overlapping-row caveats.

### Next week

1. 2026-12-23 distribution window: ProShares-style leveraged ETF events.
2. 2026-12-28/29 distribution windows: Direxion/Tradr events.
3. Monitor issuer amount publication, chain precommitments, exact multiplier events, spot/perp basis/depth, and post-activation recognition.
4. Continue leveraged-decay/residual-hedged paper positions only as diagnostics until coverage is complete.

---

## 14. Highest-value expert contributions requested

If an extremely strong quant/ML expert can only focus on a few things, ask them to answer these:

### A. Market structure / funding

1. Derive the exact Binance funding estimator from first principles and audit the implementation line by line.
2. Determine whether final pre-settlement websocket `r` can be treated as exact settled funding.
3. Build a statistically valid evaluation for overlapping forecast freezes.
4. Analyze whether weekend orderbook-EWMA creates predictable funding/carry after costs or merely reflexive noise.
5. Audit dividend settlement as a separate funding role: measure event atoms, denominator formulas, timing windows, and whether leveraged ETFs truly receive no special funding.

### B. Corporate-action seams

1. Design a proof framework for whether non-operator users could actually harvest multiplier adjustments.
2. Separate mechanical chain-credit artifacts from saleable/withdrawable entitlement.
3. Model queue/capacity and adverse selection in the first seconds after activation.
4. Determine whether these seams are repeatable, legal, scalable, and compatible with venue rules.

### C. Leveraged decay

1. Build the correct financing/convexity/rebalancing decomposition.
2. Compare daily/weekly/threshold/volatility/funding-gated hedge policies under realistic costs.
3. Determine whether the forward positive diagnostics are just beta/corporate-action noise.

### D. Machine learning realism

1. Define a minimum promotion gate deep models must pass. Current proposed gate:
   - beat random encoder;
   - beat interpolation;
   - beat trailing-volatility ridge;
   - beat simple order-flow imbalance/linear ridge;
   - beat multi-period walk-forward;
   - survive realistic execution/capacity.
2. Decide whether order-book SSL is worth continuing at all, and if yes, with what objective.
3. Design a causal trade-flow representation without leaking aggressor info.
4. Evaluate whether cross-sectional/graph context can beat a simple reversal/OFI linear baseline.
5. Focus ML on execution/risk/regime state rather than directional price if that is where signal is strongest.

### E. Statistics

1. Correct for overlapping windows, autocorrelation, cross-symbol common shocks, and multiple comparisons.
2. Use block bootstrap / CPCV / purged walk-forward properly.
3. Separate zero-heavy funding outcomes from economically meaningful nonzero events.
4. Estimate effective sample size honestly.

---

## 15. What not to do

1. Do **not** scale the neural network just because reconstruction improves.
2. Do **not** interpret positive incomplete paper marks as profit.
3. Do **not** trade liquidity-taking HFT signals whose gross edge is below spread/fees.
4. Do **not** treat zero maker fees as zero execution cost.
5. Do **not** overwrite immutable rows or “repair” history after outcomes.
6. Do **not** use future marks nearest in time for minute bars; only prior causal marks are allowed.
7. Do **not** treat funding sign accuracy on zero-heavy data as proof of economic prediction.
8. Do **not** claim superintelligence from mechanism reconstruction alone.
9. Do **not** use real money until a pre-registered paper forward test survives all costs and capacity constraints.

---

## 16. Bottom-line assessment

The project is genuinely closer to a rigorous closed-loop research machine than when it started. It now has causal capture, immutable freezing, external-research integration, adversarial review, and meaningful exchange-mechanism reconstruction. It has discovered real structural phenomena in funding and corporate-action processing.

But it is not close to validated superhuman trading performance. The strongest evidence says simple structural mechanics matter more than deep directional prediction, while deep microstructure models are currently cost-dominated. The next phase should therefore be:

1. exact validation of funding forecasts;
2. forward measurement of corporate-action processing seams;
3. financing-aware leveraged-decay evaluation;
4. simple-baseline-dominated ML only where it adds measurable value;
5. capacity/queue/entitlement realism before any paper-trading promotion.

That is the honest current position.
