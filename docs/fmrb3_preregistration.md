# FMRB-3 Preregistration — combination-aware noise-controlled financial meta-research

Protocol: `FMRB3-COMBO-EB-v1.0`
Date frozen: 2026-12-21
Status: design freeze before implementation, validation root generation, or validation outcomes

## 1. Scientific question

Can a financial meta-research controller become a better scientist when noisy episode evidence is explicitly treated as noisy evidence, rather than as a winner-take-all ranking?

FMRB-3 tests two separable hypotheses on a fresh validation cohort:

1. **Forecast-combination hypothesis.** A fixed, strictly causal combination of heterogeneous prediction pipelines outperforms the strongest individual fixed pipeline. This follows the forecast-combination literature originating with Bates and Granger and surveyed by Timmermann, Stock, and Watson: simple combinations are often hard to beat because model instability, estimation error, and misspecification make ex-ante best-model selection fragile.
2. **Noise-aware adaptive hypothesis.** Empirical-Bayes shrinkage and contextual transfer can add practical causal value beyond that robust fixed combination. This follows the winner's-curse/selection-bias literature, including White's reality check and empirical-Bayes analyses of selection bias such as Tweedie-type shrinkage: noisy observed winners regress toward the mean, so intelligent adaptation must pool and shrink evidence rather than simply copy the last winner.

This benchmark tests predictive research-program selection only. It does not test trading execution, portfolio construction, market impact, risk management, profitability, or paper-trading readiness.

## 2. Why FMRB-3 is not a repeat of FMRB-2

Post-validation diagnostics on the already-burned FMRB-2 panel showed:

- time-of-day-balanced split-half reliability remained low;
- selecting the best action in one half of an episode and evaluating it in the other half underperformed fixed `simple_rev18` by approximately 0.0055;
- previous-month winner persistence exceeded fixed reversal by only about 0.0027, below the frozen practical margin of 0.005;
- causal z-score combinations materially exceeded both fixed reversal and the adaptive hard-selection policy in exploratory analysis of that burned panel.

The exploratory combination result is not validation evidence. It motivated a stronger control. FMRB-3 therefore makes the benchmark harder for adaptive hard selection rather than easier: the adaptive controller must beat a robust fixed combination, not merely a weak individual-pipeline baseline.

The primary fixed combination, `zmean_rev_closepos_marketrel`, was selected before this freeze from a small deterministic candidate set because it was the best causal combination in pre-validation development episodes. The burned-panel diagnostic is documented as motivation and is not hidden. Fresh validation outcomes have not been generated.

## 3. Development assets

The same 18 development assets are retained:

`BTCUSDT, ETHUSDT, BNBUSDT, XRPUSDT, ADAUSDT, SOLUSDT, DOGEUSDT, TRXUSDT, LINKUSDT, LTCUSDT, ATOMUSDT, ETCUSDT, XLMUSDT, NEOUSDT, AVAXUSDT, DOTUSDT, UNIUSDT, AAVEUSDT`

Development experiment rows cover 2022-01 through 2026-11 and enter causal memory exactly as in FMRB-2. Development assets are never scored as validation episodes.

## 4. Fresh validation cohort

All previously inspected development, FMRB-1-candidate, and FMRB-2-candidate symbols are quarantined. The prior union contains 174 symbols.

The candidate universe is the frozen outcome-blind Binance active spot USDT scan in `data/fmrb3_design/binance_usdt_listing_scan_20261221.json`. Explicitly excluded stable/fiat-backed or wrapped/staked representations are:

`BNSOLUSDT, EURIUSDT, FDUSDUSDT, TUSDUSDT, USDCUSDT, WBETHUSDT, WBTCUSDT`

Candidates must have first active 4h data before 2025-01-01. Validation entry is staggered: an asset enters at the first month in 2024-01 through 2026-11 whose month start is at least 361 days after its first observed active 4h timestamp. No asset is scored before that entry month.

The deterministic quality rules are:

- coverage at least 0.98 from first canonical availability/listing through 2026-12-01;
- maximum gap no more than 12 four-hour bars;
- positive OHLC and nonnegative volume;
- at least 90% row coverage in every scored episode;
- at least 98% coverage of the causal 2160-bar training window immediately before entry;
- median dollar volume at least 100,000 in that training window;
- one-bar log-return volatility at least 0.005 in that training window.

The outcome-blind audit is frozen in `data/fmrb3_design/candidate_universe_audit.csv` (SHA256 `bd3fcbc48f825ee84fa23e93821fbd3dac8e2a02e2ed2e6c7e645de4730962c0`). The frozen validation cohort contains exactly these 98 assets:

`1000CATUSDT, 1000SATSUSDT, 1MBABYDOGEUSDT, ACEUSDT, ACTUSDT, AEVOUSDT, AIUSDT, ALPINEUSDT, ALTUSDT, APEUSDT, APTUSDT, ARBUSDT, ARKMUSDT, ARKUSDT, ASTRUSDT, AXLUSDT, BANANAUSDT, BBUSDT, BEAMXUSDT, BLURUSDT, BOMEUSDT, BONKUSDT, CATIUSDT, CETUSUSDT, COWUSDT, CYBERUSDT, DOGSUSDT, DYMUSDT, EDUUSDT, EIGENUSDT, ENAUSDT, ETHFIUSDT, FLOKIUSDT, GASUSDT, GMTUSDT, GMXUSDT, GNSUSDT, GUSDT, HMSTRUSDT, IDUSDT, IOUSDT, IQUSDT, JTOUSDT, JUPUSDT, KAIAUSDT, LDOUSDT, LISTAUSDT, LQTYUSDT, LUMIAUSDT, LUNCUSDT, MAGICUSDT, MANTAUSDT, MAVUSDT, MEMEUSDT, METISUSDT, MEUSDT, MOVEUSDT, NEIROUSDT, NOTUSDT, OPUSDT, ORCAUSDT, ORDIUSDT, OSMOUSDT, PENDLEUSDT, PENGUUSDT, PEPEUSDT, PIXELUSDT, POLUSDT, POLYXUSDT, PORTALUSDT, PYTHUSDT, RENDERUSDT, REZUSDT, RONINUSDT, RPLUSDT, SAGAUSDT, SCRUSDT, SEIUSDT, SSVUSDT, STRKUSDT, SUIUSDT, SYNUSDT, TAOUSDT, THEUSDT, TIAUSDT, TNSRUSDT, TURBOUSDT, TUSDT, USTCUSDT, USUALUSDT, VANAUSDT, WIFUSDT, WLDUSDT, WOOUSDT, WUSDT, XAIUSDT, ZKUSDT, ZROUSDT`

The deterministic excluded candidates are:

- `CVCUSDT`: continuity/gap/training-coverage/liquidity failure
- `FTTUSDT`: continuity/gap/training-coverage failure
- `GLMUSDT`, `NEXOUSDT`, `PROMUSDT`, `QKCUSDT`, `STEEMUSDT`: training-window liquidity failure

The frozen per-asset entry months are in `data/fmrb3_design/validation_entry_months.json`. The design contains 2,248 eligible validation asset-month episodes. No asset may be added, removed, substituted, or reweighted after this freeze.

## 5. Unbalanced-panel estimand

Because entry is staggered, the validation panel is intentionally unbalanced. The estimand is the mean paired contrast over the deterministic eligible asset-month episode set, with every policy compared on exactly the same episodes. Entry-time composition is part of the design and must be reported with entry-month diagnostics.

Raw price history may train pipelines before entry. Experiment outcomes for a validation asset do not exist before its entry month and are never imputed. Once an episode completes, all action rewards for that episode become complete ex-post causal feedback for later months.

## 6. Atomic prediction pipelines

The six atomic pipelines are unchanged from FMRB-2:

1. `simple_rev18`
2. `simple_closepos`
3. `meanrev_ridge`
4. `micro_ridge`
5. `marketrel_ridge`
6. `all_ridge`

Reward remains the Spearman rank correlation between causal predictions and realized next-bar reference-excess returns inside the completed monthly episode. Rank IC is a predictive research metric, not economic return.

## 7. Strictly causal combination pipelines

Heterogeneous raw predictions are not directly comparable. FMRB-3 therefore does **not** use within-episode ranks or any transformation that can depend on future episode predictions. Instead, each pipeline prediction is z-scored using only information available before the episode:

- for simple deterministic signals, the scaling mean and standard deviation are computed from that same signal over the causal trailing 2160-bar training window immediately before the episode;
- for ridge pipelines, the scaling mean and standard deviation are computed from the fitted ridge model's in-sample predictions over that same causal training window;
- the episode prediction is `(prediction - training_prediction_mean) / training_prediction_std`;
- at least 100 finite training predictions are required, otherwise that component is missing;
- a combination is the arithmetic mean of available component z-scores, requiring at least two finite components.

The five combination actions are:

1. `zmean_all`: all six atomic pipelines
2. `zmean_ridges`: the four ridge pipelines
3. `zmean_simple`: `simple_rev18` and `simple_closepos`
4. `zmean_rev_marketrel`: `simple_rev18` and `marketrel_ridge`
5. `zmean_rev_closepos_marketrel`: `simple_rev18`, `simple_closepos`, and `marketrel_ridge`

`zmean_rev_closepos_marketrel` is the primary fixed combination control and is also called `combo3` in policy names.

## 8. Action menu and feedback

The full feedback action menu contains the six atomic actions plus the five causal combination actions. Every action receives complete ex-post feedback after every eligible episode. There is no artificial censorship of unchosen-action outcomes.

For diagnostic replication, atomic-only controllers use only the six atomic actions. The primary adaptive architecture uses the full 11-action menu, because a scientifically meaningful controller must be allowed to choose robust combinations rather than being artificially restricted to atomic programs.

## 9. Policies

Frozen fixed controls:

- `fixed_rev18`: always `simple_rev18`
- `fixed_combo3`: always `zmean_rev_closepos_marketrel`
- `fixed_combo_all`: always `zmean_all`
- `fixed_best_train`: fixed full-menu action with best pre-2024 development mean
- `uniform`: uniform random full-menu action, root-seeded

Causal memory controls use the full action menu:

- `within_mean`
- `within_recent6`
- `static_contextual`, fitted only on pre-2024 development outcomes
- `placebo_hard`, context-permuted fixed-shrinkage controller
- `placebo_eb`, context-permuted empirical-Bayes controller

Context scaling remains anchored to development assets. Placebo controllers permute memory contexts with root-derived month-specific seeds exactly as in FMRB-2; validation contexts never alter the coordinate system. Placebo residual rows stay in the permuted world.

Adaptive controllers:

- `transfer_hard`: contextual transfer with the legacy fixed asset-residual shrinkage constant 6
- `transfer_eb`: contextual transfer with empirical-Bayes asset-residual shrinkage

Atomic diagnostic controllers:

- `within_recent6_atomic`
- `transfer_hard_atomic`
- `transfer_eb_atomic`

## 10. Empirical-Bayes noise-aware shrinkage

For each action `a`, the contextual ridge model is first fitted exactly as in FMRB-2 using causally available memory. Residuals are reward minus context-model prediction. Let asset `i` have `n_ia` residual observations, residual mean `m_ia`, and within-asset residual sum of squares `ss_ia`.

The noise scale is the pooled within-asset variance:

`sigma_a^2 = sum_i ss_ia / sum_i (n_ia - 1)`, over assets with `n_ia >= 2`.

The asset-effect variance is estimated by the standard unbalanced one-way random-effectsANOVA moment estimator. With `G` assets, total count `N = sum_i n_ia`, weighted grand residual mean `m_a`, and

`n0_a = (N - sum_i n_ia^2 / N) / (G - 1)`,

the between-asset mean square is

`MSB_a = sum_i n_ia (m_ia - m_a)^2 / (G - 1)`,

and the latent asset-effect variance estimate is

`tau_a^2 = max(0, (MSB_a - sigma_a^2) / n0_a)`.

The empirical-Bayes posterior asset adjustment for a current validation asset is

`adjustment_ia = [n_ia tau_a^2 / (n_ia tau_a^2 + sigma_a^2)] m_ia`.

The final EB score is contextual prediction plus this adjustment. If a variance component is not finite, if fewer than two assets are available, or if `sigma_a^2` is zero, the asset adjustment is zero rather than invented. If `tau_a^2 = 0`, the controller correctly refuses asset-specific residual adaptation. This is deliberately conservative.

Residuals are in-sample ridge residuals. This may understate residual noise and therefore can under-shrink rather than over-shrink; it is a documented approximation, not hidden exact Bayesian inference. The controller is still more noise-aware than the arbitrary fixed shrinkage constant because the amount of residual adaptation is estimated from causal evidence rather than hard-coded.

## 11. Primary contrasts

For every eligible validation asset/month episode, paired rewards are compared on exactly the same episode set:

- `C1 = fixed_combo3 - fixed_rev18`
- `C2 = transfer_hard_atomic - fixed_rev18`
- `C3 = transfer_eb - transfer_hard`
- `C4 = transfer_eb - within_recent6`
- `C5 = transfer_eb - static_contextual`
- `C6 = transfer_eb - placebo_eb`
- `C7 = transfer_eb - fixed_combo3`
- `C8 = transfer_hard - fixed_combo3`

C1 tests combination replication. C2 diagnoses legacy atomic hard-selection replication. C3 isolates the incremental effect of empirical-Bayes shrinkage in the same full action menu. C4 tests continual memory beyond within-asset recency. C5 tests continual updating beyond a static contextual model. C6 tests semantic context against placebo. C7 is the primary practical adaptive contrast against the robust combination control. C8 reports whether legacy hard selection clears that stronger control.

The practical margin remains `delta = 0.005` average monthly rank-IC improvement.

## 12. Inference

Inference uses the same conservative dependence-sensitivity envelope as FMRB-2 v1.1:

1. asset-cluster bootstrap;
2. contiguous non-overlapping three-month block bootstrap, preserving a final partial block;
3. joint asset-by-month-block bootstrap;
4. conservative interval equal to the outer envelope of those intervals.

The unbalanced panel's missing ineligible asset/month cells remain missing and are never counted as evidence. Bootstrap replicate count is 10,000 and is seeded deterministically from the private validation root.

This remains a dependence-sensitivity envelope, not exact finite-sample inference. It does not re-simulate counterfactual adaptive learning trajectories and cannot fully handle arbitrary persistent common shocks. Residual inferential fragility must be reported.

## 13. Frozen decision rules

Let `lo(C)` and `hi(C)` denote conservative interval endpoints.

### 13.1 Decision axes

**Combination replication**

- `PASS` if `lo(C1) > delta`
- `FAIL-HARM` if `hi(C1) < 0`
- `FAIL-PRACTICAL` if `hi(C1) < delta` but not FAIL-HARM
- otherwise `INCONCLUSIVE`

**Empirical-Bayes increment**

- `PASS` if `lo(C3) > 0`
- `FAIL` if `hi(C3) < 0`
- otherwise `INCONCLUSIVE`

**Semantic evidence**

- `PASS` if `lo(C6) > 0`
- `FAIL` if `hi(C6) < 0`
- otherwise `INCONCLUSIVE`

**Continual-memory evidence**

- `PASS` if `lo(C4) > 0`
- `FAIL` if `hi(C4) < 0`
- otherwise `INCONCLUSIVE`

### 13.2 Primary architecture decision

1. `PASS-ADAPTIVE-BEYOND-COMBINATION` if `lo(C7) > delta`, `lo(C6) > 0`, and `lo(C4) > 0`.
2. Otherwise `FAIL-HARM` if `hi(C7) < 0` or `hi(C4) < 0`.
3. Otherwise `FAIL-PRACTICAL` if `hi(C7) < delta`.
4. Otherwise `PASS-COMBINATION-BASELINE` if `lo(C1) > delta`.
5. Otherwise `INCONCLUSIVE`.

`PASS-COMBINATION-BASELINE` means only that the fixed combination replicated a practically meaningful improvement over fixed reversal; it does not by itself prove that no adaptive method can add value. `PASS-ADAPTIVE-BEYOND-COMBINATION` is the only result that supports the stronger claim that noise-aware episode-specific adaptation adds practically meaningful value beyond robust combination under this benchmark.

No top-up validation, seed replacement, asset replacement, margin revision, contrast reweighting, controller tuning, or action-menu revision is permitted after outcome inspection.

## 14. Validation-control protocol

Before official validation:

1. implementation must be frozen at a public commit;
2. deterministic development integrity evidence must be archived;
3. a private 32-byte validation root must be generated outside the repository with owner-only permissions;
4. only the SHA256 commitment of the exact raw root bytes may be published before validation;
5. exactly one official validation run may generate the outcome matrix, policy rows, and evaluation artifact;
6. existing validation artifacts must cause refusal rather than overwrite;
7. replay/hash provenance must be archived with the outcome.

Development/proxy evidence may be used only to verify integrity and feasibility, not to tune validation decision rules.

## 15. Reuse and burning rule

Once FMRB-3 validation outcomes are inspected, all 98 validation assets become burned for future validation claims. They may be demoted to development/memory in a later explicitly new benchmark, but may never again be presented as unseen validation assets.

## 16. Non-claims and limitations

Even a PASS would mean only that the frozen mechanism improved predictive research-program selection under this benchmark. It would not establish profitable trading alpha, execution feasibility, portfolio-level risk control, general scientific intelligence, superintelligence, or live/paper-trading readiness.

Important limitations are:

- the universe is conditioned on symbols active in the frozen 2026-12 scan;
- staggered entry induces changing cohort composition;
- distressed assets such as LUNC/USTC remain eligible when deterministic rules pass, because excluding them ex post would create researcher discretion;
- rank IC is not economic profitability;
- empirical-Bayes variance decomposition is an approximation under time-varying latent effects;
- bootstrap inference remains fragile under persistent common shocks;
- exploratory evidence from the burned FMRB-2 panel motivated the combination control, so researcher degrees of freedom exist even though the validation cohort itself is fresh.
