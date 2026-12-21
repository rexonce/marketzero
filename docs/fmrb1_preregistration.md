# FMRB-1 Preregistration Draft

Protocol identifier: `FMRB1-CAX-SCIENCE-v1.1`  
Draft date: 2026-12-21  
Status: frozen for implementation after a pre-implementation amendment. No validation outcome matrix has been computed.

**Amendment v1.1 (before implementation or outcomes):** the initial bandit-style draft withheld unchosen-action outcomes and used epsilon exploration. That design was rejected as scientifically artificial for this action menu: simple causal pipelines can be backtested or paper-simulated exhaustively after each completed month at negligible cost. FMRB-1 therefore uses complete causal feedback for all actions and tests statistical model-selection transfer/generalization, not an artificially manufactured explore-exploit scarcity. Costly experiment selection remains a separate future benchmark question.

## 1. Scientific question

Does causally accumulated experience from financial prediction experiments improve later model-selection decisions on unseen crypto assets, beyond strong fixed, random, within-program, static-contextual, and placebo controls?

This benchmark tests predictive research-policy learning only. It does not test portfolio construction, execution, fees, borrow, funding, market impact, or paper-trading readiness.

## 2. Units and causal ordering

- Program: one crypto asset.
- Episode: one calendar month of prediction for one asset.
- Decision time: the close of the last complete 4h bar before the episode month begins.
- At each decision time the controller selects exactly one forecasting pipeline.
- The pipeline is trained only on feature/label pairs whose label is fully realized before the episode start and then produces predictions inside the episode.
- Episode reward is the mean forward predictive rank IC inside that episode. Once the episode is complete, its realized reward becomes legitimate experience for later episodes. It is never available to the decision that generated it.
- Episodes at the same monthly decision time are updated as a batch; no within-batch ordering advantage is allowed.

## 3. Data and universes

### Reference/development assets

The public development cohort is the 18-asset crypto universe already inspected during feasibility analysis:

BTCUSDT, ETHUSDT, BNBUSDT, XRPUSDT, ADAUSDT, SOLUSDT, DOGEUSDT, TRXUSDT, LINKUSDT, LTCUSDT, ATOMUSDT, ETCUSDT, XLMUSDT, NEOUSDT, AVAXUSDT, DOTUSDT, UNIUSDT, AAVEUSDT.

These assets may be used for controller training, calibration, development integrity tests, and continuing causal experience during validation. They are not part of the scored validation cohort. Validation assets enter research coverage at 2024-01: their raw historical prices may train pipelines and context features, but their pre-2024 experiment outcomes are not computed or used as controller memory. This distinction is required for a meaningful unseen-program holdout.

### Validation candidates

The candidate validation cohort is fixed before outcome inspection:

ALGOUSDT, AXSUSDT, BATUSDT, BCHUSDT, CELOUSDT, CHZUSDT, COMPUSDT, CRVUSDT, DASHUSDT, DYDXUSDT, ENJUSDT, ENSUSDT, FETUSDT, FILUSDT, FLOWUSDT, FTMUSDT, GALAUSDT, GLMRUSDT, GRTUSDT, HBARUSDT, ICPUSDT, IMXUSDT, INJUSDT, IOTAUSDT, KAVAUSDT, KSMUSDT, MANAUSDT, MKRUSDT, NEARUSDT, QTUMUSDT, SANDUSDT, SNXUSDT, STORJUSDT, THETAUSDT, VETUSDT, XTZUSDT, YFIUSDT, ZECUSDT, ZRXUSDT.

A candidate is included only if all of the following deterministic data-quality rules pass over `2022-01-01` through `2026-06-30`:

1. Binance Vision monthly 4h spot archives are available for every required month;
2. at least 98% of expected continuous 4h bars are present;
3. no gap exceeds 12 consecutive bars;
4. all OHLC values are positive and volume is nonnegative;
5. every scored validation episode has at least 90% of its expected bars.

Excluded candidates are logged with the failed rule before validation. There is no substitution and no outcome-based exclusion.

### Scored validation period

Scored episodes are calendar months from 2024-01 through 2026-06 inclusive: 30 monthly episodes per included validation asset. Later months are reserved for a possible independent forward extension and are not part of FMRB-1.

### Bar timestamp convention

Raw Binance klines are indexed by bar open time. Before any feature, label, context, episode-boundary, or quality-grid computation for the benchmark panel, timestamps are shifted by one 4h bar so panel time denotes the completed bar close. This preserves exact causal ordering at calendar month boundaries.

### Market reference

The market-residual reference is the equal-weight mean next-bar log return of the development assets with valid data at that bar, excluding the target asset if it is itself a development asset. Validation-asset outcomes are not needed to construct the reference.

## 4. Prediction target and reward

For asset \(i\) at bar \(t\):

\[
r_{i,t+1} = \log(C_{i,t+1}/C_{i,t})
\]

and the target is

\[
y_{i,t} = r_{i,t+1} - \operatorname{mean}_{j\in R_t,j\ne i}(r_{j,t+1}),
\]

where \(R_t\) is the valid reference panel. At decision time \(t\), \(y_{i,t}\) is unknown and may only be used to score the completed episode or to train later pipelines.

Episode reward is the Spearman rank correlation between pipeline predictions \(\hat y_{i,t}\) and realized \(y_{i,t}\) across all valid bars within that calendar month. If either side has zero variance, the episode is marked missing rather than imputed.

This is predictive accuracy, not economic return.

## 5. Frozen action menu

All learned pipelines use trailing feature/label pairs from the 2,160 completed 4h bars (approximately 360 days) whose feature timestamp `t` satisfies `t <= episode_start - 2 bars`, so every training label is fully realized before episode start. Features are computed causally from data up to each bar close. Training feature means/standard deviations are estimated only on the training window.

1. `simple_rev18`: prediction is negative 18-bar log return, \(-\log(C_t/C_{t-18})\).
2. `simple_closepos`: prediction is negative centered close position in the current bar, where centered close position is `(close-low)/(high-low)-0.5` and zero when high equals low.
3. `meanrev_ridge`: ridge regression on causal return features at horizons 1, 3, 6, and 18 bars.
4. `micro_ridge`: ridge regression on Parkinson volatility, Amihud illiquidity, dollar-volume ratio, close position, and volume ratio.
5. `marketrel_ridge`: ridge regression on market-relative/idiosyncratic 5-bar and 20-bar returns plus raw 6-bar and 18-bar returns.
6. `all_ridge`: ridge regression on the union of the above feature groups.

Ridge hyperparameter is fixed at `alpha=10.0`. No nonlinear or deep model is part of FMRB-1; richer model families are explicitly deferred because they are not needed to answer the narrow research-policy question.

## 6. Controller state features

For asset \(i\) and episode month \(m\), the nonintercept context vector is computed from the trailing 1,080 completed bars before episode start:

1. log median dollar volume;
2. return volatility;
3. lag-1 return autocorrelation;
4. correlation to the reference-market return;
5. trailing 180-bar reference-market volatility;
6. trailing 180-bar reference-market log return.

Features are clipped to finite values and then z-scored within each action-specific training memory at update time. Z-scores are clipped to `[-3, 3]`. Validation contexts are never used to estimate scaler parameters.

## 7. Controllers and controls

### `fixed_rev18`

Always selects `simple_rev18`. This is the primary fixed/simple control because feasibility analysis showed it is strong.

### `fixed_best_train`

Selects the action with the highest mean realized reward in development-asset episodes before 2024-01 and never adapts. If this is the same as `fixed_rev18`, the controls are reported as identical rather than double-counted.

### `uniform`

Selects uniformly among all six actions using the validation-root seed.

### `within_mean`

For each validation asset independently, selects the action with the highest cumulative within-program empirical mean using complete causal feedback from all prior episodes. It has no cross-program memory. Cold-start ties are broken by the root-seeded deterministic tie stream.

### `within_recent6`

For each validation asset independently, selects the action with the highest mean over up to the six most recent completed within-program episodes, requiring at least three observations and otherwise falling back to the cumulative within-program mean. This is a strong local-adaptation control because complete causal feedback is available.

### `static_contextual`

Fits the contextual ridge scoring model defined below using only development-asset outcomes completed before 2024-01. It is then frozen: it may use current context features but no validation outcomes and no post-2024 outcomes. This control separates static cross-program structure from continual adaptation.

### `transfer_contextual`

Maintains a causally expanding complete-feedback memory of all completed development and validation episodes and all actions. At every decision it may use only episodes completed before that decision. For each action \(a\), it fits ridge regression of realized reward on context:

\[
\hat w_a = \arg\min_w \sum_{(x,r)\in D_a} (r-x^\top w)^2 + 25\sum_{j>0} w_j^2,
\]

where the intercept is unpenalized. If an action has fewer than 24 observations, the contextual slopes are zero and the intercept is its empirical mean.

For current asset \(i\), compute residuals \(e=r-x^\top\hat w_a\) and an asset-specific shrunk residual mean

\[
b_{ia} = \frac{\sum_{D_{ia}} e}{|D_{ia}|+6}.
\]

The exploitation score is

\[
s_{ia}=x_i^\top\hat w_a+b_{ia}.
\]

The controller selects argmax. Updates occur only after a monthly batch completes. There is no epsilon exploration because withholding already-computable causal backtest outcomes would be artificial for this low-cost action menu.

### `placebo_context`

Identical to `transfer_contextual`, except nonintercept context vectors are permuted within the training memory using a separate root-derived placebo stream before every ridge fit. This preserves reward distributions and adaptation mechanics while destroying semantic context alignment. It is a mechanism control, not a claim that every aspect of dependence is perfectly preserved.

### Oracle diagnostics

Noncausal oracle action means and per-episode oracle selections are reported only as diagnostics. They are not benchmarks for PASS and are not used by any controller.

## 8. Primary estimands

Let \(R_{c,i,m}\) be the realized episode reward that controller \(c\) would receive for validation asset \(i\) in month \(m\) under its own causal action sequence. Primary paired contrasts are positive when transfer is better:

1. `C1 = transfer_contextual - fixed_rev18`;
2. `C2 = transfer_contextual - within_recent6`;
3. `C3 = transfer_contextual - static_contextual`;
4. `C4 = transfer_contextual - placebo_context`.

Because policies are replayed over the same episodes, contrasts are paired at the episode level. Tie-breaking and bootstrap randomness are derived from one private validation root.

## 9. Statistical inference

The primary endpoint is the mean paired contrast across all valid validation asset-months.

Dependence-aware uncertainty is mandatory:

- asset-cluster bootstrap resamples validation assets with replacement;
- calendar-month block bootstrap resamples contiguous 3-month blocks with replacement;
- both use 10,000 replicates and root-fixed seeds;
- for each contrast, report both intervals and a conservative envelope whose lower bound is the smaller lower bound and whose upper bound is the larger upper bound.

The conservative envelope is the decision interval. No Gaussian-only or independent-episode inference is used for PASS/FAIL.

## 10. Decision rules

Let \(\delta=0.005\) mean rank-IC units be the minimum practically meaningful improvement.

- `FAIL`: the conservative upper confidence bound is below 0 for either `C1` or `C2`.
- `PASS-TRANSFER`: conservative lower confidence bound is above \(\delta\) for both `C1` and `C2`, and the lower bound for `C4` is above 0.
- `PASS-CONTINUAL`: all `PASS-TRANSFER` conditions hold and the conservative lower confidence bound for `C3` is also above \(\delta\).
- Otherwise `INCONCLUSIVE`.

Interpretation restrictions:

- `PASS-TRANSFER` supports accumulated cross-program transfer but not necessarily continual adaptation beyond static structure.
- `PASS-CONTINUAL` supports both transfer and incremental value from continual updating.
- Any PASS remains a narrow predictive model-selection result. It is not market alpha, not paper-trading validation, and not financial superintelligence.
- There is no top-up validation, post-hoc margin change, seed replacement, or outcome-based action-menu revision.

## 11. Blinding, root commitment, and one-shot validation

Before computing any validation-cohort outcome matrix:

1. implementation and data-quality manifest are frozen;
2. raw validation data file hashes are committed;
3. a private 256-bit validation root is generated outside the repository with owner-only permissions;
4. only its SHA-256 commitment is published;
5. development integrity tests must pass exactly;
6. the official validation is run once under the frozen root.

The private root seeds deterministic tie-breaking, placebo permutations, and bootstrap indices. It is never committed. If a bug is discovered after outcome inspection, the contaminated run is archived as failed provenance and any correction is a separately labeled audit, not a silent replacement.

## 12. Required integrity tests

Before validation, the implementation must pass:

1. cutoff tests proving features and training labels never cross episode start;
2. exact replay hash equality for development dry runs;
3. root-determinism tests;
4. action-interface tests proving controllers only receive completed prior rewards;
5. monthly batch-order invariance tests;
6. no validation-cohort outcome file exists before the commitment checkpoint;
7. data-manifest and raw-archive hash verification;
8. explicit audit that completed prior outcomes for all actions are available only after their episode close, and no current/future validation outcome is exposed to any non-oracle controller.

## 13. Known limitations accepted in advance

- Static asset lists create survivorship bias.
- Validation is historically blinded, not truly prospective.
- Calendar-month episodes sharing market regimes are strongly dependent.
- Rank IC is not profitability and ignores costs/execution.
- Liquidity/volume relationships may reflect compensation for liquidity provision, microstructure artifacts, or changing market composition.
- The action menu is intentionally small and linear/simple; PASS would not imply superiority of rich ML or deep models.
- FMRB-1 does not test costly experiment allocation. Because these pipelines are cheap to evaluate, complete causal feedback is the honest baseline; budgeted deep experiment selection must be tested separately.
