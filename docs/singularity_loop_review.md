# MarketZero Singularity Loop — Second Deep Audit and Hardening Iteration

Date: 2026-12-14  
Repository: `rexonce/marketzero`  
Branch/PR: `devin/1797238133-research-hardening` — https://github.com/rexonce/marketzero/pull/6  
Latest local commit at report time: `cedcff9`

## Executive verdict

MarketZero is now a substantially more honest research system after this iteration, but it is **not yet a validated trading system**, and it is nowhere near a defensible “super intelligence” or singularity claim.

The correct current action is **paper-trading research only**. A live trade is not justified because:

1. The committed crypto AlphaPool fails its own validation window: validation IC `+0.00853`, validation net Sharpe `-0.9294`, validation return `-8.49%`.
2. Much of the pool’s apparent diversity was artifactual: several high-weight expressions were cross-sectionally rankless.
3. The strongest positive crypto holdout result is regime-dependent and behaves substantially like a crash/defensive hedge rather than stable all-weather alpha.
4. Both equity and crypto historical universes remain survivorship-biased.
5. Existing RL checkpoints are invalid for the corrected architecture/scaling semantics and must be retrained.
6. CPCV in the repository is stream-level, not full pipeline-level nested validation.

A paper signal can be produced, but it is explicitly marked **research evidence, not a tradable signal**.

## What was verified in the prior committed artifacts

### Crypto artifact

Static crypto long/short holdout reproduction remains numerically consistent with the artifact:

| Period | Raw return | Raw Sharpe | Vol-target return | Vol-target Sharpe |
|---|---:|---:|---:|---:|
| Train | +484.3% | 2.61 | +52.9% | 2.70 |
| Validation | -4.1% | -0.45 | -1.6% | -0.40 |
| RL buffer | -15.8% | -0.51 | -1.1% | -0.10 |
| Final holdout | +29.2% | 1.30 | +14.2% | 1.65 |

The positive winter holdout is real arithmetic, but not clean evidence of robust alpha because validation and the intervening buffer are negative.

### Crypto RL artifact

The committed crypto Stochastic MuZero ensemble is rejected by its own promotion gate:

- Holdout Sharpe: `-0.353`
- DSR: `0.0226` versus required `>= 0.5`
- Multi-seed median Sharpe: `-0.77`
- Positive seed fraction: `0%`
- Verdict: `REJECT_RESEARCH_ONLY`

The checkpoint paths in committed artifacts are local Windows paths, so those exact networks cannot currently be independently reloaded or reproduced on this VM.

### Equity artifact

The equity ensemble looks superficially better but is still correctly rejected:

- Holdout return: `+12.75%`
- Sharpe: `0.51`
- Max drawdown: `16.29%`
- DSR: `0.1901` versus required `>= 0.5`
- PBO: `0.6667` versus required `<= 0.35`
- Verdict: `REJECT_RESEARCH_ONLY`

Static equity long-only alpha (`+25.8%`) barely beat equal-weight (`+24.4%`), consistent with beta exposure rather than convincing stock-selection alpha.

## Key loop discovery: rankless factors dominated the crypto pool

Cross-sectional dispersion checks on the committed crypto pool showed:

| Factor | Formula summary | Weight | Dispersion fraction | Validation Sharpe |
|---:|---|---:|---:|---:|
| 0 | `ts_mean(ts_max(ts_min(ret1,5),60),5)` | 0.062 | 1.000 | -2.42 |
| 1 | `ts_max(sign(ts_min(ret5,20)),60)` | 0.051 | 0.428 | -1.22 |
| 2 | vol-structure correlation expression | 0.053 | 1.000 | +0.42 |
| 3 | `-ts_max(sign(ret20),60)` | 0.234 | 0.022 | +0.24 |
| 4 | `-ts_max(sign(ts_min(intraday,20)),60)` | 0.369 | 0.000 | 0.00 |
| 5 | `ts_max(sign(ts_min(overnight_spread,20)),60)` | 0.231 | 0.000 | 0.00 |

Factors 4 and 5 had no meaningful cross-sectional dispersion at all; factor 3 was almost always rankless. Yet they carried most of the pool weight. This invalidates much of the original pool’s apparent diversity and explains part of the train/holdout instability.

## Iterative purification test

I re-evaluated purified subsets through the same production cost model.

### Full committed pool

| Period | Raw return | Raw Sharpe | Vol-target return | Vol-target Sharpe |
|---|---:|---:|---:|---:|
| Train | +484.3% | 2.61 | +52.9% | 2.70 |
| Validation | -4.1% | -0.45 | -1.6% | -0.40 |
| Buffer | -15.8% | -0.51 | -1.1% | -0.10 |
| Holdout | +29.2% | 1.30 | +14.2% | 1.65 |

### Real cross-sectional factors `[0,2]`

| Period | Raw return | Raw Sharpe | Vol-target return | Vol-target Sharpe |
|---|---:|---:|---:|---:|
| Train | +303.0% | 2.05 | +38.4% | 2.08 |
| Validation | -1.5% | -0.15 | -3.6% | -0.91 |
| Buffer | -16.8% | -0.53 | -4.9% | -0.44 |
| Holdout | +30.6% | 1.38 | +14.0% | 1.67 |

### Factor `2` alone

| Period | Raw return | Raw Sharpe | Vol-target return | Vol-target Sharpe |
|---|---:|---:|---:|---:|
| Train | +103.0% | 1.19 | +16.5% | 1.12 |
| Validation | +13.2% | 1.23 | +5.1% | 1.18 |
| Buffer | -2.3% | -0.07 | +1.1% | +0.09 |
| Holdout | +6.8% | 0.34 | +5.8% | 0.72 |

This is the only mildly interesting purified candidate, but it is still not strong enough:

- Holdout raw Sharpe drops to `0.34`.
- At 2x transaction costs, holdout becomes `-7.5%` raw with Sharpe `-0.40`.
- At 2x costs and 10% borrow, validation is only `+2.3%` with Sharpe `0.22`.
- At 3x costs, all periods deteriorate sharply.

Most importantly, factor 2’s holdout stream is strongly defensive/crash-like:

- Correlation to market: `-0.453`
- Beta: about `-0.110`
- Log-return contribution in market-up bars: `-1.577`
- Log-return contribution in market-down bars: `+1.643`
- Worst market decile contribution: `+0.742`
- Best market decile contribution: `-0.784`

That is potentially useful as a hedge sleeve, but it is not evidence of broad market-beating super intelligence.

## Iteration 2: fresh hardened alpha search still fails validation

After the rankless-factor and borrow-cost fixes, I re-ran full crypto alpha discovery strictly on the Stage-1 prefix (`48` population x `16` generations, `127s`). The new pool is now genuinely cross-sectional — every selected factor has dispersion fraction `1.0` — but validation got worse, not better:

- Train IC `+0.0186`, train net Sharpe `+2.71`, train return `+358.6%`
- Validation IC `-0.0027`, validation net Sharpe `-3.26`, validation return `-25.8%`
- `validation_passed = false`

Production-smoothed evaluation confirms the failure is not merely a smoothing artifact:

| Period | Net return | Net Sharpe | Turnover |
|---|---:|---:|---:|
| Train | +563.1% | 3.44 | 0.051 |
| Validation | -22.4% | -2.73 | 0.052 |
| Buffer | -17.4% | -0.60 | 0.052 |
| Holdout | -7.4% | -0.42 | 0.051 |

Even at zero cost, validation is `-10.3%` with Sharpe `-1.17`, so transaction costs are not the root cause. The signal itself does not generalize into the validation regime. Longer smoothing/no-trade bands reduce cost drag but validation remains negative across every tested configuration. This is a strong negative result: the evolved short-horizon microstructure/volatility factors are regime-overfit.

This iteration exposed one additional alignment defect: alpha search was scoring raw unsmoothed signals while production traded EMA-smoothed composite weights. PR #6 now aligns search fitness with production smoothing, and a second fresh search is running with that correction.

## Iteration 3: purification is necessary, but the best old factor is fragile

The old crypto pool can now be interpreted cleanly: only factor 2 had both positive validation IC and positive validation net Sharpe, but its economics are not robust under simplification. The exact discovered expression is:

```text
ts_max(ts_corr(ts_zscore(vol_ratio, 10), div(hl_range, parkinson_vol), 20), 60)
```

The term `div(hl_range, parkinson_vol)` is almost constant economically (median `1.665`, cross-sectional stddev only `0.0074`) and is strongly correlated (`-0.75`) with `close_pos`; much of the expression is therefore an indirect, nonlinear proxy for close location within the bar. When I replaced it with the simpler and more interpretable close-position correlation, performance collapsed or flipped across train/validation/holdout. Removing the outer `ts_max(..., 60)` also destroyed the result.

That fragility is evidence against a stable causal market mechanism. It means even the best-looking old factor should be treated as a hypothesis, not a validated alpha. The strong single-factor metrics are therefore not sufficient for paper capital.

This loop has also contaminated the existing final holdout: repeated parameter evaluation means it can no longer be treated as untouched. The next clean evidence must come from forward paper trading after freezing the research configuration.

## Iteration 4: aligned discovery improves validation but fails the intervening regime

After fixing discovery/deployment ordering and validation-aware pool construction, a fresh search (`529` candidates, `137` validation-screened, `152s`) produced the first internally passing pool:

- Train IC `+0.0296`, train net Sharpe `+0.73`, train return `+69.2%`
- Validation IC `+0.0320`, validation net Sharpe `+1.18`, validation return `+13.6%`
- Dominant interpretable factor: `-ts_min(cs_rank(gk_vol), 60)` — persistent low-volatility long / high-volatility short, about `43%` pool weight
- Second major factor: `ts_min(sign(idio_ret20), 60)` — persistent idiosyncratic-return continuation, about `34%` pool weight

But production-style evaluation exposes the decisive problem:

| Period | Dates | Net return | Net Sharpe |
|---|---|---:|---:|
| Train | Oct 2020-Jan 2023 | +90.6% | 0.88 |
| Validation | Jan-Sep 2023 | +15.1% | 1.25 |
| Buffer | Oct 2023-Aug 2025 | **-48.3%** | **-1.39** |
| Holdout | Aug 2025-Dec 2026 | -2.3% | -0.09 |

The validation success is therefore regime-specific, not durable edge. The buffer includes a strong crypto bull regime in which persistent low-volatility/long-idio-momentum positioning is severely penalized. Even at zero trading cost the buffer is `-40.9%`, so execution cost is not the cause.

This is the most important negative result so far: passing one contiguous validation window is insufficient for nonstationary crypto markets. Validation itself must be regime-stratified and/or walk-forward, and the final decision must depend on forward paper evidence rather than a single lucky validation regime.

## Iteration 5: true walk-forward discovery fails decisively

I implemented `scripts/walkforward_alpha.py`, which re-runs alpha discovery only on causal prefixes and evaluates each frozen pool on the next unseen market segment. Across four consecutive regimes — the 2022 FTX bear market, two 2023 transition periods, and the 2024 bull expansion — the result was unambiguous:

| Fold | Test window | OOS net return | OOS Sharpe | Inner validation |
|---|---|---:|---:|---|
| 0 | Aug 2022-Jan 2023 | -2.7% | -0.33 | passed |
| 1 | Jan-Jul 2023 | -15.5% | -2.72 | passed |
| 2 | Jul-Dec 2023 | -15.0% | -2.43 | passed |
| 3 | Dec 2023-Jun 2024 | -17.7% | -2.48 | passed |
| **Concatenated** | Aug 2022-Jun 2024 | **-42.4%** | **-1.91** | **0/4 positive** |

Every fold passed the old contiguous validation gate and then failed out-of-sample. This is direct evidence that the previous validation design was not merely weak — it was actively selecting regime-fit noise.

Two further diagnoses matter:

1. The economically significant validation Sharpe was not statistically significant. The apparently good validation net Sharpe `1.18` over only ~0.74 years has an approximate Sharpe t-statistic of just `1.02`. A hard inner-validation t-statistic of 2 is statistically impossible for most realistic edges over such a short window, so PR #6 now treats validation as a consistency screen and reserves statistical significance for the concatenated walk-forward/out-of-sample process test.
2. The low-volatility composite carried persistent negative market beta (about `-0.22`), explaining much of its bull-market loss. Beta-neutralizing the signal reduces the buffer loss gross of costs, but net performance remains negative; beta exposure is a defect, not a sufficient explanation or cure.

## Iteration 6: statistical consistency still does not produce forward edge

The strict t-statistic-gated search produced **zero survivors**: out of `529` candidates, `460` reached validation screening and none passed both IC and Sharpe significance. That is an important power result, not proof that no edge exists: a nine-month 4h validation window requires an implausibly high annualized Sharpe (roughly `2.3`) to reach t=2.

Relaxing inner validation to a positive-consistency screen while adding cost-positive train gates produced exactly one factor:

```text
ts_max(ts_decay(ts_min(ret1, 5), 20), 60)
```

Its internal metrics looked acceptable:

- Train IC `+0.0312`, train net Sharpe `+0.74`, train return `+91.1%`
- Validation IC `+0.0287`, validation net Sharpe `+1.51`, validation return `+21.7%`

But the same frozen factor failed immediately afterward and across the long post-July-2024 forward sample:

| Test | Window | Net return | Net Sharpe |
|---|---|---:|---:|
| Buffer | Sep 2023-Jun 2024 | -29.8% | -2.13 |
| Forward H2 | Jul-Dec 2024 | -19.9% | -1.91 |
| Forward full | Jul 2024-Dec 2026 | -16.1% | -0.35 |
| Later subset | Jan 2025-Dec 2026 | +4.2% | +0.11 |

This is now the third independent confirmation of the same failure mode: a factor can pass contiguous train/validation economics and still be regime-fit noise. The post-July-2024 sample has now been inspected, so it is no longer untouched confirmation data. Future evidence must be genuinely forward from the next frozen configuration.

The factor also had negative train stability (`-0.49`), meaning one half of training was net-negative. PR #6 now rejects such candidates before validation. A final-prefix search through June 2024 is running under that stricter stability gate.

## Iteration 7: stability-gated discovery finds no promotable alpha

Re-running discovery through the final pre-forward prefix (data through June 2024) under the new train-stability gate produced an empty pool:

- Candidates evaluated: `520`
- Candidates reaching validation screening: only `6`
- Validation survivors: `0`
- `validation_passed = false`

This is a strong negative result. Once a candidate must (a) have positive cost-adjusted training economics, (b) be positive in both halves of training, (c) have real cross-sectional dispersion, and (d) remain positive in validation, the current symbolic 4h crypto search space produces no promotable factor. The correct interpretation is not “the gate is too strict”; it is that the previously surviving factors were regime fragments whose positive halves happened to line up with validation.

I also tested simple causal regime-filter baselines using only information available at each decision bar. They do not solve the problem:

| Rule | 2021 | 2022 | 2023 | 2024 | 2025-2026 |
|---|---:|---:|---:|---:|---:|
| 60-bar trend -> market beta, else cash | +632% | -27% | +37% | +52% | **-69%** |
| 60-bar trend -> long alpha, else cash | +855% | -25% | +35% | +49% | **-59%** |
| 60-bar trend -> long alpha, else hedge | +563% | -8% | -1% | +12% | **-75%** |
| 20-bar trend -> market beta, else cash | +134% | -22% | -10% | +42% | **-84%** |

These are not promotable either: the apparently huge bull-market returns are inseparable from catastrophic later drawdowns, and simple trend filtering reacts too late in the 2025-2026 regime. This closes another easy hypothesis. The next genuine research direction must be either (1) a properly validated regime-conditional meta-model, or (2) a richer point-in-time alpha dataset; more repetitions of the same unconditional symbolic search are unlikely to help.

## Structural data limitation now confirmed as solvable but still unimplemented

Binance's trading API is region-blocked from this environment (`HTTP 451`), but the public Binance Vision archive is reachable and contains completed spot klines, including collapsed symbols such as `LUNAUSDT` and `FTTUSDT`. PR #6 therefore adds an archive fallback for cache updating, including normalization of the archive's newer microsecond timestamps.

That does **not** solve the research-universe problem. The current rectangular `EquityUniverse` still cannot represent assets entering or leaving the tradable set, so the loader drops young/delisted symbols using information observed over the full sample. A valid crypto study requires a point-in-time mask with:

1. entry at listing plus warmup;
2. exit/forced liquidation at delisting or migration;
3. NaN-aware cross-sectional ranking that excludes inactive assets;
4. borrow/perpetual availability for short positions;
5. funding rates, liquidation constraints, and depth/spread execution costs.

This is a major architecture migration, not a patch. Until it exists, every crypto result — positive or negative — remains affected by survivorship and instrument-mismatch bias.

## Correctness fixes implemented in PR #6

### 1. Causal next-open execution state

Before the fix, next-open observations exposed holdings drifted using the full future open-to-open move, including overnight information not yet knowable at the next close.

Now:

- hidden execution-time holdings are still used for realistic turnover accounting;
- public observations and risk sizing use only close-visible intraday drift;
- regression tests prove that changing future overnight returns changes reward but not the next observation.

### 2. Markov meta-portfolio state

The meta state now includes holdings in addition to the current stance. Without holdings, identical observations mapped to different transition/reward distributions because turnover and exposure depended on hidden portfolio state.

### 3. Reward/value unit consistency

MCTS previously mixed differently scaled reward and value quantities. Rewards and values now share one fixed scale and are decoded back into raw environment units consistently.

### 4. Canonical scalar-transform support

Added optional MuZero-style invertible scalar squash so large tails are compressed rather than immediately hard-clipped. After review, the shipped configs were adjusted to `train_reward_scale: 10` and `model_support: 100`, preserving distinct 5% and 10% outcomes while retaining sub-1% interior resolution.

### 5. Stochastic MuZero chance model improvements

- Chance encoder now excludes the complete endogenous account block, not just one scalar.
- Added the VQ-VAE-style commitment loss with `train_chance_commitment_w`.
- Windowed observations already encode observation history, so the encoder input is conceptually closer to the paper’s future-observation encoder than before.

### 6. Alpha-search validation hardening

- Cross-sectionally rankless expressions are rejected during pool construction.
- Alpha-search economics now include short-borrow cost.
- Validation failure is explicitly surfaced.
- DSR trial counts now include alpha-search evaluations plus downstream model/baseline trials.

### 7. Crypto paper tracker hardening

- Decisions carry explicit symbols.
- Replay maps decisions by durable timestamp rather than unstable bar index.
- Symbol-aware experiments pin their original universe; changing universes should start a new experiment/out-dir.
- Stale caches cannot backdate new paper decisions.
- Validation status is embedded in every new decision and in status output.
- Cache-only operation is supported for reproducible research.

### 8. Signal dashboard compatibility

The signal dashboard now constructs the full post-v2 Markov observation including the holdings block. It uses the current stance’s causal target book as the reproducible proxy when true brokerage holdings are unknown.

## Current paper-trading signal

A cache-only research paper cycle produced the following latest signal for the **unvalidated** crypto pool at `2026-12-14 04:00:00`:

- Largest longs: TRX `+14.5%`, DOGE `+13.4%`, UNI `+4.9%`, ATOM `+4.9%`
- Largest shorts: XLM `-11.8%`, LINK `-8.3%`, SOL `-7.0%`, BTC `-5.4%`

A copied decision-log replay currently tracks 5 bars with equity `0.99727` (`-0.27%`) versus BTC `-0.72%` over the same short window. This is far too little time to mean anything statistically.

This must not be interpreted as a production recommendation. The tracker itself now labels it:

> alpha pool failed validation; paper record is research evidence, not a tradable signal


## Iteration 8 — causal contextual meta-model baseline: implemented and rejected

A fast contextual ridge meta-policy was implemented as a cheap test of the Level-2 thesis before expensive MuZero retraining. Its contexts combine causal market/cross-sectional/sleeve features, current stance, and current holdings. Its labels are exact counterfactual rewards of committing to each discrete stance, including turnover, slippage, and borrow costs.

Key result: the model does **not** learn a stable forward edge.

| Variant | Concatenated OOS return | OOS Sharpe | Positive folds | DSR | Verdict |
|---|---:|---:|---:|---:|---|
| 1-bar horizon, epsilon-mix behavior 0.2 | -15.12% | -0.09 | 50% | 0.434 | reject |
| 1-bar horizon, fully random behavior | -71.36% | -0.67 | 25% | 0.035 | reject |
| 6-bar fixed-action horizon | -73.52% | -0.69 | 25% | 0.015 | reject |

The failure mechanism is important. One fold had in-sample greedy performance of +5440% / Sharpe 2.62 while its true forward Sharpe was only +0.04. That is exactly the offline-contextual-bandit distribution-shift problem: behavior-state coverage and in-sample greedy maximization do not imply deployable edge. Causal features also weakened sign-stability: local IC/AUC occasionally looked useful in 2023-2024 and deteriorated later.

This does not falsify all possible meta-models, but it does falsify the cheap linear/ridge regime-control hypothesis under honest costs.

## Iteration 9 — point-in-time crypto foundation: necessary, and it makes rejection stronger

The first point-in-time crypto infrastructure is now implemented on the active branch:

- `(T,N)` active masks on `EquityUniverse`;
- sparse Binance archive/cache support for symbols with real suspensions or missing archive intervals;
- inclusion of historically important dead/migrated/suspended markets (`LUNAUSDT`, `FTTUSDT`, plus already tracked `EOSUSDT`/`MATICUSDT` endpoints);
- long internal data holes treated as untradable rather than silently filled;
- inverse-volatility/beta baseline stance books masked to active assets;
- market regime, dispersion, breadth, correlation, Parkinson, overnight, and Amihud meta-features masked to the active tradable set.

A masked 22-asset walk-forward meta-policy test was materially worse, not better:

| Universe | OOS return | OOS Sharpe | Beta Sharpe | Positive folds | Max DD | DSR | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| static-style 20 assets with PIT masks where available | -81.23% | -0.80 | -0.12 | 12% | 86.1% | 0.062 | reject |
| full 22 assets incl. LUNA/FTT, pre-fix | -88.39% | -0.99 | -0.24 | 38% | 90.4% | 0.028 | reject |
| full 22 assets incl. LUNA/FTT, after causal suspension/migration fixes | -85.27% | -0.91 | -0.24 | 38% | 87.6% | 0.040 | reject |

This is strong evidence against the current regime-conditional meta-policy. Caveat: the environment still treats target-zero inactive positions too optimistically during suspension/relisting episodes, so a positive result would not yet be trustworthy. But the observed result is deeply negative even with that optimistic bias.

## Updated research interpretation

The evidence now rules out several easy paths:

1. unconditional symbolic crypto alpha under strict validation;
2. simple causal trend filters;
3. linear contextual regime switching over coarse beta/hedge/low-volatility stances;
4. survivorship correction as a hidden rescue for the failed meta-policy.

The remaining credible path is narrower and more scientific: use the point-in-time foundation to build better cross-sectional data (funding, borrow, depth, delisting events), then evaluate nonlinear/meta-learned policies only inside nested walk-forward validation. Forward paper trading can proceed only as a falsification instrument, not as evidence that a tradeable edge already exists.


## Iteration 10 — nonlinear meta-policy and ML alpha: both rejected so far

Two more expressive hypotheses were tested without weakening causality:

1. **Nonlinear contextual meta-policy**: shallow histogram gradient boosting over the same causal state/action-value dataset. On the corrected full 22-asset point-in-time universe it produced `-88.63%` concatenated OOS, Sharpe `-1.10`, **0% positive folds**, DSR `0.018`. Nonlinearity did not rescue regime switching; it increased instability.
2. **Point-in-time ML cross-sectional alpha baseline**: shallow gradient boosting over masked asset-level alpha terminals plus market context, trained only inside each walk-forward training window. After review corrections, the full 8-fold test with a slow 24-bar signal EMA produced `-72.74%` concatenated net OOS, Sharpe `-0.52`, max drawdown `88.0%`, `38%` positive folds, DSR `0.093`. Gross results were positive in the first three folds but then turned negative in later regimes, exactly the nonstationarity failure mode seen elsewhere. Turnover was already low, yet costs still separated gross from net. Faster smoke signals were worse: unsmoothed net `-34.14%` in one early fold with turnover `1.211`; 6-bar smoothing net `-20.55%` with turnover `0.707`.

These are not exhaustive proofs that no nonlinear/ML alpha can exist. They are strong negative evidence against the shallow, causal, low-compute versions tested here. The ML baseline occasionally has positive gross regime-specific performance, but it is unstable and not economically promotable. Any future positive result must first show persistent positive gross forward performance, then survive turnover, funding/borrow/depth, delisting handling, and nested multiple-testing gates.

## Operational paper-trading milestone

A clean prospective point-in-time paper experiment has now started in `artifacts/meta_paper_pit` (local, gitignored). The first official decision was written at `2026-12-14T12:06:54Z` for bar open `2026-12-14 08:00:00`, within the strict 30-minute post-close freshness window. The model chose **CASH**; all weights are zero. Because historical validation rejects the policy, this is explicitly a falsification experiment, not evidence of edge.

A key operational blocker was fixed to make this possible: the normal Binance trading API is region-blocked, and the static Binance Vision archive only updates completed historical days/months. The loader now falls back to the public `data-api.binance.vision` market-data mirror, using direct access for that mirror even when a SOCKS proxy is configured for the trading API. Without that fix, fresh 4h paper decisions were impossible.

## Iteration 11 — slower ML labels: economically interesting, still not validated

A horizon-aligned series of ML-alpha variants isolated turnover as a first-order problem. All are full 22-asset point-in-time walk-forward tests with strict causal training boundaries:

| Variant | Net OOS | Sharpe | Positive net folds | Compounded gross | DSR | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| h1 label, span 6, rebalance 1 | -72.74% | -0.52 | 38% | +54.8% | 0.093 | costs dominate fast signal |
| h6 label, span 24, rebalance 1 | -43.50% | -0.33 | 38% | +110.1% | 0.271 | better, still negative net |
| h6 label, span 24, rebalance every 6 | -29.96% | -0.31 | 25% | +84.6% | 0.274 | delayed execution loses alpha |
| h6, rebalance 6, top/bottom 25% | -36.11% | -0.48 | 25% | +100.4% | 0.025 | discrete membership churn remains costly |
| h24, span 72, rebalance 12, top/bottom 25% | **+4.14%** | +0.05 | 50% | +67.7% | 0.135 | weak positive, not statistically/economically valid |
| same plus rank hysteresis exit 40% | -5.92% | -0.07 | 50% | +30.5% | 0.075 | lower turnover but destroys too much alpha |

Important corrections during this loop:

- multi-bar labels now purge at least one full label horizon at every train/test boundary;
- validation can write per-fold compressed weight diagnostics;
- regression beta against the causal equal-weight universe is reported per fold (generally small in the h24 test, so the weak positive was not simply market beta);
- the prospective replay engine now correctly holds drifted positions between scheduled rebalances instead of silently rebalancing back every bar.

The weak positive h24 result is **not** an edge claim. It fails DSR (`0.135`), has only 50% positive folds, is regime-concentrated, and remains economically incomplete.

### Universe sensitivity falsifies the weak positive

A diagnostic attribution showed the largest gross contributions came from `FTTUSDT` and `LUNAUSDT`, with additional event exposure in `MATICUSDT`/`EOSUSDT`. Some of that is potentially legitimate crash-continuation alpha, but it is exactly where borrow availability, liquidation, depth, and migration/delisting execution are least realistic.

Excluding the four dead/migrated event symbols (`LUNA`, `FTT`, `MATIC`, `EOS`) changed the same h24 configuration from `+4.14%` to **`-31.95%` net OOS** (Sharpe `-0.45`, DSR `0.016`, 38% positive folds). Therefore the only nonnegative full-universe result so far depends on crisis/event symbols whose trading frictions are not yet represented. This is strong evidence **against** treating the ML baseline as implementable alpha.

## Iteration 12 — archived funding rates erase the remaining weak positive

The first futures-execution ingredient is now implemented: public Binance USD-M funding-rate archives are cached for all 22 point-in-time symbols, aligned to exact 4h close timestamps despite sub-second exchange timestamp jitter, and included with the economically correct sign (positive funding is paid by longs and received by shorts).

The best weakly positive h24 configuration changes as follows when funding is included:

| Variant | Net OOS | Sharpe | Positive folds | DSR | Verdict |
|---|---:|---:|---:|---:|---|
| price-only cost model | +4.14% | +0.05 | 50% | 0.135 | already rejected |
| plus archived futures funding | **-5.63%** | **-0.07** | 50% | 0.076 | rejected more strongly |

Funding is therefore not a small detail: it removes about ten percentage points of already-weak concatenated performance. This validation is still incomplete because it uses spot rather than futures klines, lacks futures listing/delisting masks, and the public monthly funding archive ends at the last completed month. Nevertheless, the direction of the evidence is clear: the ML baseline cannot be promoted while any of these execution gaps remain.

## Iteration 13 — true futures klines plus funding: decisive rejection

The execution-realism migration advanced from funding-only economics to point-in-time USD-M futures price universes. Public Binance futures kline archives are now cached for the same 22 symbols. A critical data-quality defect was found and fixed: some archives continue flat **zero-volume placeholder bars** after effective trading death (especially FTT), so observed rows alone cannot define tradability. Zero-volume bars are now conservatively inactive.

Funding coverage is also bounded honestly: because monthly public funding archives end at the last completed month, validation is truncated at the last covered funding close (`2026-11-30 12:00:00`) instead of silently assuming zero funding afterward. Cached funding series have no large internal gaps.

Corrected futures-plus-funding walk-forward results for the frozen h24/span72/rebalance12/top-bottom25% ML configuration:

| Universe | Net OOS | Sharpe | Positive net folds | Compounded gross | DSR | Verdict |
|---|---:|---:|---:|---:|---:|---|
| full 22 futures point-in-time symbols, corrected financing | **-17.40%** | **-0.24** | 25% | +42.1% | 0.017 | decisively rejected |
| same plus lagged funding-history ML features | **-36.06%** | **-0.60** | 25% | +2.4% | 0.002 | decisively rejected |

This closes the loop from the earlier spot-only weak positive: once futures prices, listing/delisting/zero-volume activity, funding, strict purge, scheduled execution, turnover costs, and crisis-symbol sensitivity are all represented, the ML baseline is not implementable alpha. The remaining positive gross performance is regime-dependent and insufficient to overcome realistic frictions.

## Iteration 14 — mechanical funding carry: first realistic nonnegative research result, still not validated

The funding data were then tested as a simple economic mechanism rather than only as a cost or ML feature: long relatively low/negative-funding contracts, short relatively high-funding contracts, using lagged three-day realized funding sums, rank hysteresis, dollar-neutral sizing, and slow scheduled rebalancing. This is a causal rule with no fitted ML parameters.

The reproducible validator is `scripts/validate_funding_carry.py`. Under the full 15bps per-turnover cost model, strict futures/funding coverage truncation, point-in-time zero-volume masks, and the same non-overlapping walk-forward windows:

| Universe | Net OOS | CAGR | Sharpe | Positive folds | Max DD | Beta | DSR(20) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| full 22 futures symbols | +11.70% | +3.08% | +0.146 | 62.5% | 45.2% | -0.032 | 0.052 | promising but rejected |
| 18 liquid/existing symbols | **+30.53%** | **+7.58%** | **+0.360** | 50.0% | 28.5% | -0.043 | 0.113 | promising but not statistically valid |

Decomposition for the liquid universe is economically interpretable: price-only costless return `+34.4%`, funding-inclusive costless return `+67.0%`, and trading-cost drag of roughly 36 percentage points leaves `+30.5%` net. Thus both funding harvest and price/positioning alpha contribute, while turnover remains a first-order enemy.

This is the first nonnegative result under realistic futures funding economics. It is still **not** an edge claim:

- only half the liquid-universe folds are positive;
- DSR is far below institutional significance after multiple-testing adjustment;
- nearby parameter choices often flip sign: in a 27-combination liquid-universe robustness grid only 6 were positive and the median net result was `-19.1%`, with slower 60-bar rebalancing consistently harmful;
- early and late regimes remain negative even when middle regimes are strongly positive;
- depth, queue fills, liquidation gaps, margin constraints, and borrow-like contract availability are still missing;
- live funding data for Binance are inaccessible from this environment. OKX public funding endpoints are reachable, so cross-exchange forward research is possible, but that is not yet validation of Binance execution.

The correct interpretation is narrower but important: funding/positioning is the first causal information stream showing economically coherent nonnegative net evidence after realistic costs. It merits forward falsification and execution modeling, not capital.


## Iteration 15 — liquid-universe ML remains negative; forward funding-carry falsification starts

The corrected futures+funding supervised baseline was also rerun on the 18 liquid/existing symbols. It was less catastrophic than the full crisis-symbol universe but still not valid:

| Universe/config | Net OOS | Sharpe | Positive folds | Max DD | DSR | Verdict |
|---|---:|---:|---:|---:|---:|---|
| liquid18 futures+funding supervised ML | **-6.20%** | **-0.074** | 50% | 49.0% | 0.035 | rejected |

Equal-weight beta over the same window lost `-25.36%`, so the model mitigated beta somewhat, but absolute net performance remained negative. Risk reduction relative to a falling market is not evidence of deployable alpha.

Because Binance live futures funding endpoints are region-blocked while OKX public endpoints are reachable, a new **cross-exchange forward falsification tracker** was implemented in `scripts/funding_carry_paper.py` using only public OKX USDT perpetual-swap data. It freezes the liquid18 funding-carry configuration (`entry 25%`, `exit 45%`, 3-day lagged funding sum, rebalance every 48 bars), records immutable post-close decisions, and evaluates price + funding + transaction costs with zero equity-style borrow. It explicitly starts flat at the first prospective decision instead of reconstructing fictional pre-start hysteresis positions.

This tracker is **not** evidence of edge and not Binance execution validation. It is a prospective falsification instrument for the one hypothesis that survived realistic historical cost accounting with nonnegative but weak evidence. The first position-bearing decision is expected only at the next fresh 4h close after startup.


## Iteration 16 — funding carry is primarily an execution problem, not free yield

A decomposition correction makes the funding result sharper and less encouraging. The earlier `funding_only` label actually represented costless price-plus-funding performance, not isolated funding cash. After correcting it:

- isolated funding cash is positive in **all 8 liquid18 folds** (about `+1.5%` to `+4.1%` per fold), so trailing funding selection does harvest persistent funding/basis imbalance;
- however that cash yield is small relative to turnover cost. At the frozen 48-bar rebalance and 15bps total cost, isolated funding cash after cost is negative overall (`-2.63%` summed across folds);
- therefore the earlier `+30.5%` total net result was not proof of reliable funding yield. Much of it came from unstable price/reversal movement rather than the funding transfer itself.

Cost sensitivity of isolated funding cash on liquid18:

| Rebalance | Cost | Total net result incl. price | Gross funding cash | Funding cash after cost | Positive funding-cash folds |
|---:|---:|---:|---:|---:|---:|
| 48 bars | 5bps | +53.81% | +22.26% | **+13.88%** | 8/8 |
| 48 bars | 10bps | +41.70% | +22.26% | **+5.58%** | 6/8 |
| 48 bars | 15bps | +30.54% | +22.26% | **-2.63%** | 3/8 |
| 60 bars | 5bps | -17.52% | +23.00% | **+16.09%** | 8/8 |
| 60 bars | 10bps | -22.91% | +23.00% | **+9.23%** | 6/8 |
| 60 bars | 15bps | -27.95% | +23.00% | **+2.42%** | 4/8 |

This is the central execution-economic finding: funding carry can be viable only if implementation cost is reliably below roughly 10-15bps per unit turnover, and slower rebalancing trades away the price component while improving cash-yield economics. It does **not** prove viability, because passive execution introduces queue/adverse-selection risk.

Simple scientific controls further weaken a naive funding-alpha interpretation on liquid18:

| Signal | Net OOS | Sharpe | Positive folds | DSR | Interpretation |
|---|---:|---:|---:|---:|---|
| raw funding carry | +30.54% | +0.360 | 50% | 0.113 | best but parameter-sensitive |
| 3-day reversal control | +8.58% | +0.089 | 62.5% | 0.042 | unstable reversal component |
| 3-day momentum control | **-67.49%** | **-1.277** | 25% | 0.000 | strong evidence against momentum sign |
| funding residualized vs 3-day reversal | +7.65% | +0.099 | 50% | 0.044 | much of raw result was reversal covariation |

The positive isolated funding cash remains economically interesting, but the price alpha is not independently validated. This shifts the next bottleneck from prediction to execution realism.


Post-merge review found and fixed six correctness issues in this execution/attribution layer on the follow-up branch for PR #9: funding-only attribution now retains real settlement-time drift, paper impact estimates use drifted rather than prior-target holdings, trailing-return warmup excludes the zeroed post-inactivity bar, timezone-aware OKX download starts work, multi-level book averages are quantity-weighted, and partial displayed fills are weighted by executed rather than requested size. These fixes strengthen the same conclusion rather than changing it.

Cross-exchange evidence also now quantifies how informative OKX forward data can be. OKX only exposes roughly three months of realized funding history through its public API, but over the overlapping 2026-09-10..2026-11-30 period with Binance archives:

- mean per-symbol funding correlation: `0.635`; median `0.647`;
- pooled correlation: `0.752` across 2,232 matched events;
- mean cross-sectional Pearson correlation: `0.653`; Spearman `0.549`;
- top/bottom quartile membership overlap: about `50%`/`58%` versus `25%` random chance.

Thus OKX is a meaningful but imperfect cross-exchange falsification instrument. It cannot validate Binance-specific execution.

Finally, live public OKX order-book snapshots already show why execution cannot be hand-waved. For an indicative $100k paper portfolio with $12.5k per leg in the current frozen composition, displayed-depth crossing impact alone was about **9bps per unit turnover** before fees, with large cross-asset dispersion (NEO approximately 38bps, ATOM 15bps in that snapshot). The forward paper tracker now records these book-impact estimates at each decision. This does not include exchange fees, latency, queue position, or adverse selection.


## Iteration 17 — cross-sectional regression: funding has the right sign, but only episodically

An ad hoc point-in-time cross-sectional regression was run on liquid18 futures data to separate price prediction from portfolio implementation. For each bar, forward residual returns were regressed across assets on lagged three-day funding level and trailing three-day return. Because overlapping forward returns make naive t-statistics invalid, the useful evidence is sign stability and regime dependence rather than the raw t-values.

At a 24-bar horizon (about four days):

- funding coefficient mean `-0.00172`, median `-0.00058`; negative sign is economically correct for shorting high-funding contracts, but coefficients are positive in about 48% of bars, so this is episodic rather than stable;
- trailing-return coefficient mean `+0.00114` but median `-0.00032`, confirming severe sign instability/skew rather than a clean momentum or reversal law;
- early-window funding coefficient mean `-0.00413`, middle `+0.00054`, late `-0.00157`: sign instability persists across regimes;
- contemporaneous funding/reversal cross-sectional correlation is low (`~0.032`), yet residualized portfolio rankings still changed materially. That indicates high sensitivity to small rank perturbations, not a robust independent alpha stream.

A regime split is economically interesting: when mean absolute three-day funding is in its highest tercile, the mean funding coefficient is more negative (`-0.00421` versus roughly `-0.0005` in the lower terciles) and the median is also negative. This supports a causal hypothesis worth testing prospectively: funding/positioning signals are more informative when funding stress is high. It does **not** validate a regime filter yet, because the split is overlapping, descriptive, and vulnerable to the same multiple-testing failure as every prior meta-model.

A quick stress-scaling sensitivity test scaled dollar-neutral exposure by `min(1, mean_abs_3d_funding / cap)`. At 15bps cost it improved risk-adjusted performance somewhat — unscaled Sharpe/DSR `0.360/0.090`; cap `0.001` gave `0.517/0.149`; cap `0.0015` gave `0.585/0.180` with five of eight positive folds — but total return did not consistently improve and isolated funding cash after cost remained negative. This is not validation: the caps themselves are extra trials, and scaling down exposure mainly shows that the harmful/helpful price component is regime-dependent. It does not solve the first-order execution-cost problem.


A more important execution-universe sensitivity test used a causal trailing 30-day median dollar-volume filter, shifted one bar before use. At a `$50m/day` threshold, isolated funding cash after 15bps cost became slightly positive (`+1.1%` summed across folds versus `-2.6%` unfiltered), but total return collapsed from `+30.5%` to `-2.4%`. In other words, much of the attractive price component in the liquid18 result came from the least liquid tail names rather than from a robust large-liquid-contract effect. This is another rejection of the current carry implementation, not a promotion: volume is only a proxy for depth/spread, the threshold is an additional trial, and turnover remained nearly unchanged.


Cost sensitivity after the same liquidity filter shows how thin the margin is: at 5bps total cost the summed net funding cash is about `+18.0%`, at 10bps `+9.5%`, and at 15bps only `+1.1%`; total-return Sharpe remains weak even at 5bps (`0.183`). The first live OKX depth estimate for the frozen portfolio is already about `11.3bps` of market impact **before fees**, so the historically required low-cost regime is not available for that portfolio at `$100k` paper scale.


## Iteration 18 — conditional linear funding/reversal model also fails

A causal walk-forward linear interaction baseline was tested on liquid18 futures. Rolling training windows used lagged three-day funding and trailing three-day return, plus interactions with causal rolling-regime states for funding stress, market volatility, market trend, and cross-sectional dispersion. Labels were purged 24-bar forward residual returns; evaluation used the same hysteresis portfolio, 48-bar rebalance interval, futures funding, and 15bps cost assumptions as the mechanical carry test.

The result was negative both with and without interactions:

- funding+reversal linear baseline: `-53.2%` total, Sharpe `-0.962`, DSR `0.000`, four of eight positive folds;
- regime-interaction model: `-54.5%` total, Sharpe `-0.949`, DSR `0.000`, one of eight positive folds.

This is a useful rejection, not evidence that nonlinear ML is hopeless: the linear objective is misspecified relative to the quantile portfolio, future-continuity label masking remains conservative, and coefficients are heavily shrunk. Nevertheless, the easy "just condition funding on regime" hypothesis does not survive a causal walk-forward implementation. Combined with the liquidity sensitivity result, the current carry/positioning path remains unvalidated.

## Operational ML paper-trading milestone

A second prospective experiment, `artifacts/ml_paper_pit` (local, gitignored), has been created for the frozen research-only h24/span72/rebalance12/top-bottom25% configuration. Unlike the meta-policy experiment, this one can hold nonzero dollar-neutral positions. Its first real immutable decision is intentionally withheld until the next freshly closed 4h bar; a smoke run verified mechanics only. It is explicitly marked `validation_passed: false` and `research_only: true`.

PR #7 was merged by the repository owner. Further work continues on a separate branch/PR.

## Verification status

- Full test suite passes after the PR and review fixes (145 tests inferred from pytest progress output; exit code 0).
- Smoke test passes.
- Devin Review findings on the first PR revision were triaged and fixed.
- No UI-driven testing is relevant: this is backend/research code with no user-facing application surface.

## Remaining fundamental blockers

1. **Survivorship bias**: both static equity and crypto universes omit dead/delisted assets. This is not cosmetic; it can materially inflate long/short and defensive results.
2. **No valid trained RL artifact**: every old checkpoint predates the corrected scaling/state semantics and must be retrained.
3. **Alpha signal scarcity**: under train-stability, dispersion, cost, and validation gates, the current symbolic crypto search produces zero promotable factors.
4. **Pipeline-level overfitting control is incomplete**: stream-level CPCV does not re-run alpha discovery and RL training inside each fold.
5. **Regime dependence/nonstationarity**: the best crypto candidates and simple causal trend filters fail across subsequent regimes rather than forming stable all-weather alpha.
6. **Execution realism remains incomplete**: funding-rate archives and point-in-time futures price/listing masks are now present, but margin liquidation, borrow availability, market depth, exchange-specific constraints, latency/queue modeling, and real order execution integration are still missing.
7. **Compute constraints**: this VM is CPU-only; serious multi-seed retraining is slow.
8. **No live authorization**: `allow_live` remains false and no exchange credentials or live-risk mandate exist in the repo.

## Recommended next loop

The next iteration should be deliberately boring and validation-first:

1. Merge or iterate on PR #6 after CI/review settles.
2. Re-run alpha discovery from scratch with the rankless filter and borrow-cost economics.
3. Discard any pool that fails validation, even if the final holdout later looks good.
4. Retrain 3 seeds of the corrected Stochastic MuZero architecture; ideally use GPU.
5. Re-run the untouched holdout and corrected multiple-testing DSR.
6. Run pipeline-level nested validation, not just stream-level CPCV.
7. If and only if the gate passes, forward paper-trade untouched for at least 4-12 weeks.
8. Only after positive forward evidence, consider a tiny live pilot with explicit user authorization, hard notional caps, and independently implemented kill switches.

## Bottom line

The system improved materially in this loop: several leakage/scaling/accounting defects are fixed, paper history is safer, and invalid alpha diversity is now detected. But the honest scientific verdict is unchanged:

**No live trade is currently justified.**  
**The causal contextual meta-model, symbolic alpha path, and futures-corrected ML baseline are all rejected. Mechanical funding carry is the first economically coherent causal hypothesis, but the pure cash yield is execution-cost-bound and the historical price component is largely unstable reversal covariation.**  
Forward paper trading should continue only as a research-only falsification experiment; the credible path is execution/depth modeling plus forward evidence, not escalation to real capital. A public-OKX forward funding-carry tracker has now been added specifically to begin that falsification without claiming Binance execution validity.

## Forward data acquisition added — positioning and liquidity telemetry

Because historical validation cannot answer the execution questions, a local research-only OKX recorder now samples the liquid18 swap universe every five minutes into `artifacts/okx_liquidity_5m.jsonl`. Each row records best-bid/ask spread, approximate depth within ±10bps, next predicted funding rate, latest settled funding, open interest, account long/short ratio, and recent liquidation notional/count. This does not validate anything by itself; it creates the forward dataset needed to test execution-aware and positioning-aware hypotheses without hindsight.

The first sample already illustrates the execution problem: several mechanically selected carry legs have wide spreads or almost no visible ±10bps depth, while the most liquid contracts often have small cross-sectional funding differentials. Any serious carry implementation must therefore be liquidity-aware rather than a fixed-name quantile portfolio.

## First real forward close — 2026-12-14 12:00 bar / 16:00 UTC close

The frozen research-only funding-carry tracker wrote its first immutable prospective decision at `16:01:49 UTC`, inside the strict post-close freshness window. Target weights were long `ADA/ATOM/DOT/AAVE` and short `DOGE/TRX/NEO/UNI`, each `12.5%` of paper equity. The contemporaneous public-depth crossing estimate was `9.80bps` before fees; NEO alone was about `42.9bps` and ATOM about `14.7bps`. This is direct forward evidence that the frozen equal-weight portfolio is execution-cost-bound at `$100k` scale.

The ML tracker also wrote its first real post-close decision at `16:02:56 UTC` using the causal prefit model (`80,092` training rows). The meta-policy wrote a second real decision at `16:03:08 UTC` and switched from `CASH` to `DEFENSIVE_HEDGE`; this is still a rejected-model falsification experiment. These are paper-falsification records only; no validation gate has passed and no live order should be inferred.

## Iteration 19 — execution-cost and inverse-volatility sensitivity: still rejected

The frozen liquid18 carry configuration was re-run with the causal `$50m/day` trailing-volume filter at 15bps cost across rebalance intervals. Aggregating the eight non-overlapping walk-forward folds:

| Rebalance interval | Net summed return | Concatenated Sharpe | Positive folds | DSR | Mean turnover/bar |
|---|---:|---:|---:|---:|---:|
| 24 bars | -34.33% | -0.548 | 25% | 0.0016 | 0.0337 |
| 48 bars | -2.43% | -0.031 | 50% | 0.0249 | 0.0209 |
| 96 bars | -9.44% | -0.121 | 37.5% | 0.0165 | 0.0129 |
| 144 bars | -23.95% | -0.319 | 25% | 0.0060 | 0.0083 |

This kills the naive "just rebalance less often" rescue. Lower turnover does make isolated funding cash less negative or mildly positive, but the price component deteriorates enough that total performance remains negative. The 48-bar configuration is only the least bad point, not a validated optimum.

A second ad hoc causal test scaled each side's selected names inversely to trailing three-day volatility, while preserving the same liquidity mask, funding lag, side balance, maximum-weight cap, costs, and walk-forward folds. It superficially improved summed net returns at 48/96 bars (`+10.4%`/`+5.1%`), but concatenated risk-adjusted performance remained negligible or negative (Sharpe `+0.059`/`-0.004`, DSR `0.037`/`0.028`), and performance remained strongly parameter-sensitive across rebalance intervals. It is therefore another rejected implementation variant, not a promotion candidate. The main lesson is that funding-cash yield can be increased by concentration/weighting choices without creating reliable total alpha.

The forward positioning/liquidity recorder file is `artifacts/okx_metrics_5m.jsonl`. Review hardening added per-metric error preservation, slower default polling, explicit missing liquidation values, and settlement-state-aware funding fields; the restarted recorder is now writing the corrected schema. These infrastructure fixes improve data quality but do not change the negative validation verdict.

## Iteration 20 — historical positioning metrics: real new data, still no validated edge

A major missing data layer was found in Binance's public USD-M futures `metrics` daily archives: five-minute open interest, top-trader long/short ratios, all-account long/short ratio, and taker buy/sell volume ratio. Coverage exists for all liquid18 symbols back to at least 2022. A full local archive was downloaded for 2022-01-01 through 2026-11-30.

Timestamp semantics were treated as a causality risk rather than assumed. A public issue reports inconsistent archive labeling, so the taker ratio was independently reconstructed from Binance `aggTrades` for sample dates in 2024, June 2026, and November 2026. In those direct checks the archive row labeled `T` matched the flow window `[T-5min,T)` with correlation about `0.999`, while same-label forward-window alignment was near noise. The loader therefore treats labels as end-of-period observations, sorts occasionally unsorted archive rows, and aligns decisions only to observations at least five minutes before the 4h close.

Mechanical validation since 2022 on liquid18, with the causal `$50m/day` liquidity filter, futures funding in P&L, and 15bps cost:

| Signal | Net OOS | Sharpe | Positive folds | DSR | Verdict |
|---|---:|---:|---:|---:|---|
| crowding fade, rebalance 24 | +42.15% | +0.612 | 83.3% | 0.190 | interesting but not validated |
| crowding fade, rebalance 48 | +25.52% | +0.385 | 66.7% | 0.104 | parameter-sensitive reject |
| crowding fade, rebalance 96 | +8.46% | +0.127 | 50.0% | 0.046 | reject |
| taker-flow fade, rebalance 48 | -22.09% | -0.468 | 33.3% | 0.004 | reject |
| 3d open-interest change, rebalance 48 | -57.50% | -1.435 | 16.7% | 0.000 | strong reject |
| funding carry benchmark, rebalance 48 | +52.05% | +0.803 | 66.7% | 0.283 | best so far but regime-dependent, not validated |

The apparently stronger funding-carry benchmark is not a promotion: the same configuration over the longer 2020-start sample was approximately flat/negative, so the post-2022 result proves regime dependence as much as it proves carry compensation. It also remains below the multiple-testing hurdle. The crowding-fade result is more execution-friendly because turnover is only about one-third of the carry portfolio's, but it is still unstable across rebalance intervals and regimes.

A descriptive overlapping cross-sectional regression gives a useful mechanism check: the crowding-fade coefficient has positive mean/median (`+0.00119`/`+0.00128`) but is positive in only about 54% of bars; the carry signal's price coefficient is negative, confirming that carry's cash yield is offset by adverse price covariation; taker-fade has the wrong sign on average. These regressions are overlapping and descriptive, not validation.

ML did not rescue the signal. A purged walk-forward HistGradientBoosting model using technical, funding, and positioning features produced `-0.84%` net OOS, Sharpe `-0.02`, DSR `0.027`. Making labels funding-aware — subtracting forward long-side funding payments inside the label horizon — produced `-2.95%`, Sharpe `-0.05`, DSR `0.023`. Thus the new positioning data are genuinely useful research infrastructure, but neither mechanical crowding nor shallow nonlinear ML currently clears the evidence bar.

The session VM now has the NVIDIA T4 driver installed for this session and PyTorch CUDA verified (`2.14.1+cu130`). This removes a compute blocker for future neural experiments; it does not alter any validation result.

## Iteration 21 — positioning review hardening and first GPU neural test: improved, still rejected

Devin Review on the merged historical-positioning PR found four real validation bugs. They were fixed in follow-up PR #14: consolidated metrics caches with missing interior days are no longer trusted; overlapping validation folds are rejected; missing positioning data can no longer silently become cash performance; and open-interest change now uses base-asset quantity rather than quote-currency value. A fifth review round tightened coverage further to the exact scheduled rebalance bars consumed by the evaluator. PR #14 was merged.

The quote-value open-interest bug mattered conceptually but did not rescue the signal. Re-running the three-day open-interest-change mechanical strategy with base-asset `sum_open_interest` gives net `-51.06%`, Sharpe `-1.288`, positive folds `33.3%`, and DSR `0.0`; it remains a strong reject.

For crowding fade, the full-OOS market beta is about `-0.116`. A beta-adjusted diagnostic improves aggregate performance to `+43.68%`, Sharpe `+0.678`, and max drawdown `18.67%` versus raw `+42.15%`/`+0.612`/`24.87%`. This is **not** a tradable validation result because the beta hedge is estimated using the whole concatenated OOS sample, including future bars. It is only evidence that part of crowding-fade performance is not simple long-market beta; a causal expanding/rolling hedge must be tested before counting this as improvement.

The T4 GPU was used for a first nonlinear supervised test. A small torch MLP with train-only standardization, causal final-train-segment early stopping, funding-aware labels, technical+funding+positioning features, and the same purged walk-forward evaluation improved over HistGradientBoosting but stayed far below the evidence bar:

| Model / execution variant | Net OOS | Sharpe | Positive folds | DSR | Verdict |
|---|---:|---:|---:|---:|---|
| HGB, h24/span72/rb12 | -2.95% | -0.053 | 66.7% | 0.023 | reject |
| torch MLP, h24/span72/rb12 | +8.56% | +0.132 | 66.7% | 0.046 | improved but reject |
| torch MLP, h24/span144/rb48 | +5.29% | +0.080 | 66.7% | 0.039 | parameter-sensitive reject |

The nonlinear model's negative market beta persisted (fold betas roughly `-0.07` to `-0.23`). Turnover cost remains material: the rb12 variant has average turnover around `0.0197` gross per bar, approximately `16%` annual cost drag at 15bps before considering depth/queue constraints. The slower rb48 variant does not solve the problem. Thus the GPU removes a compute bottleneck, and nonlinear interactions add some signal, but there is still no validated edge.

## Iteration 22 — causal beta hedge and style neutralization: crowding is mostly style exposure, not independent alpha

The first causal train-beta hedge diagnostic is now complete. Unlike the earlier whole-OOS beta adjustment, each fold's hedge coefficient is estimated only on pre-purge training data. The initial implementation used a trailing 1000-bar hedge-estimation window; an expanding 4000-bar window is less responsive and gives weaker hedge effects. This is still a diagnostic rather than a tradable result because hedge turnover, margin, funding, liquidation, and execution depth are not modelled, and the result is sensitive to the hedge-estimation window.

| Universe / configuration | Raw Sharpe | Raw total | Train-beta-hedged Sharpe | Train-beta-hedged total | Interpretation |
|---|---:|---:|---:|---:|---|
| liquid18, 20m liquidity, lag1440/rb24 | +1.125 | +86.23% | +0.956 | +62.62% | negative beta explains some, not all, raw performance |
| full22, 20m liquidity, lag1440/rb24 | +0.758 | +50.52% | +0.587 with rolling 1000-bar beta; +0.741 with expanding 4000-bar beta | +33.18% rolling / +43.23% expanding | weaker once the broader universe is used and hedge-window sensitive |

Train betas were consistently negative (roughly `-0.10` to `-0.26`), matching test betas. Thus crowding fade is partly a persistent short-beta/low-beta posture. The hedge does not completely erase the liquid18 result, but it materially weakens the more honest full22 result.

A stronger falsification test then cross-sectionally neutralized the crowding signal each bar against causal trailing style exposures: 30-day liquidity, realized volatility, momentum, and a rolling market-beta proxy. This test used the full22 point-in-time universe, 20m trailing-dollar-volume eligibility, 24h metric lag, 24-bar rebalance interval, and 15bps cost. The raw pipeline exactly reproduced the existing full22 result (`+50.52%`, Sharpe `+0.758`), validating the harness.

| Signal construction | Net OOS | Sharpe | Positive folds | Portfolio market beta | Verdict |
|---|---:|---:|---:|---:|---|
| raw crowding fade | +50.52% | +0.758 | 83.3% | -0.137 | below hurdle |
| liquidity-neutral | +47.41% | +0.755 | 66.7% | -0.139 | not primarily a size/liquidity artifact |
| liquidity+volatility+momentum neutral | +15.71% | +0.297 | 50.0% | -0.052 | most apparent alpha disappears |
| liquidity+volatility+momentum+beta neutral | +0.55% | +0.012 | 66.7% | -0.030 | effectively no independent alpha |
| beta-only neutral | +34.92% | +0.592 | 83.3% | -0.065 | some residual, but not enough after other styles |

This is the most important negative result so far: **the crowding composite is not obviously independent positioning alpha**. Most of its historical performance is explained by causal volatility/momentum/beta style exposures. Liquidity alone does not explain it, but the combined style set almost entirely does. The result does not prove the forward experiment is useless; it means the forward experiment should now be interpreted primarily as a falsification test of whether any incremental positioning effect remains after style neutralization, not as a validation of raw crowding fade.

A structural survivorship limitation remains severe. Public Binance metrics enumerate roughly 940 USDT-margined metric symbol directories, but the archive exposes metrics only as daily five-minute files, not monthly aggregates. Downloading the full historical metrics cross-section would require on the order of 1.7 million small archive requests before even matching a broad price universe. Therefore the current 18-22 symbol validation is a useful pilot but cannot be considered a complete survivorship control. The forward experiment is now the cleaner evidence path because its universe is fixed ex ante.

### Iteration 22 continuation — style-factor pilot and liquidity sensitivity

The style pilot initially made low-volatility look attractive: at the `$20m/day` trailing-volume threshold, low-volatility produced `+92.17%` net OOS, Sharpe `+0.933`, 83.3% positive folds, and mean turnover only `0.0064` gross per bar. A causal expanding-window beta-hedge diagnostic increased Sharpe to `+1.201` with all six folds positive, but that hedge still excludes hedge turnover/margin/financing and is window-sensitive. Even before those execution omissions, the raw DSR at only 30 trials was `0.298` and the hedged DSR `0.478`, both far below the approximately `1.23-1.25` annualized Sharpe hurdle.

The liquidity sensitivity test then largely falsified the low-volatility interpretation:

| Signal / threshold | $20m/day | $50m/day | $100m/day | Interpretation |
|---|---:|---:|---:|---|
| low volatility | +92.17%, Sharpe +0.933 | +26.75%, Sharpe +0.327 | +30.48%, Sharpe +0.371 | mostly a lower-liquidity/staleness artifact, not robust execution-ready alpha |
| low beta | -4.03%, Sharpe -0.058 | +30.16%, Sharpe +0.374 | +2.48%, Sharpe +0.033 | unstable across universes |
| high liquidity | -9.58%, Sharpe -0.177 | +48.93%, Sharpe +0.718 | +17.59%, Sharpe +0.307 | universe-composition sensitive, not robust |
| crowding residual after liquidity+volatility+momentum | +15.71%, Sharpe +0.297 | -9.47%, Sharpe -0.200 | -9.42%, Sharpe -0.205 | rejected |
| crowding residual after adding beta neutralization | +0.55%, Sharpe +0.012 | +9.09%, Sharpe +0.190 | -0.62%, Sharpe -0.013 | rejected |

This is a decisive narrowing of the hypothesis space. The strong `$20m` crowding/low-volatility results cluster exactly where execution and stale-price artifacts are most likely. They must not be interpreted as superintelligence or validated alpha. The most important infrastructure consequence is that forward replay must eventually use observed order-book impact, not only a fixed 15bps cost assumption; otherwise the forward test can reproduce the same small-cap execution illusion with better timestamps.

### Forward data breadth expansion

Because broad historical positioning archives are impractical to reconstruct, a forward top-100 OKX USDT-swap recorder was started ex ante. The universe is selected once from current 24h dollar-volume ranking and includes both crypto and tokenized equity/index perpetuals available on OKX. It records public order-book spread/depth, funding state, open interest, account long/short ratio, and liquidation snapshots every 15 minutes where available. This does not solve historical validation, but it prevents future evidence from relying only on the original 18 large-cap crypto names and creates a broader point-in-time dataset for later causal research.

### Iteration 22 continuation — staleness control

A trailing 30-day zero-return/staleness control further weakens the execution-free interpretation. At the `$20m/day` threshold, neutralizing low-volatility for staleness reduces it from `+92.17%`/Sharpe `+0.933` to `+46.47%`/Sharpe `+0.547`; neutralizing for liquidity plus staleness reduces it to `+23.01%`/Sharpe `+0.300`. Adding staleness to the full crowding style-neutralization set makes crowding negative (`-14.22%`, Sharpe `-0.342`).

Low-staleness itself appears strong (`+47.94%`, Sharpe `+0.756`) because high-staleness assets perform very poorly (`-59.63%`, Sharpe `-1.621`). This is not evidence of a tradable long/short edge: stale/dying assets are precisely those where short execution, borrow availability, liquidity, price gaps, and delisting risk are least realistic. It is better interpreted as a tradability/quality filter and as another warning that execution-free crypto backtests can monetize untradable distress.

## Iteration 23 — OKX equity/commodity perpetuals: a much broader dataset, but harsher falsification

A major new market layer was discovered on OKX: 255 live equity/stock-like USDT perpetual swaps (`instCategory=3`) plus 9 commodity-like USDT perpetual swaps (`instCategory=4`). These include single stocks, equity indices/ETFs, synthetic pre-IPO names, gold/silver/copper/platinum/palladium, and oil. Public contract-level endpoints provide long/short account ratios, top-trader account ratios, top-trader position ratios, open interest, and taker buy/sell volume at `4H` resolution, in addition to candles and funding history.

All 264 instruments were archived ex ante. Ad hoc historical downloads completed with zero endpoint errors: 4h candles, contract-level positioning metrics, daily Rubik aggregates, funding events, and a continuing hourly public-metrics recorder. 256 symbols had enough candle history for pilot validation. This is a far broader stock-market-oriented dataset than the original 18-22 crypto names, but it is still not equivalent to the real cash equity market: many instruments are synthetic, leveraged, pre-IPO, commodity, or thin peripheral markets.

Critical causality and data-quality controls discovered:

- OKX taker rows are **start-of-period cumulative flow rows**. Empirically, the 4H row labelled `T` equals the sum of hourly rows `T,T+1h,T+2h,T+3h`; the current row updates intraperiod. Using it at same-label close would leak the future. The pilot therefore uses a completion-aware 5h lag, effectively the prior completed 4h row.
- Public funding-rate history retains only about 292 8h events (about 97 days). Funding validation is therefore limited to roughly 2026-09-11 through 2026-12-14; earlier zeros are missing data, not real zero funding.
- Contract multipliers differ. `close * volume` overstated XAU dollar volume by about 1000x because XAU contracts are `0.001` units. Validation must use exchange-reported `volume_quote`.
- The OKX equity-perp price series contains extreme reset/dislocation prints. 33 symbols had at least one absolute 4h move above 20%. The most severe example was SNXX on 2026-12-08 00:00: open `2.029`, high `17.546`, close `17.353`, a one-bar close-to-close increase of about `754%`. Such prints can dominate compounded backtests and may reflect contract resets, corporate-action mishandling, or illiquid synthetic-market dislocations rather than economically capturable equity alpha.

The first daily-resolution funding-carry pilot initially looked strong, but that result was inflated by three interacting artifacts: missing funding history treated as zero, incorrect contract-volume liquidity, and independent segment evaluation that reset positions at block boundaries. After correcting those issues and evaluating continuously, the liquid10m funding-carry configuration still showed `+115.8%` net at 15bps with Sharpe `+2.856` over the short 94-day funding window — but attribution showed most of that came from the single SNXX jump. Excluding all symbols with a historical single-bar move above 50% reduced the same continuous test to `+17.9%`/Sharpe `+1.287`; additionally excluding leveraged/inverse products reduced it to `+9.3%`/Sharpe `+1.266`. Thus there is a small residual research lead, not validated alpha: only about 14 currently liquid names remain, the sample is only ~94 days, turnover is around 4-5% per bar, and performance remains sensitive to execution cost and universe construction.

The richer causal 4h positioning panel did **not** rescue crowding or taker-flow signals under continuous validation. Crowding fade was mostly negative across liquidity/style variants. Taker-fade and smart-divergence signals that appeared positive under the earlier segmented harness largely collapsed or became inconsistent when evaluated continuously. Three-day open-interest change remained positive in some liquidity/style subsets, but with extreme return kurtosis and unstable sign across liquidity thresholds. None is a validated edge.

### First immutable stock-perp forward paper decisions

The original crypto crowding tracker captured its first immutable decision at `2026-12-14T20:01:14Z` for the freshly closed 16:00 4h bar: short `ETH/SOL` (`20%` each) and long `LINK/AAVE` (`20%` each), with a contemporaneous displayed-book impact estimate of `2.21bps` before fees for `$100k` paper equity.

A new research-only equity/commodity funding-carry tracker then captured its first immutable decision at `2026-12-14T20:15:16Z` for the same close. The causal trailing-funding signal was ready on 14 liquid names. Positions were long `XAU/CL/BZ` and short `SKHYNIX/MSTR/CRCL` (`16.6667%` each, gross approximately `1.0`). Displayed-book impact was only `1.02bps` before fees and all displayed target notionals were filled within the public 20-level book estimate. This is prospective falsification evidence only; it is not validation and not authorization for live capital.

The immediate loop conclusion is sharper than before: broad positioning data are real and valuable, but most apparent signals fail continuous causal validation. The funding-carry residual is the only current research lead, and its verdict now depends on prospective evidence plus better treatment of corporate-action/reset prints and execution uncertainty.

## Iteration 24 — corporate actions, extended funding archives, and the first hedged xstock basis test

This iteration produced both a data breakthrough and a strong falsification result.

### Corporate-action correction

The SNXX `8.5x` candle jump was confirmed as a reverse-split/corporate-action artifact rather than capturable alpha. OKX exposes both a corporate-action endpoint and an `adjust=forward` candle mode. Forward adjustment rebases pre-event prices and quantities so returns are economically comparable across splits/reverse-splits. Production cache paths now separate raw and forward-adjusted candles, and the equity funding forward tracker uses adjusted candles.

The adjustment matters enormously in the broad all-symbol pilot. Over the initially short rolling-funding window, raw candles produced about `+112%` while forward-adjusted candles produced about `+37%`; the maximum apparent one-bar simple move fell from `8.49x` to `45.6%`. This confirmed that a large part of the earlier broad-universe result was corporate-action artifact, not alpha.

### Monthly funding archives change the verdict

The rolling REST funding window is only a few months, but OKX monthly CDN funding archives extend many symbols back to listing. Archives were downloaded and combined with the rolling cache for all 264 equity/commodity perpetuals. With the longer archive, the apparent funding-carry edge mostly disappears:

| Universe / prices | Window | Net at 15bps | Sharpe | Price PnL | Funding cash | DSR |
|---|---|---:|---:|---:|---:|---:|
| frozen30 raw | 2026-04-17 to 2026-12-14 | -5.96% | -0.351 | -7.33% | +9.21% | 0.014 |
| frozen30 forward-adjusted | same | -5.79% | -0.341 | -7.16% | +9.21% | 0.015 |
| all264 raw | same | -41.12% | -0.857 | -40.51% | +7.79% | 0.003 |
| all264 forward-adjusted | same | -3.04% | -0.102 | -2.14% | +7.75% | 0.024 |

This is the decisive rejection of the directional equity-perp funding-carry hypothesis in its current form. Funding cash really is positive, but the unhedged price leg loses money and turnover costs consume much of the carry. The earlier positive result was mostly a short, favorable regime plus artifact contamination. Even at lower realistic execution cost the strategy is closer to breakeven than to superintelligence.

### External research incorporated

Public crypto carry/basis research was used to redirect the loop. The strongest literature result is not unhedged funding-sign trading; it is the hedged cash-and-carry/perpetual-funding trade: long spot, short perpetual when funding is positive. The literature also warns that apparently high Sharpe ratios are fragile because of liquidation/margin spirals, exchange/counterparty risk, capital lockup, and capacity constraints. This maps directly onto OKX tokenized-stock markets.

### Xstock spot/perp hedged basis pilot

OKX has about 195 tokenized-stock spot instruments matching live equity perpetuals (for example `XNVDA-USDT` versus `NVDA-USDT-SWAP`). Forward-adjusted xstock spot candles were downloaded for all 203 xstock spot markets. A first fixed-quantity hedged replay was implemented with conservative causal timing: candle timestamps are bar-open times, funding at a boundary is credited before rebalancing, quantities are fixed at entry, and the hedge is not assumed to rebalance continuously for free.

On the 17 currently liquid-enough xstock pairs with at least `$100k` mean 4h spot quote volume, the trailing-positive-funding hedge produced:

- mean total return on initial pair notional: `+1.15%` over roughly 148 days;
- approximate mean annualized return: `+2.81%`;
- mean 4h Sharpe: `+0.84`;
- positive result in `15/17` pairs;
- mean decomposition: funding `+1.51%`, hedge price PnL `-0.03%`, cost `-0.34%` at 5bps per leg;
- mean spot quote volume about `$526k` per 4h bar, but executable top-of-book/10bps capacity is much lower.

This is a real research lead because the price exposure is mostly hedged and funding is mechanically received by the short-perp leg when positive. It is still **not validated alpha** or live-trading authorization: the sample is short, returns are only a few percent annually on pair notional, capital/margin denominator is unresolved, spot capacity is small, corporate-action/dividend cash handling is incomplete, funding-forecast accuracy is untested, and exchange/counterparty risk is not priced.

### Funding forecast breakthrough for forward testing

The live OKX funding endpoint exposes a current-period `fundingRate` forecast for the upcoming `fundingTime`, plus the last settled funding rate. This means forward research can test the economically relevant causal question: does the pre-funding forecast predict the realized settlement closely enough to overcome two-leg transaction costs? The hourly broad recorder is already capturing these forecasts ex ante. This is much better evidence than assuming persistence from settled history.

### Current hypothesis ranking after Iteration 24

1. **Hedged xstock funding basis** — the only structurally coherent positive-carry lead; modest expected return and low capacity, but testable forward with live funding forecasts.
2. **Funding forecast prediction** — now a measurement problem: compare forecast versus settlement and estimate slippage/capacity in real time.
3. **Directional equity-perp funding carry** — rejected in current form after long-archive validation.
4. **Crowding/positioning fade** — still forward-falsification only; historical evidence is mostly style exposure.
5. **Supervised/nonlinear ML directional alpha** — improved but still rejected under costs and multiple-testing controls.

The next correct loop is therefore not “train a bigger model.” It is to build an immutable forward xstock basis-carry paper tracker, measure forecast-versus-settlement error and two-leg executable depth, then decide whether the small structural carry survives realistic capital and capacity assumptions.

## Iteration 25 — realistic xstock fees nearly erase naive carry, but low-churn portfolio carry remains a live research lead

The first xstock basis result was too optimistic because it used a symmetric `5bps` cost per leg. Public fee research indicates xstock spot trades at spot-like fees, potentially around `20bps` maker / `35bps` taker for a regular user depending on region/tier, while stock perpetuals are closer to `2bps` maker / `5bps` taker. Because spot execution is much more expensive than perpetual execution, churn is the central enemy.

The harness now separates spot/perp costs. Under conservative regular-user taker assumptions (`35bps` xstock spot + `5bps` perp), the original trailing-positive toggle falls to approximately breakeven: mean pair total `+0.15%` over roughly 148 days, Sharpe `+0.20`, with funding `+1.53%` consumed by `1.36%` costs. Under patient/maker assumptions (`20bps + 2bps`), it improves to mean `+0.76%`, Sharpe `+0.58`.

A more important structural result appears when churn is minimized. Once trailing funding is positive, remaining continuously hedged instead of exiting on every small sign flip gives:

| Portfolio construction / cost case | Total over sample | Sharpe | Max drawdown | Interpretation |
|---|---:|---:|---:|---|
| 17-pair never-exit-after-positive, full span, taker assumptions | +1.04% | +1.53 | 0.34% | positive but modest annualized return |
| same, common Sep-Dec span, taker assumptions | +1.07% | +2.24 | 0.23% | attractive risk shape, short sample |
| same, full span, maker assumptions | +1.22% | +1.80 | 0.30% | fee sensitivity remains large |
| same, common span, maker assumptions | +1.09% | +2.27 | 0.23% | diversification, not higher expected yield |

This resembles the external crypto-carry literature: a hedged funding/basis trade can have a high measured Sharpe because funding cashflow is steady, but the apparent safety is partly an illusion created by ignoring margin spirals, corporate-action adjustment mismatches, dividend cashflows, exchange/counterparty risk, liquidity gaps, and the true capital denominator. It is not evidence of superintelligence. It is a small structural market inefficiency/carry premium that may be real but capacity-limited.

A forward xstock basis tracker is now implemented and running research-only. It fixes the universe ex ante, records immutable decisions, trailing realized funding, live pre-funding forecasts, and two-leg order-book entry costs. Its target rule uses wide negative-exit hysteresis: enter after positive trailing funding, but do not exit unless trailing funding becomes negative enough (`-2bps` per event) to justify transaction costs. The first immutable decision is expected at the next fresh 4h close. The tracker is not live-trading authorization.

The loop has therefore narrowed to a sharper scientific question: **is the positive stock-perp funding premium a persistent, harvestable carry after realistic capital, fee, dividend, margin, and capacity accounting?** Forward forecast-versus-settlement data and immutable paper accounting are now the decisive evidence.

## Iteration 26 — exact funding mechanics, passive-carry falsification, and the first real stock-carry research design

This was the most important iteration so far because it separated three different questions that were previously blurred: measurement, prediction, and economics.

### Exact OKX funding reconstruction is now verified

OKX premium-index history is minute-scale public data. The funding rate is a linearly weighted moving average of the trailing settlement interval, followed by the interest-rate clamp. The implementation now reconstructs that weighted rate causally, normalizes observations to a minute grid, and timestamps buckets conservatively at their right edge.

Across `2,922` historical settlements in the downloaded xstock sample, reconstruction error at settlement was effectively zero: MAE `0.0005bp`, correlation `0.999999`. This validates both the formula and the data pipeline. It is not alpha, but it is a measurement breakthrough: the exchange's mechanical funding state can now be reconstructed and audited instead of guessed.

Forecast accuracy decays rapidly with horizon:

| Horizon before settlement | MAE | Correlation with realized funding | Interpretation |
|---:|---:|---:|---|
| 0h | 0.0005bp | 0.999999 | mechanical reconstruction verified |
| 1h | 0.483bp | 0.888 | useful measurement, still noisy |
| 2h | 0.869bp | 0.623 | weak for trading after costs |
| 4h | 1.259bp | 0.262 | not enough for tactical churn |
| 8h | 1.547bp | 0.058 | essentially no tactical forecast power |

Therefore the exact formula does **not** create a high-frequency funding-capture strategy. It is infrastructure for causal measurement and forward verification.

### Churn, not signal sign, is the dominant enemy

The official OKX fee page shows regular-user xstock spot fees around `20bps` maker / `35bps` taker, while perpetual futures are much cheaper. A round trip can cost about `80bps` of pair notional at regular taker fees. Since expected funding carry is only a few basis points per day, any naive positive/negative funding toggle destroys itself.

A validation bug was also found and fixed: the trailing signal was counting candle bars rather than funding-settlement events. After correction, dynamic trailing-positive switching is decisively negative. In the exact 17-pair portfolio replay, even the hysteresis version changed portfolio composition `106` times over `585` bars and lost about `11.4%` at taker cost. The original positive low-churn result did not survive when translated into the actual proposed decision rule.

This is a central superintelligence lesson: in this market, the intelligent decision is often **not to trade**.

### Passive structural carry is the surviving hypothesis

When turnover is removed, results become economically coherent:

- On the fixed liquid 17-pair pilot universe, an equal-weight always-on hedge earned about `+0.51%` at regular taker assumptions over the common Sep-Dec window, versus `+0.69%` maker. This is before any terminal liquidation cost.
- A causal static top-8 selection made at the start of that window using only prior funding earned about `+0.94%` taker / `+1.12%` maker, portfolio Sharpe about `1.57` / `1.95`, before terminal liquidation cost.
- In a broader fixed-date causal test with 64 established pairs, selecting the top 20 by pre-start spot volume and holding statically earned about `+0.65%` taker / `+0.83%` maker over 97 days; `95%` of selected pairs were positive in the maker case and `95%` in the taker case. Charging a terminal exit would subtract another roughly `40bps` taker or `22bps` maker, so regular taker economics are much weaker than the raw number suggests.

The honest interpretation is a small, capacity-limited structural carry premium, not a free lunch. On pair notional the maker-side annualized number can look attractive, but after exit cost, margin capital, corporate actions, counterparty risk, and capacity constraints it is far less dramatic.

### Cross-sectional persistence beats time-series timing

Minute-level premium reconstruction reveals a stable cross-sectional structure:

- Mean weighted premium is positive for most large/tech momentum names, around `2-4bp`, but the ±5bp funding deadzone means realized funding is often exactly zero.
- First-half versus second-half mean premium correlation is about `0.71`; mean funding persistence is about `0.56`.
- Average day-lag time-series autocorrelation is only about `0.10`, explaining why tactical timing fails.
- Weekday premiums average roughly `4.7-5.0bp`, versus about `1.0bp` Saturday and `2.8bp` Sunday. This looks like institutional/equity-week leverage demand rather than continuous crypto noise.
- Leveraged bull products such as SOXL show the strongest positive premium; inverse products such as SOXS show negative premium. This is consistent with directional leveraged demand and is also a warning that product-specific corporate-action/dividend mechanics matter.

The appropriate model is therefore cross-sectional and slow: select structurally crowded positive-funding names, diversify, minimize churn, and verify forward.

### Causal ML now shows a small but real funding-prediction signal

A first causal 7-day funding-mean model was tested on the 17-pair pilot. Features included trailing funding means over 18/54/162 events, positive fraction, funding volatility, basis, volume, and short-term returns. Training used the first 60% of time, followed by a 7-day purge and forward test.

Results:

- Ridge overall correlation `0.225`, versus `0.172` for the simple trailing-mean baseline.
- Mean cross-sectional correlation by timestamp `0.362`.
- HGB correlation `0.203`, slightly worse and more overfit-prone.
- Important coefficients: positive trailing long-run funding/positive fraction; negative short-term returns, suggesting dip-driven leveraged-long demand or reversal-linked positioning.

This is not yet enough to trade dynamically after xstock fees, but it is the first genuinely positive causal ML result in the project. Its correct use is slow ranking and risk filtering, not frequent switching.

### Corporate-action economics are now a primary unresolved risk

Official OKX corporate-action documentation changes the interpretation of the entire backtest:

- Spot tokenized-stock holdings are adjusted in share units for dividends and ratio events.
- Perpetual positions can be cash-adjusted, settled/reopened, or quantity/price adjusted depending on event type.
- For small cash dividends after 2026-12-07, net shorts generally pay a dividend funding adjustment and net longs receive it.
- Leveraged-ETF cash dividends receive special handling: spot continues with dividend processing, while corresponding perpetuals remain trading and are not subject to the same cash-dividend corporate-action adjustment.

Therefore a price-only fixed-quantity replay is not economically complete. This is especially important for SOXL/SOXS and dividend-paying stocks. Depending on event treatment, the hedge may gain or lose cashflows not represented in adjusted candles. The corporate-action endpoint already shows scheduled events for tokenized stock spot and matching perpetuals, so forward tracking must ingest these events before any capital decision.

### Forward experiment redesign

The xstock paper tracker was redesigned before its first decision:

1. It now selects from a long trailing window (`270` funding events, about 90 days) instead of the noisy 18-event window.
2. After the initial ex ante selection, weights freeze instead of churning.
3. Resumed runs only reuse frozen weights if the saved model configuration matches; otherwise they reselect correctly.
4. Funding history now backward-paginates when a fresh cache lacks enough events.
5. Order-book spread and two-leg depth cost are recorded at entry.

The expected initial static portfolio at the first fresh boundary is concentrated in positive structural-carry names such as SOXL, CRCL, NVDA, INTC, SNDK, GOOGL, MU, and QQQ, subject to the exact data known at that boundary. This is a prospective falsification experiment, not live-trading authorization.

### Current verdict

The project has moved from vague “AI alpha” to a precise testable market hypothesis:

> Positive tokenized-stock perpetual funding is a persistent cross-sectional leverage-demand premium. It may be harvestable with long xstock spot / short perpetual hedges only if execution is passive, churn is near zero, corporate-action cashflows are correctly accounted, and margin/capacity risk does not consume the yield.

This is the closest the loop has come to a real stock-market edge, but it remains unvalidated. The next loop must forward-test the frozen portfolio, model dividends/corporate actions exactly, quantify capital-at-risk and liquidation margin, and use the causal funding ML only for slow re-ranking rather than frequent trading.

### Capital-efficiency reality check

Further OKX documentation confirms why this carry can persist. Unified Tokenized Stocks are contractual entitlements, not direct shareholder ownership; issuer and platform counterparty risk remain. Some xstocks may progressively become collateral with haircuts, but spot holdings and corresponding perpetuals are currently risk-assessed in separate portfolio-margin Risk Units, so the hedge does not receive full margin offset. Borrowing/lending of the xstock assets is not generally offered.

A simple capital denominator illustrates the constraint. If $1 of pair notional requires $1 of spot capital plus $0.20-$0.50 of perp margin/buffer, the capital denominator is `1.2-1.5x` pair notional before stress buffers. A maker-side `2-3%` annualized pair-notional yield therefore becomes closer to `1.3-2.5%` on deployed capital, and regular taker execution can fall below `1%`. Higher leverage increases measured yield but creates liquidation/margin-spiral risk exactly as the external carry literature warns. This is a risk/capital-efficiency premium, not obviously exploitable superintelligence.

## Iteration 27 — external literature convergence, capacity reality, cross-venue falsification, first frozen forward decision

### External research now independently confirms the market structure

Two current industry research pieces sharpen the hypothesis:

- Talos, *Following the Funding: The Shift Towards the Equity Basis Trade* (2026-11-17), reports that top equity perpetuals paid roughly `11%` annualized funding in 2026 versus about `3%` for top crypto perpetuals. The premium was led by memory/AI names including SK Hynix, Micron, and SanDisk. It estimates that same-venue Binance bStock/perp hedges in CRCL, SNDK, MU, and NVDA would have earned roughly `7-10%` annualized net of price-gap changes and an assumed `20bps` round-trip cost, while excluding financing costs.
- Principia, *Tokenized Stocks Grew 6x. Over 95% Never Entered DeFi* (2026-12-08), reports that RWA perpetual volume is about `18.9x` tokenized spot volume, that tokenized spot depth thins materially outside U.S. hours, and that tokenized spot often loses to perpetuals on capital efficiency and execution.

This matches the project's own measured cross-sectional structure unusually closely. It strengthens the hypothesis that positive equity funding is a real leverage-demand/capital-friction premium. It also strengthens the warning: the premium exists because capital, liquidity, oracle, custody, financing, and fragmentation constraints are real.

### Full-minute funding reconstruction is now validated on all 17 pilot names

The premium-history download completed for all 17 pilot symbols. Exact causal reconstruction was validated over `3,093` realized settlements:

| Horizon | MAE | Correlation | Sign accuracy |
|---|---:|---:|---:|
| 0h | `0.00047bp` | `0.999999` | `100%` |
| 1h | `0.468bp` | `0.885` | `90.6%` |
| 2h | `0.839bp` | `0.616` | `84.1%` |
| 4h | `1.213bp` | `0.259` | `74.7%` |
| 8h | `1.491bp` | `0.057` | `65.0%` |

The mechanism is therefore understood and nearly exactly reproducible at settlement. Predictive value decays quickly because the weighted mean is backward-looking. Forecasting helps risk control, but does not rescue high-churn switching.

### Funding is zero-inflated and cross-sectionally structural

Across the broad archive, funding is often exactly zero because of the ±5bp deadzone. Positive funding is concentrated in technology/AI/memory/leveraged-demand names; many broad/defensive or inverse products have zero or negative mean funding. In the 195-pair xstock/perp intersection, high positive means include SOXL, CRCL, LITE, SNDK, MU, MRVL, NVDA, INTC, GOOGL, AMD, and TSLA, while SKHY, SOXS, and SPY are negative in the full archive. The chosen liquid pilot universe is therefore economically coherent rather than random.

Approximately the top 5% of positive funding events contribute about `26%` of positive funding at the median symbol, so rare event risk matters, but the cross-sectional ordering is much more stable than within-symbol timing.

### Capacity is the binding constraint, not only exchange fees

Forward xstock spot/perp order-book recording has started in `artifacts/xstock_liquidity_5m.jsonl`. At the first decision, displayed immediate two-leg impact for $12.5k per pair excluding fees was approximately:

- NVDA `5.6bps`, QQQ `6.0bps`, MU `10.8bps`, CRCL `12.0bps`
- GOOGL `12.9bps` but incomplete displayed spot depth
- SNDK `17.9bps`, INTC `19.2bps`
- SOXL `42.4bps` with only about half the requested spot notional visible

These are displayed-book snapshots, not guaranteed fills. They exclude exchange fees and assume immediate crossing. The practical capacity of naive one-shot execution is small; patient/time-sliced execution and passive placement are necessary. SOXL is the highest carry candidate but also one of the weakest liquidity candidates, so raw funding ranking alone is not sufficient for sizing.

### Cross-venue perpetual-perp arbitrage was tested and mostly falsified

A new public Hyperliquid/OKX panel was downloaded for 15 overlapping equity perpetuals, including hourly Hyperliquid funding and candles back to 2026-10-01. This is economically attractive in principle because it avoids the expensive xstock spot leg and uses much cheaper perpetual execution on both sides.

Over Oct-Dec, Hyperliquid funding was often higher than OKX funding, but usually by only about `2-5%` annualized. Some names showed persistent sign structure, especially MSTR/MRVL/LITE/TSLA/SPCX/AMD, but many did not. Crucially, the funding spread is compensation for venue-basis movement. A proper train-select/holdout test selecting direction from the first 14 days and evaluating the following roughly 60 days produced only about `+0.007%` total at taker assumptions and `+0.067%` at maker assumptions, before financing/counterparty haircuts. Even perfect next-day funding-sign switching lost money because turnover dominates the small spread.

Verdict: cross-venue equity-perp funding arbitrage is real as a market phenomenon, but this simple static/directional implementation is not a validated edge in the current compressed regime. A forward recorder has nevertheless started in `artifacts/crossvenue_perp_metrics_5m.jsonl` because the hypothesis is important enough to falsify prospectively with real liquidity data.

### First immutable frozen xstock basis decision is now captured

At the fresh `2026-12-15 00:00 UTC` boundary, the redesigned tracker wrote its first immutable prospective decision at `00:02:39 UTC` in `artifacts/xstock_basis_paper/xstock_basis_decisions.jsonl`.

Frozen equal weights (`12.5%` each) were selected in:

`CRCL, GOOGL, INTC, MU, NVDA, QQQ, SNDK, SOXL`

No current corporate-action events were reported for these instruments and the corporate-action query did not fail. The decision stores both the long 270-event selection means and short 18-event trailing means, exact next-period funding forecasts/just-settled rates, and entry order-book snapshots. It is explicitly `research_only` and `validation_passed=false`.

This is a genuine closed-loop milestone: the system is no longer merely backtesting. It has made an immutable prospective allocation decision whose future funding, basis, corporate-action, and liquidity outcomes can now be scored without revision.

### Updated scientific verdict

The loop has converged on a narrower and more credible truth:

1. Equity-perp positive funding is a real structural leverage-demand premium, independently observed by external research.
2. The same-venue xstock/perp hedge is the cleanest expression but capacity, xstock spot fees, corporate actions, financing, and margin treatment consume much of the headline yield.
3. Cross-venue perp/perp funding spreads are lower-friction to trade but currently too small after venue-basis risk and entry costs.
4. Dynamic switching is repeatedly falsified; slow selection and execution quality are the edge.
5. The system now has exact funding reconstruction, forward liquidity recording, corporate-action awareness, immutable decisions, and external-literature-aligned hypotheses.

No validated edge or live-trading authorization exists yet. The next evidence loop must score the frozen forward portfolio, compare it with broad/static shadow portfolios, measure time-of-day liquidity, model corporate-action cash/unit adjustments exactly, and determine the true capital denominator under margin rules.

## Iteration 28 — Binance same-venue/cross-venue carry, corporate actions, and capital reality (2026-12-15)

**External/primary-source research integrated.** Binance's official bStock collateral documentation materially changes the capital design: supported bStocks can be collateral in Cross Margin, Portfolio Margin, and Portfolio Margin Pro, but cannot be borrowed; collateral ratios vary by token and can change at any time. For VIP 0-2 accounts, risk restrictions trigger only when all conditions hold: bStocks collateral-rate-adjusted net asset value is at least 60% of the account total, the absolute bStock collateral value is at least $100, and effective leverage exceeds 2x for low-liquidity or 5x for medium-liquidity net exposure. Critically, Binance states that arbitrageurs can offset exposure when margin and futures positions are hedged, and only Portfolio Margin includes futures positions in that net-exposure calculation. This makes a same-venue long-bStock/short-perp structure potentially capital-efficient in Portfolio Margin, but not risk-free: restrictions block new futures positions, bStocks are not eligible for auto top-up, restrictions lasting seven days can lead to repayment demands, collateral indexes update 24/7 with dedicated caps/blends, and exact collateral ratios remain dynamic and unavailable from the region-blocked public pages.

**Corporate-action surveillance is now forward infrastructure.** A new immutable Binance CMS recorder (`scripts/binance_corporate_action_recorder.py`) captured 31 relevant notice versions, including the SNDK 8-for-1 forward split, SNXX 1-for-8 reverse split, CYPH reverse split, upcoming NVDA/GOOGL cash-dividend reinvestments, leveraged-ETF distributions, special dividend-funding procedures, and collateral-index changes. This is a major loop improvement: corporate actions are now treated as first-class forward information rather than post-hoc explanations. It remains best-effort surveillance, not proof of completeness.

**SNDK is confirmed as a corporate-action artifact.** Binance documentation states that each eligible pre-split SNDKB became 8 post-split units, spot trading was suspended around the event, collateral was liquidated in margin/portfolio accounts before the snapshot, and trading resumed at approximately one-eighth of the pre-split price. The observed Binance perpetual price also rebased around 02:00 UTC on 2026-11-20. Therefore raw price-only accounting across the split is not economically meaningful without a unit rebase. The same-venue validation now parses split notices and mechanically rebases pre-event prices. The impact on hedged carry is small because both legs undergo the same split and the hedge cancels most of the mechanical move, but operational pause/liquidation risk is real and is not modelled.

**Corrected same-venue validation remains a research lead, not proof.** With fixed quantities, boundary-priced funding, split-unit rebasing, and conservative 28bps round-trip cost, the causal top-8 basket shows about +0.494% total over the sample, +3.93% annualized on one-side pair notional, Sharpe 2.35, mean funding +0.799%, and mean price PnL -0.025%. Capital-adjusted annualized returns remain much lower once spot capital plus perp margin buffers are counted (roughly 3.27%, 2.62%, and 1.96% at 20%, 50%, and 100% extra margin buffer before any collateral haircut). SNDK exclusion still leaves a positive lead. These are not validated production economics because dividend leakage, collateral ratios, margin eligibility, pause/liquidation behavior, exact fills, and portfolio-margin accounting remain unresolved.

**Forward tape now has two immutable Binance/HL decisions.** The frozen cross-venue basket remains CRCL, GOOGL, LITE, MRVL, MU, NVDA, SNDK, and SOXS at 12.5% paper weight each. Decisions are recorded at 00:00 and 01:00 UTC on 2026-12-15 with unchanged weights. Review-driven corrections improved causality: replay now uses the first candle boundary after the immutable observation timestamp rather than a grid-relative lag, funding is priced at settlement boundaries, and candle caches use a frozen as-of timestamp so a candle closing mid-fetch cannot be frozen from a pre-close response. No forward profit/loss is meaningful yet because post-entry candles have only just begun accruing.

**Portfolio-margin control stress is more favorable than feared but still approximate.** A new scenario simulator applies Binance's documented offset concept to the fixed hedged portfolio. If bStocks receive a 60-80% collateral rate, maximum summed-absolute net exposure leverage stays below 0.7x and no VIP 0-2 restriction is triggered in the historical sample. Even at a 40% collateral rate, leverage peaks around 1.56x, below the 5x medium-liquidity threshold. At a stressed 30% collateral rate, the portfolio enters the low-liquidity 2x regime and restrictions appear in about 22% of hours with no external cash, but a 20% external high-quality cash/collateral buffer keeps maximum leverage near 1.45x and avoids the scenario trigger. These are not liquidation results and exact live collateral ratios are still missing, but they show that hedge drift—not ordinary funding volatility—is the key restriction risk.

**Status:** The strongest current lead is still low-churn equity-funding/basis carry, especially same-venue Binance bStock/perp if Portfolio Margin offset treatment is real in practice. It is explicitly **not validated edge** and there is still no authorization or evidence for live trading. The next scientific gates are forward positive net carry after full costs, corporate-action-aware replay including dividend withholding/reinvestment and trading pauses, capacity/depth stress, exact collateral-ratio acquisition, and portfolio-margin liquidation stress.

## Iteration 29 — exact Binance funding reconstruction and regime-decay falsification (2026-12-15)

**Major measurement breakthrough.** Binance's official funding documentation says funding uses the linearly time-weighted average premium index over the funding interval, plus a clamped interest-rate term. Using public 1-minute premium-index archives, representing each minute by its OHLC mean, and empirically inferring a zero interest-rate component for these TradFi contracts reproduces the public funding archive extremely closely. Across 2,895 overlapping settlements for all 16 pilot symbols, mean absolute error is **0.036bp**, mean correlation is **0.999344**, and 63.4% of reconstructed settlements are within the funding archive's own 0.01bp rounding quantum. Even the worst leveraged products (SOXL/SOXS) are near 0.083bp MAE with correlation about 0.9997. The one large outlier was the documented 2026-10-21 ATS outage, where Binance manually removed affected premium observations; that settlement is excluded because the raw archive lacks the manual removal mask. This is inference/validation, not an official statement that every TradFi contract always has zero interest.

**History extended causally.** Daily public candles through 2026-12-13 are now merged, and reconstructed funding extends past the monthly funding archive. Reconstructed December funding is explicitly marked unverified because no December monthly funding archive exists yet and Binance changed off-hours premium-index handling on 2026-12-03. Nevertheless this is a much stronger measurement foundation than static tickers or month-old archives.

**Extended same-venue validation improved but regime-decayed.** With reconstructed funding, split rebasing, fixed quantities, boundary-priced funding, and 28bps round-trip cost, the causal training selection changes to CRCL, INTC, NVDA, SNDK, GOOGL, MU, SPCX, and QQQ. From 2026-10-16 through 2026-12-13 the basket shows about **+0.690% total**, **+4.27% annualized on one-side pair notional**, Sharpe **2.88**, mean funding **+0.989%**, and mean price PnL **-0.019%**. Every selected pair is positive over the full sample. Capital-adjusted annualized returns remain only about **3.56% / 2.85% / 2.13%** with 20% / 50% / 100% additional margin buffers before collateral haircuts.

**Critical falsification: the carry regime weakened sharply.** Continuing-position November performance was strong: about **+0.653%**, **+7.95% annualized**, Sharpe **5.01**. But continuing-position December 1-13 performance fell to **+0.084%**, **+2.38% annualized**, Sharpe **1.32**; funding collapsed to about **+0.105%** over the half-month while price PnL was about **-0.020%**. A fresh December entrant would not cover a conservative 28bps round-trip cost. Therefore the carry premium is time-varying and cannot yet be treated as a persistent superintelligence edge. This is exactly why forward evidence matters.

**Status:** The measurement system became substantially stronger, but the economic hypothesis became weaker. The lead remains research-only, with no live-trading authorization. Next gates: compare December reconstructed funding with the monthly archive when published, monitor whether forward funding recovers, stress capacity at larger order sizes, and model dividends/corporate-action leakage.

### Iteration 29 correction after review hardening

Devin Review found several measurement/accounting bugs in the first reconstruction integration. They materially changed the economic result, so the initial Iteration-29 numbers above must not be used. Corrected behavior now:

- Recorded monthly funding settlements take precedence over reconstruction; estimates fill only post-archive December rows.
- Continuing November/December windows preserve the original October hedge quantities instead of resetting contract quantities each month.
- Complete final days now include the midnight settlement.
- Monthly refreshes preserve appended daily candle tails.
- Timezone and strict-JSON edge cases are fixed.

Corrected extended validation now selects CRCL, INTC, NVDA, SNDK, GOOGL, SPCX, MSTR, and MU. From 2026-10-16 through 2026-12-13 the basket is **+0.612% total**, **+3.84% annualized on one-side pair notional**, Sharpe **2.49**, mean funding **+0.872%**, and mean price PnL **+0.029%** after the conservative 28bps round-trip cost. Capital-adjusted annualized returns are only **3.16% / 2.53% / 1.90%** with 20% / 50% / 100% additional margin buffers. Continuing November is **+0.463% total / +5.64% annualized / Sharpe 3.88**; continuing reconstructed December is **+0.118% total / +3.32% annualized / Sharpe 2.54**, but December funding itself is only **+0.064%** and most of the small positive result is price noise rather than carry. This strengthens the earlier conclusion: the measurement is now much better, but the economic carry edge remains weak, unstable, and unvalidated.

## Iteration 30 — external equity-basis literature changes the hypothesis, not the evidence bar (2026-12-15)

Two 2026 industry research pieces are directly relevant and independently support the structural mechanism behind the Binance tokenized-equity basis trade:

- Talos (2026-11-17) reports that top equity perpetuals paid roughly **11% annualized funding** versus about **3%** for crypto perpetuals in 2026, with memory names such as SK Hynix, Micron, and SanDisk leading. It estimates that Binance bStock spot plus same-venue short perpetuals would have netted roughly **7–10% annualized** for names including CRCL, SNDK, MU, and NVDA after an assumed 20bps round-trip cost, excluding financing costs. Crucially, it also reports that funding compressed/converged after August as arbitrage capital entered.
- BlockBooster (2026-06-22) argues that event-grade tokenized-equity carry can earn roughly **10–17.5% net excess annualized on full capital** only when positions are held for multiple weeks. It explicitly warns that jumping in and out of two-day funding spikes usually loses money because one round trip consumes the funding, and that positive funding can flip sharply negative when sentiment changes.

This literature supports the causal mechanism — leveraged retail demand plus constrained/fragmented arbitrage capital — but it does **not** validate our current implementation. Our corrected independent reconstruction is lower: **+3.84% annualized on one-side pair notional** and only **~1.9–3.2% capital-adjusted annualized** before financing/haircut/corporate-action leakage. December carry weakened materially. Therefore the next hypothesis is not “always-on static carry”; it is **causal event-grade regime gating with multi-week minimum holding**, using externally motivated thresholds rather than optimized ones. That hypothesis still requires forward evidence and must survive realistic order-book entry/exit costs.

## Iteration 31 — externally motivated dynamic funding gates are falsified (2026-12-15)

Following the external literature, dynamic carry was tested without optimizing thresholds in-sample. The causal rule used only the trailing 72h mean of already-settled funding, entered on the next hourly bar after threshold crossing, enforced multi-day minimum holding, used fixed hedge quantities from the pre-entry close, and charged the same conservative 28bps round-trip cost. Three externally motivated configurations were tested across all 16 Binance symbols:

| causal rule | total | annualized | Sharpe | active fraction | round trips |
|---|---:|---:|---:|---:|---:|
| enter at 15%, exit below 5%, minimum 7d | +0.013% | +0.08% | 0.06 | 67% | 24 |
| enter at 30%, exit below 10%, minimum 7d | -0.095% | -0.59% | -0.54 | 38% | 20 |
| enter at 20%, exit below 10%, minimum 14d | +0.025% | +0.15% | 0.12 | 58% | 21 |

Funding collected while active was positive (roughly +0.33% to +0.47% mean pair-notional PnL), but price/basis movement and repeated round-trip costs consumed it. High trailing funding therefore did not persist strongly enough after the causal entry delay. This directly falsifies the simple “wait for event-grade funding, then enter” version of the carry trade in the current sample. It also explains why the frozen static basket looks better than dynamic chasing: much of the benefit came from already being positioned before high funding, not from predicting it after the fact.

**Updated hypothesis:** the remaining static-basket result is mostly a regime/coincidence lead rather than a tradable superintelligence edge. The next useful measurements are funding persistence/forecastability, basis-impact-adjusted entry cost, corporate-action leakage, and strictly forward frozen-paper performance. No live trading is justified.

### Iteration 31 correction after causality review

The first dynamic-gate numbers above were still too generous because pre-start funding history was discarded, exact zero settlements were conflated with non-events, trailing windows counted rows rather than time, and shared-grid intersection could erase cashflows. After correcting those issues, the externally motivated dynamic strategies are decisively negative:

| corrected causal rule | total | annualized | Sharpe | active fraction | round trips |
|---|---:|---:|---:|---:|---:|
| enter at 15%, exit below 5%, minimum 7d | -0.520% | -3.22% | -2.97 | 36% | 41 |
| enter at 30%, exit below 10%, minimum 7d | -0.333% | -2.06% | -2.68 | 16% | 20 |
| enter at 20%, exit below 10%, minimum 14d | -0.280% | -1.73% | -1.57 | 48% | 29 |

Mean funding collected while active remained positive (+0.15% to +0.39%), but mean price/basis PnL was negative (-0.13% to -0.19%) and repeated round trips consumed the rest. Use these corrected numbers, not the earlier approximately breakeven ones.

## Iteration 32 — funding is positive but short-horizon predictable persistence is weak (2026-12-15)

A settlement-level causal persistence diagnostic now separates two questions: whether funding remains positive and whether trailing funding predicts future funding. Across 1,208 settlement observations:

- Trailing 72h funding has only **Pearson 0.047 / Spearman 0.164** correlation with the next 24h of funding.
- When trailing 72h funding is positive, next-24h funding averages about **+14.6% annualized** and is positive in 90% of cases. So the carry premium is real on average.
- But higher trailing funding does **not** linearly imply proportionally higher future funding. For trailing funding above 30% annualized, mean future funding falls to about **+10.4%**; above 50%, mean future funding is negative in a small 20-observation tail. Extreme funding mean-reverts.
- Longer 14d cross-sectional persistence is stronger (**Pearson 0.658**, Spearman 0.244 over 226 rows), but mean funding still declines from **16.4% trailing** to **11.4% future** annualized. This suggests weak symbol-level persistence mixed with strong regime decay, not enough evidence for reliable selection after costs.

This is a mechanistically important falsification: funding carry is mostly a slow, regime-dependent premium rather than a signal that can be chased after it becomes visible. The static basket's positive backtest may therefore reflect being in the right regime, not predictive intelligence. Forward paper evidence and capacity/corporate-action accounting remain mandatory.

### Iteration 32 correction after exact-settlement review

The first persistence diagnostic accidentally dropped exact zero-rate settlements and settlements missing from an unrelated candle grid. After correcting it to use exact settlement series, the evidence is much weaker:

- Sample size rises to **3,407** settlement observations.
- Trailing 72h to next-24h correlation is only **Pearson 0.073 / Spearman 0.277**.
- When trailing funding is positive, mean next-24h funding is only **+5.4% annualized**, positive in 56% of cases.
- Even for trailing funding above 20% annualized, mean future funding is about **+10.0%**; above 30%, about **+8.5%**; above 50%, only **+7.4% mean** with negative median in a tiny 13-row tail.
- 14d cross-sectional persistence is **Pearson 0.310 / Spearman 0.387** over 2,239 rows, with mean funding decaying from **6.5% trailing** to **4.9% future** annualized.

Use these corrected numbers rather than the earlier higher-persistence ones. They strengthen the falsification: carry exists episodically but is not very predictable after it is visible, and the broad unconditional funding level is often too low to cover realistic round-trip costs quickly.

## Iteration 33 — official dividend methodology reveals unmodelled short-side cost (2026-12-15)

Binance's official equity-perpetual dividend methodology states that a one-time **Special Dividend Funding** settlement transfers value **from short positions to long positions** around the ex-dividend event. For cash dividends, the special funding rate is `-D/M`, where `D` is gross dividend per share and `M` is mark price; it bypasses normal funding caps. US equity perpetuals enter a brief reduce-only/tighter-deviation window around 20:00 ET on the day before ex-date. Leveraged ETFs are excluded from this adjustment.

This creates a structural cost for the hedged carry position:

1. The short equity perp pays the gross dividend adjustment.
2. The long bStock receives dividends only net of withholding tax, fees, costs, deductions, and reinvestment mechanics.
3. Therefore even a perfectly hedged position can lose the withholding/fee leakage, while timing/reduce-only/deviation windows add execution risk.
4. Public premium-index reconstruction and the standard funding archive do **not** capture this separate special funding cashflow.

Current forward positions already include dividend-exposed names (GOOGL/NVDA warnings) and leveraged ETFs where special rules differ. Thus all positive same-venue/cross-venue carry backtests remain overstated until gross dividend payments, net bStock reinvestment, withholding, timing, and leveraged-ETF exclusions are explicitly reconstructed. This is now a primary validation gate, not a minor accounting detail.

## Iteration 34 — dividend leakage is now modeled and remains small but real for the selected basket (2026-12-15)

Public Yahoo Finance dividend events were downloaded causally for the 16-symbol universe. In the October-December window, cash dividends were found for MRVL, MU, NVDA, and GOOGL. Binance's documented US-equity special-funding time is 20:00 ET on the calendar day before ex-date. The validation now models the structural hedge leakage as the 30% US withholding fraction of gross dividends: the short perp pays gross special dividend funding, while the long bStock receives only the net reinvested amount. Additional fees, rounding, reinvestment timing, ETF estimation error, and leveraged-ETF exceptions remain unmodelled.

For the corrected static top-8 basket, dividend leakage is small but nonzero: NVDA loses about **3.44bp** of initial pair notional and GOOGL about **1.89bp** over the full hold; the basket mean leakage is **0.67bp**. Total performance falls only slightly from **+0.621% to +0.615%**, with annualized return **+3.81%** and Sharpe **2.47**. Capital-adjusted annualized returns are now about **3.17% / 2.54% / 1.90%** with 20% / 50% / 100% margin buffers. Continuing November is **+0.474% / +5.76% annualized / Sharpe 4.13**; continuing reconstructed December is **+0.111% / +3.12% annualized / Sharpe 2.40** after dividend leakage.

The dynamic gated strategies remain decisively negative and essentially unchanged because their active segments mostly did not overlap the measured dividend events. Thus dividend leakage is not the main reason dynamic chasing fails; weak persistence, basis losses, and turnover dominate. Nevertheless this accounting is mandatory before any live-like interpretation, especially for higher-yield equities or ETF special distributions.

## Iteration 35 — cross-venue dividends and split settlement mechanics are now explicit (2026-12-15)

Primary-source trade[XYZ] documentation changes the cross-venue interpretation materially. Hyperliquid/trade[XYZ] equity-perp holders do **not** receive or pay fixed cash-dividend adjustments; dividends are reflected indirectly through oracle pricing, funding, and arbitrage. Therefore the Binance same-venue dividend-leakage model does not apply mechanically to the Binance/HL forward track. A long Binance bStock can receive net reinvested dividend units while the short HL leg has no fixed dividend charge. The forward replay now credits approximately 70% of cash dividends to open long-bStock positions, with timing still approximate and archive completeness surfaced in status. This is a structural venue-basis effect, but it is not free money: pre/post-ex price and funding arbitrage can already capitalize much of it, and tax/fee/reinvestment details remain incomplete.

Trade[XYZ] split handling is much more operationally severe than Binance's bStock unit rebase. For the 2026-11-19 SNDK 8-for-1 split, trade[XYZ] reduced/halted the market after the Nasdaq close, automatically settled all positions, cancelled all orders, and reopened on the post-split basis; traders had to re-establish exposure manually. Binance instead rebased bStock units and adjusted its own perpetual contract, albeit with trading pauses and collateral liquidation. Thus the prior cross-venue backtest is not valid through SNDK-style events unless it models forced settlement, reopening cost, and the unhedged/flat interval. Current forward positions entered after the SNDK split, so the immutable live experiment is not contaminated by that past event, but any future split warning must be treated as a position-lifecycle event, not merely a notice.

Review hardening also fixed two accounting errors: dividends are assigned to the pre-boundary position rather than a same-boundary new fill, and the forward loop now refreshes/merges the public dividend archive instead of silently treating an absent archive as zero dividends. The Binance/HL daemon was restarted with this corrected code; archive status is complete and the experiment remains research-only.

## Iteration 36 — capacity is now measured across order-book size, and it is binding (2026-12-15)

The xstock liquidity recorder now measures the same displayed public books at four target notionals per pair — **$12.5k / $25k / $62.5k / $125k** — without additional market-data assumptions, and records filled/unfilled depth explicitly. In the first multi-scale snapshot for the frozen eight-pair basket, mean one-entry two-leg impact was approximately:

| per-pair target | mean two-leg impact | incomplete displayed books |
|---:|---:|---|
| $12.5k | 12.27bp | MU, SOXL |
| $25k | 15.44bp | GOOGL, MU, QQQ, SOXL |
| $62.5k | 19.61bp | CRCL, GOOGL, INTC, MU, QQQ, SNDK, SOXL |
| $125k | 21.17bp | CRCL, GOOGL, INTC, MU, NVDA, QQQ, SNDK, SOXL |

These are conservative displayed-book crossing costs before exchange fees, and incomplete-book impact is understated because the visible fill cost cannot include the unfilled remainder. At the frozen decision's trailing funding rates, one-entry impact breakeven varied from roughly **2.6 days for NVDA** to **15.2 days for SOXL**; a full round trip requires roughly twice that. SOXL combines the highest trailing funding with the weakest displayed liquidity and incomplete spot depth, so funding rank alone is not a valid sizing rule.

This capacity result reinforces the literature-aligned design constraint: equity funding carry is a multi-week, execution-sensitive, capacity-limited trade. A production candidate must use liquidity-aware selection/sizing and patient execution; the current frozen forward experiment deliberately remains unchanged as a v1 falsification baseline, but its SOXL/GOOGL exposure is already capacity-suspect.

## Iteration 37 — exact collateral tiers and custody supply tighten the capital/capacity model (2026-12-15)

Official Binance Margin Data is now indexed into the validation instead of using only uniform collateral scenarios. For the current static top-8 basket, the indexed Cross/Portfolio Margin collateral rates are **60%** for CRCL/NVDA/SNDK/GOOGL/SPCX/MSTR/MU and **50%** for INTC; QQQ/SPY are 70%, while LITE/MRVL/SOXS are 50%. These are not PM Pro tiered ratios and can change, but they are much better than blind scenario assumptions. Using those exact indexed rates, the hedged portfolio's coarse maximum summed-absolute net exposure leverage is only **0.72x** with no external cash, **0.54x** with a 20% cash buffer, and **0.39x** with a 50% cash buffer; no approximate VIP0-2 restriction trigger appears. This does not model liquidation, funding of margin loans, production netting, or collateral-index jumps.

Binance's official proof-of-collateral page also shows that bStock supply is small and highly uneven. Approximate token-outstanding market values at current public prices include NVDA **$192m**, SPCX **$127m**, CRCL **$112m**, GOOGL **$77m**, MSTR **$58m**, SOXL **$45m**, MU **$42m**, INTC **$30m**, SNDK **$7m**, and SOXS **$5m**. Thus a seemingly tiny $12.5k pair already represents about **18bp of outstanding SNDKB** or **26bp of outstanding SOXSB**, versus only about **0.7bp of NVDAB**. At $125k per pair the small names would be multiple percent of token supply. Order-book impact is therefore only part of the capacity ceiling; custody float and concentration are independent constraints.

The first Binance/HL multi-scale public-book snapshot is nevertheless much deeper than OKX xstock books: mean one-entry two-leg impact for the frozen cross-venue basket is roughly **8.1bp at $12.5k**, **10.45bp at $25k**, **14.66bp at $62.5k**, and **21.45bp at $125k** per pair, before fees and with incomplete-depth caveats. This strengthens the cross-venue execution lead, but not enough to overcome unresolved oracle, margin, transfer, counterparty, and corporate-action lifecycle risk.

## Iteration 38 — perpetual open interest dwarfs tokenized-spot custody float (2026-12-15)

Combining CoinGecko's public Binance derivatives tickers with Binance's official bStock proof-of-collateral supply gives a direct market-structure explanation for persistent equity funding. Across the first 29 five-minute snapshots, approximate mean perpetual-open-interest / bStock-outstanding-value ratios are:

| asset | perp OI / bStock supply |
|---|---:|
| SNDK | 15.3x |
| SOXS | 11.7x |
| SOXL | 4.35x |
| MU | 2.22x |
| GOOGL | 1.86x |
| NVDA | 1.57x |
| INTC | 1.57x |
| SPCX | 1.26x |
| MSTR | 0.73x |
| CRCL | 0.63x |

These ratios use self-reported exchange/custody aggregates and CoinGecko snapshots, so they are not audit-grade. Still, the direction is economically important: several perpetual markets are larger than the entire tokenized spot float available for hedging. Positive funding can therefore persist because spot/perp arbitrage capital is structurally capacity-constrained, not merely because traders have failed to notice a free lunch. This is exactly the kind of market friction that can create a real premium while simultaneously preventing it from scaling.

The inverse is also true: once the easy spot float is absorbed, additional carry demand must move the bStock price/order book or accept cross-venue oracle and margin risk. Thus open-interest/float ratio should become an ex ante capacity feature in the next shadow model. It is evidence of a structural bottleneck, not by itself evidence of exploitable alpha.

## Iteration 39 — academic literature explains both the premium and its failure modes (2026-12-15)

Three current research streams now constrain the design:

1. Dai, Li, and Yang's *Arbitrage in Perpetual Contracts* shows that persistent perp/spot discrepancies cannot be explained by transaction fees alone; the funding mechanism's clamping function creates model-free no-arbitrage bounds. This directly matches our reconstruction work: Binance's deadzone/clamped funding is not a cosmetic detail but part of why basis can persist and why price PnL can consume funding.
2. Werapun et al.'s 2025 funding-rate-arbitrage study reports very high crypto carry returns, but its assets, sample, and incomplete liquidation/counterparty treatment are not transferable to tokenized equities. We treat it as evidence the broad phenomenon exists, not as evidence for our expected return.
3. Chance and Joshi's *New Limits to Arbitrage* shows that perp arbitrage can undergo coordination-driven breakdowns in stress: when volatility and adverse selection cross a threshold, arbitrage capital exits, open interest collapses, and funding stops correcting the basis. This is directly relevant because tokenized-equity carry depends on scarce arbitrage balance sheets and thin custody float.

Therefore the correct superintelligence hypothesis is not “collect positive funding forever.” It is a state-dependent market-making/capacity allocation problem: estimate structural leverage demand, capacity scarcity, oracle/basis risk, corporate-action lifecycle, margin fragility, and stress-exit risk jointly. The next validation features should be open-interest/float ratio, realized volatility, funding deadzone distance, book depth slope, margin-mode fragmentation, and abrupt open-interest withdrawal. Frozen carry remains the baseline; risk-state gating is the next testable challenger.

## Iteration 40 — SNDK corporate-action margin liquidation is a separate forced-exit risk (2026-12-15)

The archived Binance bStock notice gives a harsher SNDK timeline than the simple trading halt used earlier: SNDKB collateral in Cross Margin and Portfolio Margin accounts was automatically liquidated into USDT/USDC at **2026-11-18 15:00 UTC**, before spot/convert suspension at **2026-11-20 00:30 UTC** and before trading resumed at **14:30 UTC**. For a collateralized same-venue carry position, a robust operator would therefore need to unwind or replace the hedge before the collateral liquidation, not merely before the spot halt. Otherwise the long spot leg can be converted to cash while the short perpetual remains, leaving an unintended naked short during a corporate-action window.

This does not appear to be the main source of the static carry result: the corrected taker-cost top-8 validation is **+0.615% total / +3.81% annualized / Sharpe 2.47** with SNDK, versus **+0.585% / +3.62% / Sharpe 2.33** without SNDK. Thus the positive lead is not solely a split artifact. Nevertheless, the exact timeline proves that corporate-action-aware position lifecycle logic is mandatory before capital: the same ticker can have different correct exit deadlines depending on whether the spot bStock is merely held, used as collateral, or hedged cross-venue.

## Iteration 41 — Binance's off-hours funding coefficient changes December reconstruction economics (2026-12-15)

A new official Binance clearing-rule notice, effective **2026-12-03 03:30 UTC**, halves every raw Premium Index sample during TradFi underlying weekends, holidays, and other closures when the Price Index uses Orderbook-EWMA mode. This rule was missing from the first December reconstruction. The reconstruction now applies the coefficient explicitly for US-equity TradFi symbols using the Sunday 20:00 ET to Friday 20:00 ET weekly cycle; holidays/emergency closures remain unmodeled, and the coefficient is opt-in so crypto symbols are not incorrectly discounted.

The correction is economically non-obvious: halving negative weekend premiums can raise funding, while halving positive premiums lowers it. Across the static basket's first 40 December settlements, mean reconstruction changes were mixed — NVDA fell by **0.220bp per settlement**, SNDK by **0.041bp**, while CRCL rose by **0.117bp** and MSTR by **0.143bp**. After the correction, the static top-8 result changed only slightly to **+0.612% total / +3.79% annualized / Sharpe 2.45**; the December continuing segment is now **+0.108% total / +3.03% annualized**, with mean funding only **+0.061%**. Pre-December reconstruction validation is unchanged: mean absolute error **0.036bp**, correlation **0.99934**, across **2,895** settlements. December remains unverified until the monthly actual-funding archive appears, and the off-hours rule makes naive forward carry estimates especially untrustworthy.

## Iteration 42 — the real Binance same-venue universe is 118 pairs, not 16 (2026-12-15)

A full public Spot `exchangeInfo` inventory shows **138** `*BUSDT` bStock markets. CoinGecko's public Binance futures tape shows **244** traditional-asset perpetuals identified by non-null `rwa_id`. Their current intersection is **118 spot/perp pairs**, including broad equities and ETFs such as AAPL, MSFT, META, SPY, IWM, TQQQ, SQQQ, COIN, HOOD, PLTR, and many others. The earlier 16-name validation universe was therefore only a small, nonrepresentative subset of the actual same-venue carry opportunity set.

This is a major positive research discovery and a new source of bias at the same time. A larger universe means more independent funding-premium observations and potentially better diversification/capacity; but it also means the original top-8 result cannot be interpreted as universe-wide alpha. New listings have unequal history lengths, some symbols are leveraged/inverse or foreign/ETF products, and several spot/perp mappings can be economically inappropriate even when ticker strings match. The next validation must use a point-in-time, variable-length pair panel with explicit product-type exclusions rather than forcing a common start date or assuming the 16-name subset is representative.

## Iteration 43 — expanded-universe validation supports a real but noisy funding premium (2026-12-15)

The first 85-name full-history expanded validation materially strengthens the structural hypothesis. Using only pairs with broad Oct-Nov coverage, selecting by causal Oct 1-15 training funding, then holding fixed spot/perp quantities from Oct 16-Nov 30 after a conservative 28bp round-trip cost:

| portfolio | total | annualized | Sharpe | mean funding |
|---|---:|---:|---:|---:|
| expanded top 8 | +0.557% | +4.42% | 0.49 | +0.801% |
| expanded top 16 | +0.435% | +3.46% | 0.68 | +0.692% |
| expanded top 24 | +0.379% | +3.01% | 0.74 | +0.642% |
| original-16 top 8 | +0.610% | +4.84% | 3.14 | +0.911% |
| all 85 equal-weight | +0.157% | +1.25% | 0.42 | +0.442% |

The positive equal-weight result is important: the premium is not confined to a handful of preselected mega-cap names. But the original-16 Sharpe does not generalize to the wider universe. Broader high-funding names include smaller/volatile securities whose spot/perp basis noise is much larger, so funding capture is real but not low-risk. Funding chasing still is not validated alpha; the more precise hypothesis is that a diversified, capacity-constrained structural funding premium exists and must be harvested with risk controls.

## Iteration 44 — positioning predicts future funding even with a 24h data delay (2026-12-15)

Binance's public daily metrics archives provide approximately five-minute open interest, top-trader long/short ratios, all-account long/short ratios, and taker-flow ratios. Across 3,513 symbol-settlement observations on the original 16-name panel, cross-sectional Spearman rank ICs for predicting the next funding settlement are strong and persistent:

| feature | IC vs next funding, all | IC with 24h-lagged feature |
|---|---:|---:|
| current funding | 0.387 | 0.381 |
| top-trader position L/S ratio | 0.357 | 0.321 |
| account-count L/S ratio | 0.292 | 0.278 |
| open-interest value | 0.194 | 0.188 |
| 24h open-interest change | 0.055 | 0.097 |
| taker L/S volume ratio | -0.028 | -0.034 |

The December subsample remains consistent or stronger for the positioning ratios. This is economically coherent: persistent crowded long demand is what makes longs pay shorts. Crucially, the predictive power survives a 24h feature lag, so even delayed public archives may be useful for slow allocation. This does **not** yet validate profitable trading: funding prediction is easier than harvesting funding after price-basis noise, liquidity, margin, corporate actions, and selection turnover. It is, however, the strongest validated explanatory feature found so far and should become a causal input to the next low-churn shadow selection.

## Iteration 45 — funding persistence is strong across the expanded universe (2026-12-15)

The key selection hypothesis is now much stronger than the original 16-name result. Across 85 full-history pairs, mean training funding predicts mean holdout funding with **Pearson 0.606 / Spearman 0.450**. In holdout, **87.1%** of pairs have positive mean funding. The causal training-top-8 basket remains positive in every constituent and earns **0.0976bp/hour** versus **0.0484bp/hour** for the rest; top-24 earns **0.0760bp/hour** versus **0.0440bp/hour**. Thus funding selection truly selects persistent funding; it is not merely an in-sample label.

This is still not equivalent to superintelligence or tradable alpha. The same top baskets have noisy price/basis PnL and weak portfolio Sharpe. The correct interpretation is now precise: **there is a persistent, broad, structural funding-premium surface; the unsolved problem is harvesting it after basis noise, liquidity, capital, and tail-risk constraints.** That is a much better research position than the earlier single-regime anomaly.

## Iteration 46 — spot liquidity is the binding harvest constraint (2026-12-15)

Causal training-period spot volume exposes the capacity problem sharply. In the expanded training-top-24, median bStock spot volume is only about **$10.7k/hour**, while the matching perpetual trades about **28x** more. Some high-funding names have only **$0.9k–$2k/hour** of bStock volume. This confirms the structural-premium mechanism but makes much of the surface practically unreachable: the perp can be large precisely because the spot hedge is scarce.

Applying causal liquidity screens before funding selection produces a cleaner but much smaller opportunity set:

| minimum training spot volume | passing selected names | Oct16-Nov30 total | Sharpe |
|---|---|---:|---:|
| $50k/hour | 6 | +0.509% | 1.78 |
| $100k/hour | 4 | +0.518% | 2.10 |
| $500k/hour | 2 | +0.584% | 1.76 |

These results are not evidence that a 2-name portfolio is robust; they show that most apparent expanded-universe funding is either noisy or capacity-constrained. The practical carry portfolio likely concentrates in highly liquid names such as CRCL, INTC, NVDA, and SNDK, with capacity scaling by patient execution rather than nominal funding rank. This strengthens the case for forward-testing liquidity-aware allocation rather than raw funding chasing.

## Iteration 47 — positioning confirmation survives expansion to 85 pairs, with lower strength (2026-12-15)

The positioning result is not just a 16-name artifact. Across **15,821** lagged symbol-settlement observations in the 85-name full-history cohort, 24h-delayed features still predict next funding cross-sectionally:

| 24h-lagged feature | mean IC vs next funding | standard error |
|---|---:|---:|
| current funding | 0.232 | 0.023 |
| top-trader count L/S ratio | 0.207 | 0.018 |
| top-trader position L/S ratio | 0.194 | 0.016 |
| account-count L/S ratio | 0.188 | 0.018 |
| open-interest value | 0.178 | 0.015 |
| 24h open-interest change | 0.059 | 0.011 |
| taker L/S volume ratio | 0.012 | 0.010 |

This is statistically strong evidence of a persistent positioning/funding surface. The weaker expanded-universe coefficients also warn against overfitting the mega-cap subset. Static training means of positioning are much weaker than funding itself for month-ahead selection, so positioning is probably a regime/state variable rather than a one-time static score. A sensible next challenger is a low-churn allocation that updates weekly/daily only when the composite improvement exceeds execution cost.

## Iteration 48 — corrected liquidity portfolios and turnover-aware dynamic falsification (2026-12-15)

Devin Review found a real selection bug in the first liquidity table: the screen filtered only the unrestricted top-24 rather than ranking all liquid contracts. After correction, the liquid opportunity set is broader but still small:

| minimum training spot volume | selected names | Oct16-Nov30 total | annualized | Sharpe | funding contribution |
|---|---:|---:|---:|---:|---:|
| $50k/hour | 20 | +0.275% | +2.19% | 0.77 | +0.599% |
| $100k/hour | 13 | +0.393% | +3.12% | 1.47 | +0.706% |
| $500k/hour | 3 | +0.648% | +5.15% | 2.49 | +0.915% |

This is a materially more honest capacity-aware result. It still depends on concentrated exposures and a short favorable regime; it is not promotion-grade.

A first turnover-aware weekly-rebalancing challenger was also falsified. Using hourly spot-perp differential returns, funding/dividend flows, and approximately 14bp of cost per unit of absolute portfolio weight traded, weekly selection was negative across funding-only and positioning-only rules:

| weekly selection rule | top-8 total | top-12 total | top-24 total |
|---|---:|---:|---:|
| trailing funding | −0.222% | −0.468% | −0.512% |
| lagged positioning | −0.437% | −0.228% | −0.014% |

The correct conclusion is not “funding does not exist”; it is that **the funding premium is persistent but slow-moving, while frequent re-implementing it costs more than the incremental signal is worth**. Static or ultra-low-churn capacity-aware allocation remains the only viable research direction.

## Iteration 49 — December reconstruction shows regime compression, not stable free carry (2026-12-15)

Expanded December evidence is now available through 2026-12-14 00:00 UTC using daily klines plus reconstructed premium funding. The funding surface compressed sharply:

| causal liquidity basket | Oct16-Nov30 total/funding | Dec1-14 continuing total/funding |
|---|---:|---:|
| $50k/hour screen, 20 names | +0.275% / +0.599% | +0.056% / −0.007% |
| $100k/hour screen, 13 names | +0.393% / +0.706% | +0.058% / +0.011% |
| $500k/hour screen, 3 names | +0.648% / +0.915% | −0.017% / +0.024% |

Cross-sectionally, training funding still correlates with December funding (**Pearson 0.448, Spearman 0.229**), but the whole universe mean turned negative (**−0.0148bp/hour**) and only **67.1%** of names remained positive. High-quality exceptions persisted — NVDA, GOOGL, and CRCL still earned roughly **0.0985/0.0748/0.0676bp/hour** — while prior leaders such as SNDK and SPCX collapsed toward zero or negative.

The mechanism is now clearer: Binance funding has a deadband because the clamped interest-premium term cancels small premiums. After the December off-hours coefficient halves weekend raw premiums, many weekend premiums fall inside that deadband and reconstruct as exactly zero funding. This is a structural carry compression, not a small statistical fluctuation. Any superintelligence claim must therefore be regime-conditional and capital/execution aware; static funding rank alone is insufficient.

## Iteration 50 — special ETF dividend funding is a first-order tail event (2026-12-15)

Binance's own notices show the missing corporate-action risk in full. At the 2026-12-15 01:00 UTC adjustment, estimated special dividend amounts were **EWY $16.0816**, **EWT $7.4519**, and **ARTY $7.4770** per unit, uncapped by normal funding limits. The corresponding bStock prices immediately repriced downward around the snapshot: EWY fell from about **$139.18 to $121.31** and EWT from about **$81.63 to $75.08** in the adjustment hour. This is not a hedge break economically — long bStock holders receive reinvested net distributions while short perpetuals pay gross special funding — but any backtest that treats the price drop as pure PnL without the distribution/funding legs is grossly wrong.

A parser for these public notices is now implemented and tested, and validation accounting can merge them as cash-dividend events. The correct forward rule is stricter: symbols with announced special distributions must either be excluded before the event or carried only with explicit gross-payment/net-reinvestment, reduce-only, margin, and price-gap accounting.

## Iteration 51 — funding rank is persistent, but implementation churn consumes the edge (2026-12-15)

A cleaner causal weekly test confirms that funding rank itself is persistent. At weekly boundaries before December, trailing-14-day funding rank predicted next-week realized funding with mean cross-sectional Spearman **0.358**; trailing rank autocorrelation was **0.668**. The weekly top-8 earned about **0.108bp/hour** of next-week funding versus **0.045bp/hour** for the rest. This is real cross-sectional information.

The implementation cost remains decisive. In an exact fixed-quantity hourly replay using roughly 14bps one-way combined spot+perp cost, weekly top-8 rebalancing earned only **+0.421% total** over the pre-December validation window: **+1.067% funding** and **+0.264% price/basis** were largely consumed by **−0.910% cost**. Rank-buffer/hysteresis rules reduced cost but did not create a high-confidence improvement.

Static liquidity-screened portfolios were stronger in that same pre-December window. A causal $100k/hour spot-liquidity screen produced:

| static portfolio | total | annualized | Sharpe | funding | price/basis | cost |
|---|---:|---:|---:|---:|---:|---:|
| liquid100k top4 | +0.711% | +4.25% | 2.55 | +0.894% | +0.167% | −0.350% |
| liquid100k top8 | +0.621% | +3.72% | 2.71 | +0.839% | +0.098% | −0.315% |
| liquid500k 3-name basket | +0.926% | +5.54% | 3.18 | +1.004% | +0.295% | −0.373% |

These are still not promotion-grade: the high-Sharpe window is short, partly regime-favorable, and December funding compressed sharply. The correct design implication is now sharp: **use persistent funding rank for slow static allocation, use liquidity/corporate-action screens as hard constraints, and do not let a prediction engine trade weekly unless expected funding improvement exceeds a large turnover threshold.**

## Iteration 52 — external research now triangulates the mechanism and the risk boundary (2026-12-15)

New external research strongly confirms the updated interpretation:

1. Talos' November 2026 equity-basis study estimates that the top equity perpetuals averaged about **11% annualized funding** in 2026 versus about **3%** for crypto, and that Binance same-venue bStock/perp carry netted roughly **7–10% annualized** on CRCL/SNDK/MU/NVDA-style single names before financing. Crucially, it also reports compression since August and emphasizes asset/venue selection, funding reversal, financing costs, and off-hours drift. Our lower **3–5%** late-2026 estimates are consistent with a later, more compressed regime plus conservative cost/capital treatment.
2. Lim's 2026 deadband study shows that thresholded perpetual funding creates an **inaction region**: many settlements can be exactly zero even while the mark continues adjusting through trading. This independently matches our December Binance reconstruction, where the off-hours coefficient pushes premiums inside the clamp/deadband and weekend funding collapses to zero.
3. A 2026 tokenized-stock execution study finds that large custody-backed token creations leave no detectable localized stock-market footprint, but forced perpetual liquidations coincide within minutes with elevated, directionally aligned underlying-stock order flow. This directly supports treating liquidation/margin spirals as a first-order risk rather than a footnote.
4. The same study reports that overnight token/perp returns predict subsequent stock-opens with significant coefficients, including weekend crypto returns predicting Monday opens. That is a separate directional price-discovery research lead, not evidence that the carry trade itself is directional alpha.

The research frontier is therefore clearer: funding carry is real but capacity- and regime-constrained; deadbands and funding-rule changes can compress it quickly; liquidation risk is a central tail channel; and overnight price discovery is a distinct challenger signal worth validating causally.

## Iteration 53 — forward liquidity evidence and overnight price-discovery replication (2026-12-15)

The fresh 04:00 UTC immutable OKX xstock decision preserved the frozen v1 basket, but its ex ante liquidity shadow replaced **SOXL with SPCX**. The reason is concrete: a $12.5k displayed-book entry in SOXL had estimated two-leg impact **27.7bps** and could not fill the spot leg completely, while most mega-cap pairs were about **4–12bps**. This is direct forward evidence that raw funding rank without a liquidity constraint is not executable even at small paper size.

A first causal replication of the external overnight price-discovery result also succeeded measurement-wise but failed as immediate tradable alpha. Across **449** symbol-days in nine liquid names, the strict 20:00–04:00 ET bStock return predicted the official stock-open gap with cross-sectionally demeaned **beta 1.268** and **correlation 0.551**; every individual symbol correlation was about **0.47–0.61**. However, the same overnight signal had almost no power for the tradable 04:00–10:00 ET token continuation return (**correlation 0.029**), and a top-2/bottom-2 cross-sectional continuation portfolio was statistically insignificant. Interpretation: tokenized/perp markets genuinely discover overnight information, but that information is already embedded in token prices before the stock open. This is useful for oracle/execution timing, not a free directional signal by itself.

## Iteration 54 — positioning adds only modest weekly selection power, and liquidity is a confound (2026-12-15)

At weekly causal boundaries, 24h-publication-delayed positioning features independently predict next-week funding, but not better than trailing funding alone. Mean cross-sectional Spearman ICs across six pre-December weeks were:

| causal feature/composite | mean IC vs next-week funding |
|---|---:|
| trailing-14d funding | 0.355 |
| top-trader positioning, delayed 24h | 0.303 |
| account-count positioning, delayed 24h | 0.297 |
| open-interest value, delayed 24h | 0.297 |
| trailing-14d spot volume | 0.349 |
| funding + top-trader positioning | 0.356 |
| funding + positioning + account ratio + spot volume | 0.382 |

The composite improvement is small relative to the number of weeks and cannot yet justify more turnover. Spot volume itself is almost as predictive as positioning, so part of the “smart money” signal may simply be a large-liquid-technology/AI cohort effect. The correct next test is not more aggressive trading; it is a frozen low-churn shadow portfolio comparing funding-only, liquidity-aware, and positioning-composite selection forward.

## Iteration 55 — financing cost nearly closes the static carry gap (2026-12-15)

After correcting the allocation harness for warmup bias and the missing final weekly rebalance, the clean pre-December decomposition is much sharper:

| allocation rule | funding ann. | execution-cost drag ann. | carry before financing | carry after 3.5% USDT financing/opportunity cost |
|---|---:|---:|---:|---:|
| weekly top8 | 8.74% | 8.43% | 0.31% | **-3.19%** |
| weekly top8 + hysteresis | 8.86% | 7.61% | 1.25% | **-2.25%** |
| static liquid top4 | 6.94% | 2.72% | 4.22% | **+0.72%** |
| static liquid top8 | 6.51% | 2.45% | 4.07% | **+0.57%** |
| static liquid top12 | 6.81% | 2.39% | 4.41% | **+0.91%** |

The 3.5% rate is the currently visible Binance USDT margin-borrow annualized rate; even when no borrowing is used, it is also a reasonable opportunity-cost hurdle for stablecoin capital. The conclusion is severe: the low-churn static carry structure is real, but after execution and financing it is only a thin positive spread, not a validated superintelligence edge. It remains exposed to funding compression, liquidation, corporate-action, venue, capacity, and off-hours execution risk. Dynamic chasing is clearly worse because turnover consumes nearly all funding.

This shifts the research objective. Raw funding rank is no longer enough. A viable system must either (1) reduce execution cost with patient/maker execution, (2) select higher-quality persistent funding rather than more funding, (3) add independent causal signals such as positioning or overnight execution timing, or (4) reject the trade.

## Iteration 56 — directional funding fade is mostly crowding/momentum exposure, not yet alpha (2026-12-15)

Three apparent directional/microstructure leads were stress-tested and weakened:

1. **Premium mean reversion is real but mostly unexecutable.** Same-close basis reversion looked enormous, but after requiring entry at the next candle open the one-hour effect collapsed to roughly **1.6bp gross**, far below even a 14bp round-trip execution allowance. The 24h effect survives directionally but remains small. This is exactly why close-price microstructure must never be interpreted as fillable alpha.
2. **Positioning predicts funding better than price.** Delayed positioning features had only small/fragile directional price ICs. Account-crowding fade looked large in arithmetic mean, but the effect was tail-dominated and regime-dependent.
3. **High trailing funding does predict lower future perp returns**, consistent with crypto funding literature. Weekly low-minus-high funding quintiles produced a large raw spread, but the non-overlapping sample was only six weeks and the mean was driven by a few large weeks. After crude momentum/volatility residualization the spread fell from about **494bp/week to 106bp/week** with weak significance. Much of the raw result is therefore crowded high-beta momentum reversal, not an independent validated funding signal.

The reproducible allocation harness now includes a 3.5% annualized financing/opportunity-cost drag. Under that more honest accounting, static liquid top8 carry is only **+1.34% annualized** over the pre-December window, and weekly dynamic allocation is negative. The static result remains a thin research lead rather than evidence of superintelligence.

## Iteration 57 — even monthly adaptation does not beat static low-churn selection (2026-12-15)

A lower-churn monthly test was added because weekly turnover consumes the funding edge. After the same 3.5% financing drag, monthly adaptive liquid100k allocation still did not beat static selection:

| rule | net total, 47d | net annualized | Sharpe | execution-cost drag |
|---|---:|---:|---:|---:|
| monthly liquid100k top8 | +0.187% | +1.45% | 0.56 | -0.455% |
| monthly liquid100k top8 + hysteresis | +0.122% | +0.95% | 0.61 | -0.350% |
| static liquid100k top4 | +0.262% | +2.04% | 1.07 | -0.350% |
| static liquid100k top8 | +0.172% | +1.34% | 0.86 | -0.315% |
| static liquid100k top12 | +0.192% | +1.49% | 0.77 | -0.308% |

This strengthens the conclusion that reallocation itself is currently the enemy. If the trade is used at all, the correct structure is a patient, liquidity-screened, financing-aware static basket with a strict no-trade gate when expected net carry is too thin.

Forward order-book snapshots also show why static selection must be liquidity-aware but why cost assumptions should not be arbitrary. At the 04:00 UTC snapshot, many large-name Binance/HL pairs could be entered at $12.5k per leg for roughly **2.5–6bp two-leg impact**, though weaker names cost **9–13bp**. These are single-point displayed-book observations, not guaranteed executable costs, but they support measuring forward cost empirically rather than assuming either zero cost or a fixed worst case.

## Iteration 58 — longer public history strengthens measurement but not the proof (2026-12-15)

A major data mistake was found and corrected: Binance monthly futures archives and spot mirror history extend back to **June 2026** for early listings, not only October. The expanded carry universe now has point-in-time listing coverage from June onward: 101 usable overlap panels in the exploratory load, with first major listings around June 11–23 and later listings added through October. This materially improves the experiment, but still leaves only about six months of equity-perp history.

Using the longer August 1–December 1 causal allocation test with financing drag, the earlier conclusion became stronger:

| allocation rule | net total, 122d | net annualized | Sharpe | execution-cost drag |
|---|---:|---:|---:|---:|
| weekly liquid100k top8 | -1.744% | -5.22% | -0.75 | -2.695% |
| weekly liquid100k top8 + hysteresis | -1.240% | -3.71% | -0.53 | -2.205% |
| monthly liquid100k top8 | -0.212% | -0.64% | -0.22 | -0.968% |
| static liquid100k top4 | +1.142% | +3.42% | 1.15 | -0.350% |
| static liquid100k top8 | +0.149% | +0.45% | 0.17 | -0.327% |

The static top-four sleeve selected `SOXL/SNDK/MU/CRCL` causally on August 1. Its decomposition was funding **+2.456%**, financing **-1.168%**, cost **-0.350%**, price/basis **+0.205%**. After excluding leveraged/inverse ETF-like tickers, a three-name stock-only variant (`SNDK/MU/CRCL`) was similar or slightly better in exploratory replay (**+3.998% annualized**, Sharpe 1.50), but concentration and memory-sector regime exposure increase. Even Sharpe 1.5 over only four months is not statistically decisive; the positive result remains a forward-test hypothesis, not validated superintelligence.

A second measurement flaw was found: mean hourly volume is a bad liquidity screen because launch/event spikes make thin tokens look liquid. For example, at the August 1 boundary `EWY` had mean hourly volume about **$193k** but median only **$27k**; `DRAM` had mean **$131k** but median **$49k**. The validation therefore now uses **median trailing hourly spot volume**. Under the robust median screen, only six names passed the $100k/hour threshold at August 1, and only four passed in the highest-funding top-four sleeve.

External research independently supports this break-even discipline. Liu's November 2026 cross-venue funding-spread study of 121,864 funding records found a median absolute spread of only **0.45bp per 8h**; even a statistically significant forecast improvement did not cover realistic four-fill execution costs, and no candidate passed a 24-hour cost hurdle. A companion executable-net-carry study found **90.8%** of measurable routes had negative estimated net income after costs at $5k/side over a seven-day hold. This matches our local result that funding spreads exist but are usually too small after execution.

Local cross-venue perpetual-versus-perpetual analysis also failed as a simple arbitrage. October–November funding differentials were small and sign-unstable; December differentials were driven largely by Binance's weekend/off-hours compression. Weekend-only exploitation would require repeated entry/exit costs larger than the spread. Corporate-action adjustment errors can also dominate apparent basis: unadjusted Hyperliquid SNDK prices made the basis look like a **-36%** move, but this was primarily the mechanical 8-for-1 unit rebase artifact rather than tradeable divergence.

The correct forward hypothesis is therefore narrower: patient, concentrated, financing-aware same-venue carry only when trailing funding clears execution, financing, and a safety margin. A new immutable research-only shadow decision was frozen for `2026-12-15T06:00Z`: **25% NVDA, 25% GOOGL, 25% CRCL, 25% cash**, with leveraged/inverse products excluded and no forced diversification into negative expected-carry names. This is now the cleanest forward test.

## Iteration 59 — funding is predictable, but not reliably profitable (2026-12-15)

The longer June–November history allows a cleaner statistical test. At non-overlapping weekly boundaries, trailing funding rank has persistent predictive power for next-week funding. With strict coverage requirements, trailing-14-day rank IC averaged **0.392** across 18 weeks (positive in every week in that sample), and the trailing-7-day version averaged **0.357**. However, the absolute top-five realized funding was highly regime-dependent: examples ranged from **-11.8% annualized** in early August to **+52.1%** in early September. Ranking persistence is therefore real, but it does not by itself imply positive net carry after financing and execution.

A first causal machine-learning loop was added: expanding weekly ridge forecasts using only prior weeks and causal trailing funding, price momentum/volatility, spot/perp basis, robust volume, age, and market funding features. Across 15 walk-forward weeks:

| metric | causal ridge | trailing-14d baseline |
|---|---:|---:|
| mean next-week rank IC | **0.393** | 0.313 |
| mean top-5 realized future funding | **+6.47% annualized** | +5.34% |
| mean absolute forecast error | **5.84% annualized** | 7.22% |

The rank-IC improvement was positive in most weeks, but the economically important top-five improvement was not statistically reliable. Even the model's selected basket sometimes had negative realized funding (for example **-3.7% annualized** in mid-November). This exactly matches external literature: Inan's 2026 IRFA study finds funding rates statistically and economically predictable but time-varying, while mechanism-aware OU/EWMA funding research finds forecast improvements without calibrated uncertainty or uniformly executable net returns.

The correct interpretation is disciplined: ML is now a useful research lead for *when* and *where* funding persists, not a validated trading brain. The canonical forward shadow remains the conservative financing-gated static test, not an ML-approved live trade.

## Iteration 60 — first ML-frozen paper decision; measurement limits found before promotion (2026-12-15)

The funding-forecast model was converted from a retrospective lead into a reproducible forward experiment. At **05:08 UTC**, before the immutable **06:00 UTC** boundary, the causal ridge model selected **25% NVDA / 25% GOOGL / 25% CRCL / 25% cash**. Its annualized funding predictions were NVDA **9.41%**, GOOGL **8.26%**, and CRCL **6.33%** against a financing+cost+safety threshold of **5.64%**. This exactly agreed with the simpler trailing-funding gate, so it is not yet evidence of incremental economic alpha; it is a clean forward test of whether the ML gate can avoid regime breakdowns.

A more important negative discovery came from the data audit: public Binance funding reconstruction lagged behind the nominal decision data window. At the freeze, reconstructed settlements were only available through **2026-12-14 00:00 UTC**, while the selection window nominally ended at **2026-12-15 00:00 UTC**. Treating the missing final day as zero funding would be a measurement error. The row remains immutable evidence, but it is now explicitly measurement-limited; the freeze logic was hardened so stale funding coverage is rejected rather than silently scored as zero.

The causal validation harness itself was strengthened in the same loop: the allocation universe no longer depends on future row counts, frozen entries cannot precede their decision boundary, liquidity candles straddling intrahour cutoffs are excluded, partial funding windows are rejected, timezone-aware freeze arguments are normalized, partial target outcomes are preserved rather than erased, and parallel same-boundary experiments no longer hide each other in replay summaries. After these corrections, the walk-forward funding-forecast result was unchanged: mean rank IC **0.393** versus **0.313** for trailing funding, mean selected future funding **+6.47%** versus **+5.34%** annualized, still not statistically reliable economically. This is encouraging as a measurement result, not proof of edge.

Status: paper-trading infrastructure is now materially closer to a closed-loop laboratory, but neither the static carry basket nor the ML funding forecaster is validated. The December funding-rule/off-hours regime shift and public-archive lag are exactly the kinds of deployment friction that must be solved before any claim of superhuman trading intelligence.

## Iteration 61 — mechanism-aware funding intelligence improves, but remains unproven (2026-12-15)

A key missing data layer was added: Binance publishes monthly premium-index klines, including hourly aggregates back to contract listing. All **118** current Binance/Hyperliquid overlap symbols now have June–November hourly premium history locally (about **21 MB**), with December minute archives aggregated into the same causal hourly panel when available. This matters because funding is not merely a time series to extrapolate: under Binance's rules it is generated from the premium-index integral, clamp/deadband logic, interest assumptions, off-hours coefficients, caps, and occasional dividend adjustments.

New causal mechanism features include trailing mean premium, weighted recent premium, latest premium, premium volatility, positive fraction, clamp/deadband fraction, and archive coverage. They were evaluated with the same expanding walk-forward ridge harness. Against the already-causal non-mechanism ridge:

| metric | base ridge | mechanism-aware ridge | trailing-14d baseline |
|---|---:|---:|---:|
| mean rank IC | 0.393 | **0.458** | 0.313 |
| mean top-5 realized funding | +6.46% ann. | **+8.99% ann.** | +5.34% ann. |
| mean absolute error | 5.84% ann. | **5.74% ann.** | 7.22% ann. |

The mechanism increment was positive for rank IC in **12/15** weeks and for top-five realized funding in **11/15** weeks. Mean increments were **+0.065 rank IC** and **+2.53 percentage points annualized funding**. This is the strongest validated research lead so far and is consistent with external funding-mechanism literature. It is still not a superintelligence claim: the economically important increment has only a naive paired t-statistic around **1.76**, the sample is just 15 non-overlapping weeks, the feature set was selected after observing results, serialization/serial correlation/multiple-testing bias remain, and funding forecasts still omit price-drawdown, execution, liquidation, corporate-action, and regime-shift risk.

The most important forward-test nuance is negative but valuable: the mechanism model would currently refuse to select because reconstructed funding coverage is stale, exactly as a deployment-grade system should. The earlier 06:00 UTC ML/manual rows therefore remain useful exposure experiments but cannot validate the refined forecaster. The next clean test must wait for public daily archives to catch up, then freeze a new mechanism-aware decision without editing past rows.

## Iteration 62 — EWMA mechanism features survive the first regime-shift test, but absolute carry compresses (2026-12-15)

External funding-forecast research was explicitly incorporated. Liu's 2026 mechanism study finds exact premium-integral/OU modeling useful but EWMA at least competitive, while broader OU/ARIMA work warns that funding is often close to a martingale and Gaussian uncertainty is badly miscalibrated. Following that evidence, causal EWMA premium features were added rather than assuming the ridge/funding-history model was sufficient.

With the EWMA mechanism features, the June–November walk-forward improved modestly again:

| metric | base ridge | mechanism+EWMA ridge | trailing-14d |
|---|---:|---:|---:|
| mean rank IC | 0.393 | **0.467** | 0.313 |
| mean top-5 realized funding | +6.46% ann. | **+9.16% ann.** | +5.34% ann. |
| mechanism increment vs base | — | **+0.074 IC / +2.69pp funding** | — |

The increment won rank IC in **12/15** weeks and top-five funding in **11/15** weeks. Naive paired t-statistics were about **2.85** for rank IC and **1.91** for top-five funding. This is promising but still weak evidence because the sample is short and the feature refinement was research-informed rather than pre-registered.

More important is the first out-of-regime test around Binance's December off-hours funding-coefficient change. For the complete **Dec 3–10** week in the production-eligible liquid/nonleveraged universe, mechanism+EWMA rank IC was **0.664** versus **0.282** for trailing funding, and top-five realized funding was **+5.39%** versus **+2.91%** annualized. Across the broader universe the gap was larger (**+5.81%** versus **-11.59%**), but that broader universe includes leveraged/illiquid names the production shadow correctly excludes. For the still-partial **Dec 10–17** week, production-eligible mechanism top-five funding was only **+1.84%** versus **+2.00%** for trailing funding; the model did not dominate.

The economic warning is decisive: absolute funding compressed sharply after the rule change. For example, NVDA was predicted at about **8.06%** annualized on Dec 10 but realized only about **1.67%** in the partial week. Cross-sectional ranking can look good while the actual carry is below the financing+execution threshold. Therefore the mechanism model is currently a better research instrument, not a validated trade signal. A two-hourly reminder now checks whether public Binance archives have caught up so the next mechanism-aware paper decision can be frozen cleanly without editing prior rows.

## Iteration 63 — funding-prediction accuracy is not economic alpha; capacity and financing consume the weekly carry (2026-12-15)

The next falsification step moved beyond rank IC and asked the correct trading question: if the expanding causal ML forecast is converted into a weekly spot-long/perp-short portfolio, does it make money after fixed-quantity price drift, funding, taker-cost assumptions, and financing? The answer is **no, not yet**.

For the production-like liquid universe (median spot volume at least **$100k/hour**, leveraged/inverse symbols excluded), the weekly mechanism-aware ML portfolio made only **+0.027% total** over 15 expanding validation weeks — about **+0.09% annualized**, Sharpe **0.06**. Decomposition:

| component | 15-week portfolio return contribution |
|---|---:|
| funding received | **+1.204%** |
| fixed-quantity spot/perp price residual | +0.122% |
| taker-cost scenario | **-0.455%** |
| financing/opportunity cost at 3.5% annual | **-0.845%** |
| net | **+0.027%** |

The financing-gated version was likewise only **+0.021%** total. Thus the model can rank funding better than chance while still failing as a trading system: the level of realizable funding is too close to financing, and turnover consumes much of the small spread. The base and mechanism portfolios selected the same weekly sets in every week (though sometimes in different rank order), because only about 8–11 production-eligible liquid names exist; therefore this test cannot yet demonstrate incremental economic value from the mechanism features.

Relaxing the liquidity screen did not rescue the strategy. It increased raw funding but increased unstable membership and cost even more:

| median-volume screen | mean replacement turnover | funding | cost | net total | mean thinnest selected volume |
|---|---:|---:|---:|---:|---:|
| $100k/hour | 0.13 | +1.204% | -0.455% | **+0.027%** | $156.6k/hour |
| $10k/hour | 0.65 | +1.921% | -1.540% | **-0.655%** | $13.5k/hour |
| $1k/hour | 0.93 | +2.085% | -2.135% | **-1.182%** | $3.2k/hour |

Capacity is also small even in the “liquid” case. At only **1% participation** in median hourly spot volume, entering one equal-weight leg of a **$100k** portfolio in the thinnest selected name is estimated to take about **8.8 hours** on average; for the $10k and $1k liquidity screens the estimates are about **96** and **502 hours**. Median volume is still not order-book depth, so these are optimistic capacity diagnostics rather than executable guarantees.

Mechanically, the December off-hours coefficient is now represented in causal premium features: raw premium samples inside the approximate Orderbook-EWMA off-hours window are halved after the effective timestamp, and pre-change samples remain unadjusted. With those features the June–November walk-forward headline is rank IC **0.469** versus **0.313** for trailing funding and mean top-five realized funding **+9.90%** versus **+5.34%** annualized. This improves research measurement, but Iteration 63 shows why that is not enough: cross-sectional forecast skill does not imply positive capacity-adjusted, financing-adjusted portfolio profit. The remaining live hypothesis is narrow: long-holding static carry with very low turnover. Weekly ML allocation is rejected as an economic edge.

## Iteration 64 — forward cross-venue paper evidence is now genuinely comparative, but far too short to infer edge (2026-12-15)

The Binance-spot/Hyperliquid-perp forward tracker now has seven immutable hourly decision rows for the frozen primary portfolio. The ex ante liquidity/margin shadow recorded inside those same rows is also replayed causally rather than merely displayed, so the forward experiment now compares two decision policies without retroactively inventing the shadow.

After only ten replay bars, both portfolios are negative primarily because the conservative two-leg entry cost is charged immediately: primary approximately **-0.151%**, liquidity shadow approximately **-0.179%**, with funding contributions still only a few basis points or less. The shadow also started later because it did not exist in the first three immutable rows; treating those missing rows as flat is correct. These numbers are not evidence for or against the carry hypothesis yet — they only confirm that the measurement loop is running honestly. Several days of untouched forward data are needed before even a weak interpretation is possible.

## Iteration 65 — external industry research independently confirms the mechanism and the compression risk (2026-12-15)

Two independent public research sources now triangulate the same mechanism MarketZero is testing:

1. **Talos, “Following the Funding: The Shift Towards the Equity Basis Trade” (Nov 17, 2026)** reports that the top 10 equity perpetuals by open interest averaged about **11% annualized funding** in 2026 versus about **3%** for top crypto perpetuals. It specifically names SK Hynix, Micron and SanDisk as memory/access-demand leaders, reports cross-venue funding spreads around **23%**, and estimates that Binance bStock/perp same-venue net carry for CRCL, SNDK, MU and NVDA was roughly **7–10% annualized** after a 20bp round-trip cost but **before financing costs**. Crucially, Talos also says equity funding cooled/converged toward crypto levels after August and warns that funding can turn quickly.
2. **Kumo Research, “Stock perp funding rates” (Nov 2, 2026)** finds Hyperliquid long stock-perp funding costs averaged about **6.8% annualized** across eight large stocks, with longs paying in **74–91%** of hours. Funding was mostly a weekday phenomenon: about **8.8%** annualized on weekdays versus **1.7%** on weekends. Roughly half of hours sat at the **5.5% annualized base rate**.

This external evidence strengthens the causal interpretation of the structural premium: demand for leveraged 24/7 equity exposure makes longs pay shorts, so a spot-long/perp-short carry structure is economically coherent. It also reconciles the local results. The static August SNDK/MU/CRCL basket had funding of roughly the same magnitude as the published 7–10% annualized examples; the weekly ML allocation diluted that into lower-carry liquid names and then lost most of the remainder to financing and turnover. The published 7–10% “net” carry is **not** directly comparable to investable profit because it excludes financing/opportunity cost, liquidation/margin risk, corporate-action frictions, exact depth, and capacity constraints.

Therefore external research upgrades the hypothesis from “local artifact” to “real structural phenomenon,” but not to validated superintelligence. The same research also explains why the edge is dangerous: capital inflow compresses funding, weekend/off-hours mechanisms reduce realized carry, and high-yield names can reverse quickly. The correct closed-loop objective is now capacity-adjusted, financing-adjusted, forward-verified static carry — not simply maximizing observed funding rank.

## Iteration 66 — transaction-cost hysteresis helps mechanically, but ML still adds no economic increment (2026-12-15)

Transaction-cost research predicts exactly what the local results showed: when each trade pays a spread/fee/impact cost, the optimal controller should not enter and exit at the same threshold. Mean-reversion trading-with-costs literature derives buffer/no-trade regions, and threshold-policy work shows that entry and exit boundaries should differ. A first economically motivated hysteresis controller was therefore tested:

- enter only when predicted annual funding exceeds financing (**3.5%**) + 90-day amortized round-trip cost (**~1.14%**) + **1%** safety margin, about **5.64%**;
- keep existing positions while predicted funding remains above the lower financing floor (**3.5%**), even if their rank ordering moves;
- exit below that floor or when liquidity/contract eligibility fails.

In the 15/16-week expanding liquidation-universe test this improved the economic result from approximately zero to **+0.267% total** (**+0.88% annualized excess-style return**, Sharpe **0.94**) versus the weekly controller's **+0.027%**. Turnover fell from **0.125** to **0.078** replacement fraction, cost from **-0.455%** to **-0.350%**, and financing from **-0.845%** to **-0.526%**. However, the base-feature hysteresis controller made virtually the same result: **+0.271% total**, Sharpe **0.94**. The mechanism-aware ML model therefore still has **no demonstrated economic increment** after portfolio constraints. The positive hysteresis result may reflect structural carry plus cash timing, not machine intelligence.

This is also not a validated edge: the controller was designed after observing turnover failure, the sample is only one market regime, positions remained highly concentrated in a handful of tokenized equities, and no order-book depth/liquidation/corporate-action model is included. It is a better forward-test candidate, not a promotion.

Correction to Iteration 63 after the review-driven final-rebalance fix: liquid-universe results were unchanged because the final portfolio did not change, but relaxed-liquidity results became slightly worse. At $10k/hour the mechanism weekly net was **-0.701%** rather than **-0.655%**; at $1k/hour it was **-1.288%** rather than **-1.182%**. The interpretation is unchanged.

## Iteration 67 — hysteresis is parameter-robust but not superior to simple static carry (2026-12-15)

A 3×3 in-sample robustness grid varied the entry safety margin (**0.5%, 1%, 2% annualized**) and exit floor (**2.5%, 3.5%, 4.5% annualized**), while holding the financing rate and 90-day cost amortization fixed. All nine valid cells were positive, but only modestly: total returns ranged from **+0.177% to +0.280%** over the short test, annualized simple returns from **+0.58% to +0.92%**, and Sharpe from **0.62 to 0.96**. Lower exit floors and higher entry thresholds often produced identical selections because realized forecasts were far apart, so these are not independent evidence samples.

The more important falsification is comparative: over the same Aug 12–Dec 1 window, the simple frozen stock-only top-three basket (`SNDK`, `MU`, `CRCL`) earned **+1.151%** (Sharpe **1.60**), versus roughly **+0.27%** for hysteresis. Hysteresis therefore repaired the dynamic controller's turnover losses but did not beat the simplest low-turnover structural-carry baseline. The best current hypothesis remains **structural capacity-constrained funding carry**, not ML allocation skill. This still requires forward evidence because the static basket is concentrated, the sample is one regime, and displayed-book capacity/corporate-action/margin risk are not fully modeled.

Review-driven correctness fixes in this round also matter: all-cash allocation schedules now produce explicit zero-return metrics instead of disappearing, and impact-adjusted forward replay refuses to price a full order from incomplete visible-book coverage rather than silently using a partial-fill average.

## Iteration 68 — margin capital and liquidation stress compress the carry further (2026-12-15)

Hyperliquid's documented margin rules confirm that initial margin is `notional / leverage`, while maintenance margin at maximum leverage is half the corresponding maximum-leverage initial rate. A cross-venue bStock/perp carry position therefore cannot be evaluated on pair notional alone: the Binance spot leg uses full cash, and separate Hyperliquid margin must also be funded. Off-venue bStock collateral does not automatically support the perpetual margin.

The first liquidation-buffer diagnostic compares adverse 24h spot/perp basis moves with isolated margin buffer. For ordinary primary names the short-sample maximum adverse move used only **7–16%** of the 10x isolated buffer, but SOXS used **191%** — meaning a maximum-leverage isolated SOXS carry position would not have survived the observed sample. Even at 5x, SOXS used **64%** of buffer. This validates the capacity/liquidity shadow's exclusion of SOXS and shows that the frozen primary basket contains a non-trivial tail-risk instrument.

A simple capital-aware breakeven calculation for the strong static names (`SNDK`, `MU`, `CRCL`) also weakens the economic case. Using their observed entry book impact, 90-day cost amortization, 3.5% financing/opportunity cost on spot cash **plus** margin capital, and assuming current trailing funding near 7.4% persists, expected excess carry before basis-price noise is only about:

| leverage | SNDK | MU | CRCL |
|---|---:|---:|---:|
| 10x | 2.06%/yr | 2.15%/yr | 1.86%/yr |
| 5x | 1.71%/yr | 1.80%/yr | 1.51%/yr |
| 3x | 1.25%/yr | 1.33%/yr | 1.05%/yr |

These are not validated expected profits: funding can compress, basis noise can dominate several percent of carry, corporate actions can force adverse exits, and the margin calculation excludes liquidation fees/tiering/oracle gaps. The correct economic statement is now narrower: a small, capacity-constrained structural carry premium may exist, but after realistic capital and risk haircuts it is far from superintelligence-sized edge.

## Iteration 69 — independent funding-arbitrage research confirms capacity/liquidation are the real frontier (2026-12-15)

A 2026 external preregistered cross-exchange funding-arbitrage study is directly relevant even though it tested crypto perp-perp spreads rather than equity spot/perp carry. It found large headline returns on Hyperliquid+dYdX, but concluded the strategy was **not investable**: capacity was only about **$8k**, a 5% liquidation penalty reduced the result enough to fail its gate, and “without topping up margin across chains” the return was deeply negative. A placebo using 30–60-day delayed signals still earned much of the return, meaning the phenomenon was a slow structural venue gap rather than fresh predictive intelligence. In liquid-market follow-ups, **0 of 14** additional exchange pairs passed its net-return/t-stat gate.

That external evidence validates the present research design in three ways:

1. margin top-up and liquidation stress are first-order parts of the alpha, not risk footnotes;
2. delayed/placebo controls are necessary before calling any funding model predictive;
3. order-book/Open-Interest capacity must be part of the selection rule, not a postscript.

A live displayed-book capacity snapshot for the cross-venue equity basket is more encouraging than the crypto-perp study but still finite. At a **$12.5k** leg, SNDK/MU/CRCL/NVDA/SOXS were all visible-book complete with two-leg impact roughly **1.5–7.3bps**. At **$100k**, NVDA remained cheap (**~3.8bps**), MU/SNDK were moderate (**~12.4/15.5bps**), CRCL's Hyperliquid visible book became incomplete (**~20.7bps** on the visible part), and SOXS's spot leg became incomplete (**~17.4bps** visible). Current HL open interest is large for NVDA/MU/SNDK/CRCL but only about **$3.6m** for SOXS. This reinforces the same conclusion from a different angle: the equity carry phenomenon appears real, but investable capacity and tail risk define the edge more than forecast sophistication.

## Iteration 70 — delayed-signal placebo confirms slow structural carry, not timing intelligence (2026-12-15)

Following the external funding-arbitrage placebo design, the same-venue allocation test was rerun with the funding ranking deliberately delayed by **30 days**. The stale static stock-only top-three basket (`CRCL`, `SPCX`, `MU`) still earned **+0.929%** over the four-month test (Sharpe **1.13**), versus **+1.336%** for the current static basket (`SNDK`, `MU`, `CRCL`). Its funding cash was nearly as large (**+2.40%** versus **+2.59%**), but price noise was slightly negative rather than positive. The 30-day-delayed weekly controller remained deeply negative (**-2.077%**) because turnover costs dominated.

Interpretation: most of the reliable component is slow, persistent funding carry; very little is evidence of fresh prediction or intelligent timing. This is consistent with the external cross-venue study's placebo result. It does **not** make the trade investable by itself: financing, margin capital, execution capacity, corporate actions, liquidation reserve, and funding compression still determine whether the thin residual spread survives. It does further downgrade the “superintelligence” claim — the best evidence currently supports a structural risk/capacity premium, while ML/timing additions have not yet beaten simple low-turnover capture of that premium.

A new forward **net-capacity shadow** has therefore been frozen into the Binance/Hyperliquid paper tracker design. It ranks only cross-margin-eligible, visible-book-complete pairs by trailing funding minus financing on spot plus prudent margin capital, amortized round-trip fee+displayed impact, and a 1% safety margin. It assumes a maximum leverage cap of 5x rather than maximum venue leverage. At the latest pre-launch snapshot it would select only five positive-net names (`NVDA`, `MU`, `GOOGL`, `CRCL`, `SNDK`) rather than filling all eight slots with negative-net carry. This is a cleaner forward hypothesis, not a validated result.

## Archive watch — 2026-12-15 07:00 UTC

The scheduled lightweight availability check found that Binance daily futures `klines` and `premiumIndexKlines` archives for both 2026-12-14 and 2026-12-15 still return **404** for NVDAUSDT. The same-venue forward replay therefore remains delayed-archive-only, no new funding-forecast shadow was frozen, and the recurring archive reminder remains active.

## Iteration 71 — first net-capacity shadow decision; external price-discovery research constrains the next hypothesis (2026-12-15)

The first immutable `net_capacity_shadow` row was written for the 2026-12-15 07:00 UTC boundary at 07:01:22 UTC. It selected only positive net-carry names after financing, amortized entry cost, a 1% safety margin, visible-book completeness, cross-margin eligibility, and a 5x leverage cap: CRCL, GOOGL, MU, NVDA, and SNDK at 12.5% target weight each. This is prospective evidence collection, not a validated edge.

The ex-ante net-carry decomposition showed why most candidates were rejected. Annualized trailing funding was high for NVDA (10.182%) but only about 3.536-7.376% for the others; after 4.2% financing plus 1.369-1.702% amortized round-trip cost, only NVDA retained a large positive margin (3.690%/yr), while MU/GOOGL/CRCL/SNDK were marginal (0.375-0.667%/yr). INTC, TSLA, SKHY, and SPCX were negative. Estimated first-entry two-leg impact was small in displayed-book terms (1.43-6.48bps), but the economic bottleneck is financing plus horizon amortization, not the visible spread alone.

External research now sharply constrains the next broad hypothesis. The 2026 arXiv study *Price Discovery around Stock Market Reopenings* reports that weekend equity-perpetual returns contain real reopening information, but most incremental explanatory power disappears once early overnight stock prices are observed; conditional on returns five minutes before the regular open, the remaining opening effect is statistically equivalent to roughly ±10bps per 1% perpetual return. Thus 24/7 stock-perp prices are informative price-discovery infrastructure, but not automatically tradable directional alpha. Any future overnight/reopening signal must be evaluated after execution latency, costs, and contemporaneous market information — not treated as evidence of machine intelligence merely because it predicts reopening prices.

## Iteration 72 — cross-venue perpetual funding-spread arbitrage is externally plausible but locally fails after capital cost (2026-12-15)

External research sharpened the carry hypothesis. Talos reports that equity perps paid much higher funding than crypto in 2026, that same-stock funding spreads across venues were wide, and that Binance bStock/perp same-venue carry would have earned roughly 7-10% annualized before financing. This independently confirms the structural funding-premium mechanism, but it also emphasizes compression: the premium has been narrowing as more capital enters. Talos's overnight-session study further weakens the simple directional “own stocks overnight” idea: overnight equity-perp returns were positive, especially semiconductors, but funding absorbed most of the gap before slippage. These results favor financing-aware carry research over naive directional session timing.

A new delayed-archive validator (`scripts/validate_binance_hl_crossvenue_spread.py`) tested the more capital-efficient cross-venue perp-perp version: long the lower-funding venue's equity perp and short the higher-funding venue's perp, with no spot leg. The replay uses fixed quantities, exact hourly/8h funding settlement allocation, 4bps Binance plus 4.5bps Hyperliquid taker cost on entry and exit, and a 3.5% annual opportunity cost on isolated initial margin at both venues. It does not claim to model liquidation transfers or corporate actions.

The hypothesis was rejected for portfolio use in the current sample. For a 30-day causal training window, train/realized spread correlation was only 0.184, mean directional realized spread was 0.489%/yr, and only 2 of 14 pairs had positive total return. The causal top-1 portfolio (MSTR) earned 1.19% annualized with Sharpe 0.20; top-3 lost 0.62% annualized and top-5 lost 2.79% annualized. Even at 10x leverage, where financing falls because less margin capital is assumed, top-3 was only 0.08% annualized and top-5 remained negative. A 7-day window looked better only because the leveraged/inverse SOXS artifact dominated top-1; it did not survive broader baskets or longer windows.

Conclusion: cross-venue funding fragmentation is real, but in the available Oct-Dec overlap the spread is too unstable and too compressed to overcome margin opportunity cost plus conservative execution cost. This is not validated edge. The result also strengthens the priority of same-venue Binance reconstruction once archives catch up, because same-venue margin/collateral treatment may be more favorable than fragmented cross-venue margin.

Correction within Iteration 72: the first version of the cross-venue spread validator accidentally trained each later-listed pair from its own first timestamp, which let SOXS dominate the 7-day window over a noncomparable period. After enforcing one common train boundary, SOXS is correctly excluded for insufficient trailing history. The corrected 7-day causal portfolios are also weak: top-1 SOXL loses 2.66% annualized, top-3 loses 0.10%, and top-5 loses 0.37%. Thus there is no residual positive cross-venue portfolio result in any robust window; only isolated single-name MSTR results are mildly positive in some windows.

Second correction within Iteration 72: SNDK is now excluded because its 8-for-1 unit rebase is a known corporate-action artifact, and SOXL/SOXS are excluded as leveraged/inverse products rather than ordinary single-stock perps. On the cleaner 12-name production universe, the evidence is still not promotable: train/realized correlation is only 0.203 for the 30-day window, mean directional realized spread is 0.783%/yr, and only 2/12 pairs are positive after cost/financing. The shorter 7/14-day windows are positive only in concentrated top-1/top-3 baskets dominated by MSTR/MRVL/TSLA (at best 1.24-2.31% annualized before any liquidation reserve), while 21/30-day top-3 and nearly all top-5 portfolios are negative. Thus cross-venue perp-perp funding spread remains a marginal single-name research observation, not a validated portfolio edge.

Third correction within Iteration 72: Devin Review correctly identified that the first validator still allocated Binance funding across eight hourly bars, allowed settlement-at-entry leakage, ranked using future coverage, undercharged financing across gaps, charged exits at entry notional, and omitted entry cost from drawdown. The validator was rewritten as an event-exact fixed-quantity replay: full funding cash flows occur only at exact settlement timestamps, training uses only settlements strictly before a common entry boundary, financing accrues by elapsed hours, exit costs use actual terminal notionals, and drawdown includes starting capital. Sparse no-trade price hours are forward-filled only as marks, while pairs with incomplete funding coverage are rejected; SPCX now fails that stricter Binance coverage check, leaving 11 clean ordinary production pairs.

The exact settlement replay does not rescue the hypothesis. For the 30-day causal window, train/realized correlation is 0.345 and mean directional realized spread is 1.13%/yr, but only 2/11 pairs are positive after cost/financing. Top-1 MSTR is 1.53% annualized (Sharpe 0.24), top-3 is -0.29%, and top-5 is -2.27%. Shorter windows remain positive mainly through concentration in MSTR/MRVL/TSLA (7-day top-1 2.47% annualized, top-3 1.36%), while robust portfolio evidence is absent. Leverage sensitivity does not create a portfolio edge either: at 10x the 30-day top-3 is only 0.41% annualized and top-5 remains -1.57%. Cross-venue perp-perp funding spread therefore remains a marginal single-name research observation, not validated superintelligence.

Archive watch — 2026-12-15 07:38 UTC: the lightweight check still returns 404 for 2026-12-14 and 2026-12-15 Binance daily NVDAUSDT futures `klines` and `premiumIndexKlines`, so the same-venue replay and funding-forecast freeze remain archive-limited and the recurring reminder stays active.

Fourth correction within Iteration 72: a second review round found subtler causality problems even in the event-exact validator. The replay could book funding settling exactly at entry, future funding gaps could remove a pair before ranking, late split notices could retroactively alter selection, one venue's missing candle could erase the other venue's observed close, and a trade could be sized from stale entry prices. The validator is now stricter: per-venue marks are forward-filled independently with observation flags; pre-entry funding coverage determines causal eligibility; post-entry funding gaps censor the replay without changing rank; entries require observed prices on both venues; entry-boundary funding is not booked; and split-affected positions are forced to cash before the adjustment instead of being retroactively removed. This is still an approximation, not a complete corporate-action or liquidation model.

The causalized result is even less supportive. On the 30-day window, 12 pairs are evaluable (SPCX lacks sufficient causal pre-entry funding coverage), train/realized correlation is 0.357, mean directional realized spread falls to 0.682%/yr, and only 2/12 pairs are positive after costs/financing. Top-1 MSTR is 1.43% annualized (Sharpe 0.23), top-3 is -0.34%, and top-5 is -2.30%. SNDK is now causally included but forcibly exited before its unit rebase; it loses -1.96% before going to cash, reinforcing why corporate-action risk cannot be treated as a footnote. At 10x leverage, 30-day top-3 is only 0.36% annualized and top-5 remains -1.60%. The cross-venue perp-perp funding-spread hypothesis is therefore rejected as a portfolio edge under the stricter causal standard.

## Iteration 73 — isolated-margin stress simulator shows the frozen basket is not robust at 5x (2026-12-15)

The basis-shock diagnostic was upgraded into an explicit isolated-margin stress replay for the short Hyperliquid leg. Per unit initial perp notional it starts with `1/leverage` isolated margin, subtracts the 4.5bps entry taker fee, credits/debits exact archived hourly funding at settlement, marks the short with hourly closes as an oracle proxy, and liquidates when account equity falls to the approximate maintenance requirement (`0.5 / max_leverage` times current notional). It still excludes margin tiers, oracle discontinuities, corporate-action rebasing, liquidation penalties/recovery, auto-deleveraging, and transfer latency. Most importantly, the off-venue Binance bStock leg cannot automatically top up the Hyperliquid margin account.

The stress test is deliberately severe because it assumes the current frozen basket had been held since the start of the October sample; it is not a forward entry-date liquidation probability. Even so, the result is decisive for risk design. At **10x**, historical liquidation occurs in **5 of 8** basket names: CRCL, LITE, MRVL, NVDA, and SOXS. At **5x**, LITE and SOXS still liquidate; LITE's maximum adverse underlying move is about **16.6%** and SOXS's about **18.5%**. At **3x**, none of the eight names liquidates in the sample, but minimum margin ratio is only about **2.47** and the model still excludes the worst microstructure/oracle risks. GOOGL appears safer partly because its maximum leverage metadata is higher, which lowers the modeled maintenance-rate floor; that is not necessarily economic safety.

Positive funding materially delays liquidation — for example CRCL/MU/NVDA earn roughly **1.1–1.4%** of initial notional in funding over the sample — but does not eliminate the short-leg margin spiral. This closes a major validation gap: a theoretically hedged carry trade can be forcibly closed on one venue even while the combined spot/perp economic position is approximately hedged. Consequently, the existing frozen primary basket is **not robust at the previously assumed 5x cap** without active margin top-up, lower leverage, deeper buffers, or exclusion of high-beta/leveraged names. Any positive carry estimate that ignores liquidation risk is not investable evidence.

Forward observation at 08:00 UTC: the second immutable `net_capacity_shadow` row was written at 08:01:14. MU fell out of the shadow not because its displayed book deteriorated — its two-leg visible-book entry cost actually improved from about 4.06bps to 3.36bps — but because the latest public data/metadata snapshot was incomplete (`MU` disappeared from the complete-pair/trailing-funding/metadata inputs for that hour). This exposes a horizon inconsistency in the current shadow: it amortizes round-trip cost as if positions are held for 90 days, yet can exit on one-hour transient data gaps. The row is immutable and will not be rewritten; the correct next iteration is a separate hysteresis/margin-hardened challenger that distinguishes entry capacity from reasons to exit an already-open position and uses a lower leverage cap informed by the liquidation stress test.

### Forward shadow iteration: margin-hardened hysteresis (2026-12-15 08:25 UTC)

Added a new immutable research-only shadow (`net_margin_hardened_shadow`) to the Binance/Hyperliquid carry paper daemon after observing that the net-capacity shadow can enter/exit positions from transient missing inputs while amortizing entry cost over 90 days. The new shadow uses 3x leverage cap, positive-only entry, an exit floor below zero, and a limited missing-input carry-forward window. Existing positions may remain active through brief data gaps, but are forced flat after persistent inability to score/monitor inputs. This is a cleaner forward falsification design, not evidence of edge: liquidation penalties, top-up policy, exact oracle discontinuities, and executable exit liquidity remain unresolved. First immutable rows can only begin at a fresh boundary after commit `ba79675`; earlier rows intentionally do not contain this portfolio.

### Review correction: hysteresis input integrity (2026-12-15 08:15 UTC)

Devin Review exposed two correctness flaws in the first margin-hardened shadow implementation. First, the entry-impact cap removed scores entirely, which could prevent an existing position from evaluating the negative-carry exit rule; scores are now retained for monitoring while `entry_impact_allowed` blocks only new entries. Second, a stalled funding feed could leave an old finite trailing mean looking current; trailing funding is now missing when the newest causal settlement is more than two hours old. Both fixes are pushed in `a105de4` and `d143fc5`; full tests pass and the daemon was restarted. These are measurement/execution-control corrections, not evidence of alpha.

### Binance archive watch (2026-12-15 09:02 UTC)

Lightweight availability check: 2026-12-14 NVDAUSDT premiumIndexKlines is now present (HTTP 200), but the matching 2026-12-14 futures klines archive is still unpublished (HTTP 404), and both 2026-12-15 archives remain unavailable. Because the paired futures klines are incomplete, no reconstruction/replay/freeze update was run and the recurring archive reminder remains active.

### Forward margin-risk validation loop (2026-12-15 09:30 UTC)

The first immutable `net_margin_hardened_shadow` row was written at the fresh 09:00 UTC boundary. Because the 3x leverage cap makes financing cost conservative, only MU and NVDA passed positive fully costed entry; the other candidates were either negative after cost or below the safety margin. This is exactly the kind of sparse selection expected from the hardened shadow, not evidence of alpha.

A new forward isolated-margin replay harness was added on a post-merge branch. It reconstructs episodes only after immutable rows become observable, uses exact archived funding cash, censors missing settlements rather than treating them as zero, and stress-replays the isolated short-perp margin account separately from the off-venue spot leg. This addresses the key economic gap that market-neutral portfolio PnL can hide a margin liquidation when no automatic top-up exists. The first live forward episode cannot be evaluated until the next executable candle boundary because the replay correctly waits for post-observation fills.

### Review correction: forward margin replay integrity (2026-12-15 09:35 UTC)

The first forward-margin implementation was hardened after review before being trusted: candle gaps now censor liquidation verdicts instead of misdating prices, blank funding rows remain missing rather than observed zero, reopened episodes use their own recorded entry impact, and positions are not assumed to close inside unobserved price gaps. The margin-risk runner is now active alongside the paper daemon and writes `artifacts/research_loop/forward_margin_risk.json` every five minutes. These are validation-integrity fixes only; no edge has been validated.

### External mechanism research: trade[XYZ] funding and liquidation structure (2026-12-15 09:45 UTC)

Official trade[XYZ] documentation materially sharpens the carry hypothesis. XYZ funding is hourly, but HyperCore first computes an eight-hour rate. Current equity markets use the standard `r = 0.01%` eight-hour interest input, apply a market multiplier of `0.5`, and pay one eighth hourly. Therefore even a zero premium implies a structural positive funding baseline of `0.0001 * 0.5 / 8 = 0.00000625` per hour, approximately **5.475% annualized**, paid by longs to shorts before any sentiment/positioning premium. This explains why the observed trailing funding cluster around 7-10% is not itself machine intelligence: much of it is a mechanical leverage/carry transfer. The economically important question is whether scarce arbitrage capital and risk premia allow that transfer to persist after financing, liquidation, execution, and capacity constraints.

The same documentation corrects the liquidation model boundary conditions: XYZ margin is linear USDC, funding notional uses the oracle price rather than mark price, liquidation uses the XYZ Relayer Mark, normal isolated margin can be topped up but strict/isolated-only margin cannot be removed, backstop liquidation can transfer positions without returning maintenance margin, and discovery bounds can prevent liquidation while the liquidation price lies outside active bounds. Equity markets such as NVDA/MU are listed as cross-margin capable at 10x with ±10% instantaneous discovery bounds and one re-anchor, but the exact reference/re-anchor state is not in the public candle archive. Consequently the current forward margin replay remains a conservative hourly-close proxy, not an exact liquidation simulator.

Quantitatively, at the 09:00 UTC margin-hardened row the structural zero-premium baseline was about 5.475%/yr. Excess trailing funding over that baseline was NVDA +4.73%/yr, MU +1.90%, CRCL +1.89%, SNDK +1.79%, and GOOGL +1.66%. After financing, amortized visible-book cost, and the 1% safety margin, only NVDA had a robust positive margin (+3.03%/yr); MU was effectively razor-thin (+0.018%/yr), while GOOGL/CRCL/SNDK were already negative. This decomposition is a sharper falsification target than raw funding: the strategy is not merely harvesting a mechanical baseline, it needs persistent excess premium large enough to overcome capital and execution drag.

A first local decomposition check reinforces both sides of the hypothesis. Across the 15-name HL overlap panel, daily excess-over-baseline rank persistence is nontrivial: Spearman rank correlation between trailing 14-day mean excess and the following 7-day mean is about **0.357** (56 overlapping observations). This is a real mechanism-consistent signal worth forward-testing. But it is weak, overlapping, cross-sectionally small, and nowhere near sufficient after multiple-testing/capacity/liquidation adjustments. Recent 14-day excess estimates also show compression and instability: NVDA +4.7%/yr and MU +1.9%, while TSLA/SPCX/SKHY/SOXL are negative or unstable. Thus structural baseline explains the positive funding level, but only noisy excess ranking can possibly justify active selection.

A simple boundary calculation explains why the leverage cap matters more than another small alpha feature. For a 10x-max asset, maintenance margin is approximately 5% of current notional. Ignoring funding and using roughly 8.5bps entry fee+impact, a short opened at 5x is liquidated after only about **14.2%** adverse price movement; at 3x the boundary widens to about **26.9%**. Positive funding and unrealized spot-leg gains do not automatically prevent this because the spot leg is off-venue. Since single equities can gap double digits overnight, the 5x capacity shadow has materially different tail risk from the 3x margin-hardened shadow even when their expected carry differs only slightly.

A metadata audit exposed another validation gap: Hyperliquid's public `metaAndAssetCtxs` response for `xyz:NVDA`/`xyz:MU` exposes max leverage and margin table id but **not** margin mode. The current selector's cross-margin check therefore passes `None` as if eligible rather than verifying cross capability. The official specification index currently lists NVDA/MU as Cross Margin, so the 09:00 positions are not contradicted by the docs, but the live selector is relying on missing metadata rather than an authoritative parsed source. This must be corrected before treating the shadow as executable: either parse and snapshot the official specification table causally or treat unknown margin mode as ineligible for the stricter shadow.

Financing sensitivity at the same row is severe. Using the recorded trailing funding, leverage, visible-book cost, and 1% safety margin, positive net candidates are: at 0% financing nine names led by NVDA +7.7%/yr; at 3.5% only NVDA +3.03% and razor-thin MU +0.02%; at 5% only NVDA +1.03%; at 8% none. Thus the apparent carry is primarily a cost-of-capital spread, not a robust forecasting anomaly. Any credible superintelligence claim must first prove cheap stable financing/capacity and persistent excess premium; otherwise the correct paper-trading decision is usually cash.

### 2026-12-15 10:00 UTC forward evidence and execution-boundary correction

The first strict-specification immutable margin-hardened row is now recorded. It keeps MU/NVDA and adds SNDK because the official specification snapshot verifies all three as Cross Margin; AMD/SOXL and several other names are explicitly Normal Isolated and are now rejected rather than silently treated as eligible. Fully costed positive scores at the row were NVDA +3.28%/yr, SNDK +0.21%/yr, and MU +0.06%/yr. SNDK's current forecast funding rate was only about 2.0%/yr versus its trailing 7.26%/yr, so the entry is explicitly a trailing/hysteresis experiment, not evidence of forecast intelligence.

A causality/monitoring bug was also found and fixed in the margin replay: execution context was keyed to candle-open timestamps, so a completed execution close was not representable until the next candle-open row appeared in cache. The context is now aligned to exact candle-close execution boundaries. The first two forward isolated-margin episodes (MU and NVDA, activated at the 10:00 UTC close) are therefore evaluable immediately. At entry their initial margin ratio was about 6.66 and neither was liquidated; this is only the initial collateral ratio before any adverse move, not evidence of safety. These fixes are pushed to [PR #22](https://github.com/rexonce/marketzero/pull/22).

### Cross-margin and oracle/mark replay upgrade

Official Hyperliquid/trade[XYZ] documentation changes the margin interpretation materially. Cross positions are liquidated when total account value falls below maintenance across the shared account; isolated positions are separate. Backstop liquidation applies only to cross-enabled assets and can transfer all cross positions/cross margin, while normal-isolated assets do not share collateral. This makes the newly enforced specification parsing economically important, not just metadata hygiene.

The forward replay in [PR #22](https://github.com/rexonce/marketzero/pull/22) now reports both isolated margin episodes and shared cross-margin bounds under two explicit collateral policies: capital-efficient withdrawal to Hyperliquid's transfer requirement and full collateral retention. It also separates three prices that were previously conflated: candle close as execution proxy, XYZ Relayer Mark for liquidation/margining, and oracle price for funding notional. Forward-recorded five-minute oracle/mark snapshots are used when causally available after the boundary, with the snapshot lag recorded; otherwise the replay falls back to candle closes.

This distinction is not cosmetic. At the 10:00 UTC row the candle close differed from the contemporaneous mark/oracle by roughly 25-60bps on MU/SNDK/NVDA. Initial forward output: MU/NVDA isolated episodes active, no liquidation, isolated minimum margin ratio about 6.70; shared cross margin required about 0.0829 of paper equity as Hyperliquid collateral for the initial 0.25 total short-perp notional, also with no liquidation. These are one-boundary diagnostics only.

Discovery-bound research further qualifies liquidation risk. For 10x assets the instantaneous bound is ±10%, and one upward/downward re-anchor permits roughly +21%/-19% total internal-session discovery range. A 3x isolated/cross short liquidation threshold around +27% therefore cannot be reached inside a single fully internal-session ratchet path if entry is near the reference; however external-session reopening can re-anchor risk discontinuously, so this is a liquidation pause/nonlinear path dependency, not safety. Exact session-aware discovery-bound state is still missing from the replay.

## Iteration 73 — OKX/Hyperliquid perp-perp carry is positive but transfer/liquidation constrained (2026-12-15)

A new historical reconstruction used realized OKX equity-perp funding history, archived hourly Hyperliquid funding, and aligned event-close prices for the 12 cleaner overlap names (excluding SNDK after its rebase and leveraged/inverse SOXL/SOXS). Over the common 2026-10-01 to 2026-12-14 window, a static equal-weight long-OKX/perp + short-Hyperliquid/perp basket earned approximately **0.438% per unit of leg notional before cost** and **0.288% after a 4.5bps per-leg entry/exit cost**. At an idealized 5x margin assumption this is about **3.6% annualized on posted margin**, before financing/opportunity cost and before liquidation reserves. The result is concentrated: MSTR, TSLA, MRVL, LITE, and SPCX are positive, while NVDA and INTC are negative after cost. This is a structural-carry lead, not evidence of predictive superintelligence.

The margin stress diagnostic is more important than the positive carry. Because the long and short legs are on different venues, profits on one side do not automatically collateralize losses on the other. Even on coarse 8h event closes with a simplified 5% maintenance floor, **9 of 12 pair legs would breach liquidation at 3x** and **12 of 12 at 5x/10x** without transfers or top-ups. Intra-event wicks are not even included, so true risk is worse. Therefore the positive static carry is not executable as a passive high-leverage portfolio; it requires explicit transfer latency, reserve buffers, withdrawal/chain constraints, margin-tier validation, and possibly frequent rebalancing. This independently confirms why external funding-arbitrage research treats liquidation penalty and margin top-up mechanics as first-order terms.

A forward OKX/HL recorder upgrade is now running to close the largest measurement gap: it records both venues' best bid/ask, mid, spread, Hyperliquid-minus-OKX basis, OKX current funding nowcast, realized settled funding, settlement state, and funding timestamps. This allows the next validation to separate funding cash from basis convergence/divergence instead of treating the funding spread as free yield. The crossvenue experiment remains research-only and is not promoted.

### Binance archive catch-up and forecast-shadow freeze (2026-12-15 11:15 UTC)

The recurring archive check finally caught up: 2026-12-14 Binance daily futures `klines` and `premiumIndexKlines` are published, while 2026-12-15 remains correctly unavailable because the day is incomplete. The full 118-symbol overlap universe was updated. All 118 names now have futures candles through the 2026-12-14 23:00 UTC candle-open, reconstructed funding through the 2026-12-15 00:00 UTC settlement, and spot candles through at least 2026-12-15 10:00 UTC. Premium/funding reconstruction completed for all 118 symbols with no downloader errors; most mature contracts have 225 reconstructed 8h funding settlements since 2026-10-01.

`replay_binance_samevenue_forward.py` was rerun. Funding coverage for selection/training is now current through the 2026-12-15 00:00 UTC boundary, but the existing frozen activations at 04:00/05:00/06:00 UTC still cannot be replayed because their execution candles are inside the unfinished 2026-12-15 trading day. The resulting "incomplete frozen-portfolio replay" is therefore expected archive latency, not a missing historical-coverage defect. This distinction matters: the archive is current enough to freeze causally, but not yet current enough to measure those forward entries.

Because coverage was valid, the next immutable mechanism-aware funding-forecast shadow was frozen without editing past rows. At the 2026-12-15 12:00 UTC boundary it selected **NVDA 0.25** and **CRCL 0.25**, leaving **0.50 cash**. The required predicted annual funding threshold was about **5.636%** after financing, amortized cost, and safety margin. Predicted funding was NVDA **7.584%/yr** (net margin +1.949%) and CRCL **6.762%/yr** (net margin +1.126%). GOOGL fell below threshold at 5.20% predicted despite adequate liquidity; ASTS/BMNR were predicted positive but failed liquidity. This is a stricter causal forward test, not evidence that the model is validated.

### External execution research and beta-hedged cross-venue margin loop (2026-12-15)

External funding-arbitrage research independently confirms the central operational constraint found in the local loop: high-Sharpe funding carry is primarily a **margin-transfer and liquidation-risk business**, not a passive yield. The recommended operating principles are maker-illiquid/taker-liquid execution where possible, explicit breakeven measurement in funding intervals, transferring margin from positive-PnL venues to negative-PnL venues, preemptively reducing inventory before liquidation thresholds, and beta-hedging each venue because crash/network-congestion risk can make transfers unavailable exactly when needed.

A first causal portfolio-level test of that beta-hedging idea used SPCX as the index hedge, betas estimated only from the first 14 days of 8h returns, and the 11 ordinary non-index cross-venue stock pairs. The aggregate hedge was small (`h≈0.264` index dollars per stock dollar) because trailing stock/index betas were low, but it materially changed margin survival. Without the hedge, the diversified portfolio's no-transfer cross-margin ratio breached liquidation at 3x on the OKX long leg; with the causal hedge, the 3x portfolio did not breach in the historical sample (minimum ratios roughly OKX 9.7, HL 6.2). At 5x even the hedged portfolio still breached, so beta hedging is not a license for high leverage.

The economic tradeoff is severe. Including hedge funding and proportional entry/exit cost, the hedged 3x portfolio earned only about **0.33% annualized on total cross-venue posted margin** over the 74-day sample, versus an unhedged 3x nominal estimate around **1.83%** that is invalid because it liquidates. At 2x the unhedged diversified portfolio historically survived and earned roughly **1.22% annualized on total cross-venue posted margin**, so the beta hedge behaved like expensive insurance in this sample rather than a return enhancer. This is a useful externally informed risk-control lead, but still not validated alpha: beta estimates are unstable, index funding/execution costs matter, idiosyncratic equity gaps remain unhedged, and transfer latency/capacity are unresolved.

### Cross-venue carry economic falsification and margin-tier measurement (2026-12-15 11:35 UTC)

A correction to the first beta-hedge calculation matters economically: total cross-venue margin is the sum of margin posted on **both** venues. The already-weak hedged 3x result is therefore about **0.33% annualized on total posted margin**, not 0.66%. After skipping the entry-boundary settlement correctly, the broad unhedged basket earns only about **1.21–1.36% annualized before financing** at historically survivable 2–2.25x leverage. Charging a 3.5% financing/opportunity cost makes it negative even before execution cost; the beta-hedged variant is worse because the SPCX hedge is anti-carry. Concentrating in the three highest-spread ordinary names (MSTR/MRVL/LITE) improves the result but still remains negative after financing and liquidates at 3x in the coarse stress test. Therefore the present OKX/Hyperliquid cross-venue carry regime is **not a validated economic edge**; execution improvement alone cannot rescue it unless financing is cheaper, spreads widen, or a safer capital-efficient hedge is found.

The margin-tier audit also sharpened capacity constraints. OKX public tier-1 stock-perp capacity at the live snapshot varied from roughly **$25k SOXL** and **$52k MRVL** to **$164k NVDA**, **$230k INTC**, and **$259k TSLA**; maintenance rates differ by asset (examples around 0.4%, 0.65%, and 1.25%). [PR #25](https://github.com/rexonce/marketzero/pull/25) now records these tier fields ex ante in every forward snapshot. A brief duplicate-recorder operational error created extra staggered snapshots around 11:23–11:25 UTC; the duplicate processes were killed and a single corrected recorder is now running. Future analysis should deduplicate by timestamp/asset rather than treating those rows as independent evidence.

### Updated Binance funding-forecast validation after archive catch-up (2026-12-15 11:45 UTC)

With Dec 14 premium/funding archives included, the weekly causal funding-forecast validation now covers 17 expanding weeks. The mechanism-aware model has mean rank IC **0.471**, versus **0.327** for trailing-14 funding and **0.412** for the base-feature ridge model; the mechanism increment over the base model is only **0.058**. Mean top-5 future funding is **8.89%/yr** for the full model versus **4.95%** for trailing-14 and **6.38%** for the base model. These are still small-sample overlapping statistics and are not promotion evidence.

The post-rule-change week is a warning rather than confirmation. At the 2026-12-02 boundary the model retained positive rank IC (**0.342**) but its top-5 future funding was **negative** (−6.91%/yr), similar to trailing14 (−4.87%/yr). Thus ranking skill may exist while the economically important positive tail compressed below the carry threshold. This strongly supports the current fail-closed financing gate and explains why the frozen shadow correctly holds substantial cash.

## Iteration 74 — same-venue portfolio-margin mechanics are stronger than cross-venue carry; initial negative-balance concern later corrected (2026-12-15)

External official-rule research materially changes the same-venue Binance hypothesis. Binance now allows major bStocks as collateral in Cross Margin and Portfolio Margin. The public collateral table shows ordinary Portfolio-Margin collateral ratios of **60%** for CRCLB/MUB/NVDAB/SNDKB/MSTRB/SPCXB/SKHYB/GOOGLB, **70%** for QQQB, and **50%** for TSLAB/AMDB/INTCB/LITEB/MRVLB. The PM Pro tiered table is even more important for capacity: QQQB plus the high-carry core SPCXB/NVDAB/CRCLB/SNDKB/MUB/MSTRB/GOOGLB/SKHYB are **100% collateralized up to $800k per asset** before tiered haircuts, while TSLAB/INTCB/AMDB/LITEB/MRVLB are **100% up to $200k** in the first tier. Binance also updated the bStock collateral index to 24/7 dynamic pricing, using order-book EWMA and movement caps outside underlying-market hours. This is structurally superior to cross-venue OKX/Hyperliquid carry because the long collateral and short perp can share one unified account instead of requiring slow transfers across venues.

The capital interpretation must be precise. Portfolio Margin reduces liquidation/transfer fragmentation, but it does **not** create free leverage: the spot leg must still be fully paid, and bStock borrowing is not currently supported. Therefore one unit of capital can control at most approximately one unit of hedged notional unless external borrowing is added. The benefit is safety/capital efficiency, not multiplication of notional.

A new scenario validator (`validate_binance_portfolio_margin_carry.py`) now combines fixed-quantity spot/perp paths, asset-specific collateral haircuts, maintenance margin, basis divergence, and negative-USDT-balance interest. Its first result is surprising but logically consistent: ordinary liquidation is not the binding first-order risk at 1x fully paid hedge notional. Under the observed asset-specific collateral ratios and a conservative 5% futures maintenance scenario, rolling 30-day worst minimum uniMMR remained far above the 1.05 liquidation threshold (examples: NVDA **8.16**, CRCL **4.50**, MSTR **4.84**, QQQ **12.52**, TSLA **5.94**, AMD **3.93**, LITE **3.99**). A simplified simultaneous up-move liquidation boundary is about **+122%** for 60% collateral/5% maintenance and **+82%** for 50% collateral/5% maintenance, but only **+43%** under a stressed 40% collateral/10% maintenance scenario. Thus collateral-rate cuts plus volatile upside gaps, not ordinary small price noise, are the real liquidation tail.

**Correction pointer:** the negative-balance interpretation in the next two paragraphs was later found to be too pessimistic because Binance futures wallet balance excludes unrealized PnL. See Iteration 75 for the corrected wallet-cash model. The original paragraphs are retained as part of the falsification trail.

The binding economic cost is instead negative-balance cash drag. Binance Portfolio Margin can charge margin-loan interest when the USDT balance across the unified account is negative above a VIP-specific threshold. This happens when the short perp loses cash in an equity rally: the offsetting gain exists as appreciated bStock collateral, but selling that collateral would disturb the hedge, so the cash-loss leg can still accrue borrow interest. Current public USDT margin borrow rates are about **3.36-3.50% annualized**, far below the punitive illustrative rates in older documentation but still material relative to a 5-8% funding yield. Rolling 30-day stress windows produced worst mean negative-balance fractions up to **34% of notional** for volatile names. At a 3.5% rate the worst annualized drag estimates are approximately **1.20% MSTR**, **1.06% CRCL**, **0.84% LITE/SPCX**, **0.61% MU**, **0.36% NVDA**, **0.32% GOOGL**, and **0.17% QQQ**. Under a 20% rate-spike stress those become roughly **6.85% MSTR**, **6.05% CRCL**, **4.8% LITE/SPCX**, **3.51% MU**, and **2.05% NVDA**. This is a hidden cash-flow cost that simple spot-minus-perp backtests miss. These are standalone per-name stress numbers; a diversified portfolio can offset positive and negative USDT cash across names, so portfolio-level drag must be measured on aggregate cash rather than by summing these standalone drags.

Execution research also cuts both ways. Binance's current promotions make maker fees zero for all bStock spot pairs through 2026-12-31 and zero maker fees for TradFi perps until further notice; regular-user TradFi taker fee is about 4bps before discounts. Updated same-venue validation through 2026-12-14 shows the frozen causal top-8 basket at **+0.596% total / +3.63% annualized / Sharpe 1.97** with a conservative 28bps round trip, versus **+0.836% / +5.09% / Sharpe 2.97** with a 4bps maker-style round trip. However external microstructure research warns that zero maker fees are not free liquidity: zero-fee regimes can widen spreads and reduce depth, and a large crypto-perp fill simulation estimated adverse markout around **-0.39bp on Binance USD-M** even before fees. Maker execution is therefore a plausible cost reducer, not a validated free lunch.

The decisive risk metric remains spot/perp basis volatility. In the updated aligned sample, 8h adverse basis moves at the 99th percentile are roughly **10bp NVDA/GOOGL**, **15-17bp MU/CRCL/INTC**, and **32bp MSTR**, with maxima much larger during stressed/tail intervals. One 8h funding print at 5-8% annualized is only about **0.5-0.7bp**, so basis noise dominates short-horizon funding income by an order of magnitude. The carry can only be evaluated over multi-week persistence and corporate-action-aware holding periods, never from one funding print.

Preliminary cash-buffer sensitivity further sharpens the optimization problem. A 10% USDT buffer reduces worst-window negative-balance drag at the current 3.5% rate from roughly **0.36% to 0.07%** for NVDA, **0.32% to 0.04%** for GOOGL, **0.61% to 0.29%** for MU, and **1.06% to 0.73%** for CRCL. But that buffer also dilutes total capital by about 9.1%, costing roughly 0.6-0.7% annual yield if the hedge itself earns 6-7%. Therefore very large static buffers are not obviously optimal; the correct policy is dynamic and volatility/rate dependent. This is a genuine portfolio-optimization problem, not a simple “hold more cash” rule.

Bottom line: the same-venue Binance structure is now the strongest infrastructure lead because it reduces cross-venue transfer/liquidation fragmentation and benefits from temporary zero maker fees. Yet the edge is still thin structural carry, not superintelligence. The next validation bottleneck is exact forward measurement of maker fill quality, negative-balance interest, collateral-index behavior, corporate-action handling, and dynamic cash-buffer optimization under a unified-margin accounting model.


## Iteration 75 — official wallet accounting falsifies the large negative-balance drag hypothesis (2026-12-15)

External official Binance documentation forced an important correction. Binance futures **wallet balance** is `net transfers + realized PnL + net funding - commissions`; it does **not** include unrealized profit/loss from open positions ([Binance balance definitions](https://www.binance.com/en/blog/futures/457299340443288694), [Portfolio Margin negative-balance rules](https://www.binance.com/en/support/faq/detail/c1df531bb7c44ea2a10919a74fd84f5e)). Portfolio Margin negative-balance interest is assessed from negative wallet/asset balances at 00:00 UTC, whereas uniMMR separately includes unrealized PnL. Therefore the earlier interpretation that an underwater open short automatically accrues negative-balance interest was wrong: unrealized losses can threaten liquidation through uniMMR, but they are not yet wallet debt. Negative-balance interest can still arise from fees, negative funding, gross dividend payments, realized closing losses, liquidation realizes, or transfers.

Re-running the same rolling same-venue stress with wallet-cash semantics changes the result materially. Worst annualized negative-balance drag at the current roughly 3.5% rate falls to approximately **0.023% SKHY**, **0.017% MSTR**, **0.004% CRCL**, **0.0004% NVDA**, **0.0003% QQQ**, and effectively zero for most other names, versus the earlier incorrect 0.2-1.2% estimates. A 2% USDT buffer eliminated the residual drag in the tested rolling windows. This does **not** make the trade riskless: collateral-rate cuts, upside gaps, corporate-action forced reduction, maker adverse selection, execution liquidity, funding compression, and liquidation through uniMMR remain first-order. It does mean negative-balance interest is a smaller cash-management cost, not the central hidden cost previously estimated.

The forward replay model is being corrected accordingly: portfolio-level negative balances now aggregate only realized wallet cashflows across positions, while unified-margin equity still includes unrealized PnL. Dividend handling is also split into gross short-perp cash payments versus net reinvested bStock collateral rather than treating dividends as a single undifferentiated return stream. This is exactly why external documentation research must remain inside the loop: the strongest-looking infrastructure cost was an accounting artifact until the official balance definitions were checked.

## Iteration 76 — maker execution is cheaper than taker but adversely selected, not free (2026-12-15)

The maker-execution bottleneck now has direct Binance equity-perp evidence. Public `aggTrades` archives provide exchange aggressor flags, and public `bookDepth` archives provide depth-band snapshots every 30 seconds. A reproducible validator in [PR #28](https://github.com/rexonce/marketzero/pull/28) measures the standard net entry markout, `side * (future_mid / fill_price - 1)`, where +1 is a passive buy and -1 is a passive sell. Because the archive lacks best bid/ask, the midpoint proxy is the average of volume-weighted executable prices inside the +/-0.2% depth bands; it is center-aligned but not an exact top-of-book quote or queue simulator.

Across 15 Binance equity perpetuals on 2026-12-14, the median symbol's 60-second mean markout was **-0.31bp**, the side-balanced mean was **-0.36bp**, and the notional-weighted mean was **-0.63bp**. The 30-second side-balanced median was **-0.29bp** and the 300-second median was **-0.57bp**, so adverse selection persists beyond the first few seconds. Liquid mega-cap names were better than the high-beta/long-tail names: NVDA was about **-0.15bp** side-balanced at 60 seconds, while LITE/MRVL/TSLA were roughly **-0.75bp to -1.43bp**. SNDK and leveraged SOXL were positive equal-weighted exceptions in this one-day sample, but their notional-weighted values remained negative and one day is not enough for promotion.

External research independently corroborates both the sign and magnitude. The Daru Finance/SSRN crypto-perp study reports 10-second net entry markouts of **-0.39bp on Binance USD-M** for a last-in-queue quoter across 9,983 coin-days and 125.8 million simulated fills; it also warns that the spread capture does not cover post-fill drift on Binance, Bybit, or Hyperliquid. A 2024 Journal of Banking & Finance natural experiment on Binance zero-fee Bitcoin trading similarly finds that zero fees can widen spreads and shallow depth, raising total customer transaction costs despite the nominal fee reduction. This validates the loop's decision not to treat Binance's temporary zero maker fees as free liquidity.

The economic implication is decisive but bounded. A fully maker-style same-venue hedge has roughly four conditional passive fills over entry and exit; using the 60-second side-balanced median as a rough conditional-cost proxy implies about **1.4bp round-trip adverse drag**, or **2.5bp** using the more conservative notional-weighted median. That is far below the conservative **28bp** taker-style round-trip currently used in the funding-carry gate, but it is not zero and excludes queue non-fills, cancellation timing, exact best-touch capture, inventory control, and exit urgency. Therefore maker execution can plausibly move thin funding carry from impossible to measurable, but only if the forward paper system models passive-fill uncertainty rather than simply replacing 28bps with zero. The next implementation step is a cost ladder: conservative taker, conditional maker adverse-selection, and stressed late-fill/forced-exit scenarios.

## Iteration 77 — execution cost is measurable but microstructure alpha is extremely short-lived (2026-12-15)

The same-venue validation now uses an explicit execution-cost ladder instead of a binary taker/maker assumption. For the frozen causal top-8 carry basket through 2026-12-14, the pre-cost funding/price decomposition is unchanged, but net annualized performance varies materially by execution scenario:

| execution scenario | annualized simple return | Sharpe |
|---|---:|---:|
| conservative 28bp taker round trip | **3.63%** | 1.97 |
| measured-maker stress proxy, 2.5bp round trip | **5.18%** | 3.02 |
| stressed 5bp maker round trip | **5.03%** | 2.93 |
| maker entry plus forced taker exit, 17bp round trip | **4.30%** | 2.44 |

This is important but not a breakthrough: patient execution improves thin structural carry by roughly 0.7-1.6% annualized, while financing, funding compression, capacity, corporate actions, and liquidation remain larger constraints. The frozen Dec 15 forecast gate makes the same point. At 28bp it selected only NVDA/CRCL; reducing assumed round-trip cost to 10bp or lower adds GOOGL, but GOOGL's incremental expected net margin is only about **0.3-0.7% annualized**. Thus execution quality matters at the margin, but the dominant gate is still the roughly **4.5% financing+safety hurdle** before execution.

The forward execution recorder was corrected after Binance's official 2026-12-15 websocket migration: `bookTicker` is captured through `wss://fstream.binance.com/public`, while `aggTrade` is captured through `wss://fstream.binance.com/market`. The earlier `fstream.binancefuture.com` testnet-looking endpoint was rejected for research use. A clean production capture began around 13:37 UTC and was upgraded to one-second best-touch sampling around 13:53 UTC. Initial exact best-touch markouts are broadly consistent with adverse selection but remain too short and regime-dependent to estimate magnitude: in the first mixed-frequency sample, the 300-second weighted average net markout was about **-0.76bp**, while 30/60-second values were closer to zero and highly heterogeneous by symbol. These are monitoring diagnostics, not evidence yet.

A second falsification loop tested whether order-flow imbalance itself is a usable predictive signal. Across a 40-file historical aggTrade panel (8 symbols x 5 days), 5-second signed-volume imbalance had median rank IC about **0.051** for the next 5 seconds, decaying to about **0.018** at 30 seconds and **0.006** at 300 seconds. Exact quote-based forward analysis is even more sobering: depth imbalance had a promising median 5-second IC around **0.14** in the first small sample, but aggressor imbalance was only about **0.02**, unstable at longer horizons, and volume-intensity correlations are likely volatility/regime artifacts rather than directional alpha. This exactly matches external microstructure literature: Kolm's 2023 deep-order-flow study finds real predictability but an effective horizon of only about two average price changes, and the 2025 Market Maker's Dilemma experiment documents the fill-probability/post-fill-return adverse-selection trade-off. The correct conclusion is not “HFT alpha found”; it is that execution timing must be modeled as a short-horizon adverse-selection problem.

The forward cross-venue analyzer was also hardened and now separates raw visible-book cost from an adverse basis-convergence stress. In the first 14 hours of OKX/Hyperliquid snapshots, stable negative funding spreads persisted for SPCX/MU and several other names. Raw visible-book breakeven was approximately **1.7 days SPCX** and **2.3 days MU**, but if the currently negative cross-venue basis fully converges against the carry direction, conservative breakeven rises to roughly **9-10 days**. Importantly, the observed basis is persistently negative and oscillating rather than rapidly converging; therefore neither the raw nor full-convergence number is the correct universal cost. The forward decision at the 24h reminder must be based on measured basis dynamics, sign stability, complete-book capacity, transfer/liquidation reserves, and not funding spread alone.

Active implementation consequence: [PR #28](https://github.com/rexonce/marketzero/pull/28) now contains the exact stream analyzer, receipt-time-causal order-flow validation, opening-window censorship, the same-venue execution-cost ladder, and optional partial-depth capture. [PR #25](https://github.com/rexonce/marketzero/pull/25) contains the hardened cross-venue forward analyzer. Everything remains research-only; no validated superintelligence or live-trading authorization exists.

## Iteration 78 — causal deep order-flow validation harness and recorder persistence (2026-12-15)

[PR #28](https://github.com/rexonce/marketzero/pull/28) merged into `main`, so exact maker execution, receipt-time order-flow validation, depth20 capture, and the execution-cost ladder are now part of the shared baseline rather than an isolated experiment. A new post-merge harness in [PR #29](https://github.com/rexonce/marketzero/pull/29) validates whether nonlinear or regularized ML can exploit those microstructure signals without leakage. It builds causal stationary depth/trade-flow observations, thins them to the prediction horizon, uses signed features only, excludes unsigned spread/raw volume-intensity as volatility-regime proxies, and evaluates expanding chronological folds with purged training windows.

The first Devin Review round correctly found three subtle falsification risks, all fixed before accepting any result: training labels now purge the extra two-second late-quote tolerance in addition to the nominal horizon; quote/trade windows are ordered by receipt time rather than exchange time when websocket arrival order differs; and observation thinning considers only rows complete for the target and signed model features so quiet incomplete quotes cannot displace usable nearby rows. These fixes are scientifically important because microstructure predictability is extremely sensitive to milliseconds and small sample censorship. The first live depth20 capture is still too short for model conclusions; the 16:30 UTC evidence gate remains the correct decision point.

Recorder persistence was also hardened operationally. The VM now has `/home/ubuntu/marketzero_supervisor.sh` in user cron (`*/5` and `@reboot`) to restart research-only data capture and paper daemons after sleep or process exit. This reduces silent evidence gaps, but it is not perfect continuity: startup gaps still exist, commands are frozen to current worktree paths, and immutable forward decisions remain sparse event-driven measurements rather than high-frequency complete fills. Everything remains research-only; no validated superintelligence or live-trading authorization exists.

## Iteration 79 — queue position is the missing execution variable; first passive probes confirm the fill/adverse-selection dilemma (2026-12-15)

External market-microstructure research now directly constrains the execution model. A 2025 Journal of Financial Markets study shows queue position influences adverse-selection risk and inhibits inventory-risk management, with later-queue liquidity providers exposed to crowding-out effects. Queue-valuation research by Moallemi and coauthors shows adverse-selection cost increases with queue position and can be of the same order of magnitude as the bid-ask spread for large-tick assets. A 2025 Management Science queuing-uncertainty model similarly concludes that end-of-queue limit orders can lose money in equilibrium, while a 2024 Deep Hawkes market-making study treats cancellations and queue position as first-order state variables rather than implementation details. Therefore passive execution cannot be validated by markout alone: fill probability, queue priority, cancellation behavior, and missed-trade opportunity cost are inseparable.

The new implementation in [PR #30](https://github.com/rexonce/marketzero/pull/30) converts that literature into a conservative forward test. For each depth20 snapshot it simulates joining the visible best bid/ask behind all displayed size. Aggressive trades through the level consume that queue; a trade through the price implies a fill because the simulated order is not canceled early. This is a lower-bound/end-of-queue model, not exact queue reconstruction: cancellations ahead would improve real fills, while hidden or RPI liquidity could worsen them. This distinction is exactly what external queue-position research says matters.

The first approximately 45 minutes of six-symbol production depth capture produced 888 symmetric passive buy/sell probes with an 88.2% conservative 60-second fill rate after review corrections. Conditional results were adverse: the median across symbol-side buckets was about **-0.78bp net at 30 seconds**, **-0.49bp at 60 seconds**, and **-1.49bp at 300 seconds** for filled orders, while unfilled timeout episodes had median favorable-price movement around **+9.7bp at 30 seconds**, **+13.1bp at 60 seconds**, and **+8.6bp at 300 seconds** in the direction the passive order wanted. This is the market-maker's dilemma in raw form: fills tend to occur when continuing adverse movement makes them costly, while non-fills cluster when price moves away favorably. The long-horizon values are still very noisy and the sample is short, but the evidence already rejects “zero maker fee means free execution.” Execution must be treated as a queue-position/control problem, not merely a fee parameter.

## Iteration 80 — forward funding forecasts are measurable and much better than persistence, but still not alpha by themselves (2026-12-15)

A new harness in [PR #31](https://github.com/rexonce/marketzero/pull/31) now pairs the last strictly pre-boundary OKX `next_funding_rate` forecast with the first post-transition settled funding rate. This is a cleaner causal measurement than trailing-funding persistence because it uses only information publicly visible before settlement and explicitly rejects still-processing rows.

Across the first 551 completed forecast/settlement pairs in the broad 264-symbol equity/commodity recorder, the official forecast had mean absolute error **1.41bp** versus **3.71bp** for prior-settlement persistence; Spearman correlation was **0.889** versus roughly 0.444 Pearson for persistence. Median absolute error was zero because many stock/commodity funding rates are exactly zero, but the 90th percentile error was still **1.95bp** versus **9.54bp** for persistence. In the higher-frequency top100 recorder, forecast MAE was only **0.343bp** with Spearman **0.990**, versus **2.55bp** MAE for persistence.

The economic increment is smaller than the statistical increment. Signed carry using the forecast direction averaged about **3.00bp per funding event** in the broad equity/commodity sample versus **1.55bp** using the prior settlement direction. In the mixed top100 sample it was **6.00bp** versus **5.56bp**, because persistence was already strong in that high-funding subset. These are per-event funding cash measurements before entry/exit cost, financing, liquidity, margin, corporate actions, or capacity. They show that the causal funding input is now measurable and materially better than naive persistence, especially for broad stock/commodity perpetuals. They do **not** show that trading the funding is profitable: the economically relevant comparison is against queue/adverse execution cost and the cost of capital, and current passive-entry evidence shows adverse selection of order 1bp or more. No validated superintelligence or live-trading authorization exists.

## Iteration 81 — spot-leg execution capture begins, with an important identity correction (2026-12-15)

[PR #32](https://github.com/rexonce/marketzero/pull/32) adds live Binance bStock spot execution capture. This matters because the strongest same-venue Portfolio Margin hypothesis is economically impossible to validate from perpetual data alone: the spot leg may be much thinner than the perpetual leg. The recorder now writes all authoritative bStock top-of-book quotes roughly every second and depth-20 snapshots every 30 seconds for the liquid overlap basket.

The first implementation exposed a subtle identity bug: ordinary crypto symbols such as BNBUSDT, TRBUSDT, CKBUSDT, ARBUSDT, and SHIBUSDT also end in `BUSDT`, so a naive suffix classifier mislabels them as tokenized stocks. Binance's public bStock landing page currently lists 125 issued token tickers; the recorder now uses that explicit immutable research universe and stores both the token identifier (for example `NVDAB`) and underlying base (`NVDA`). The previously downloaded 118-symbol archive was checked against this list: all 118 archived bases are valid bStocks, so the carry archive itself was not contaminated by crypto symbols. Seven currently listed bStocks are absent from that archive (`ARTY`, `BB`, `EWZS`, `NU`, `QNT`, `STX`, `USDE`).

The first few minutes of aligned spot/perpetual quotes are exploratory only. Core overlap names showed perpetual mids roughly **5–10bp above** spot mids (SPCX near flat), with visible top-of-book depth often highly asymmetric: NVDA had tens of thousands of dollars visible on both sides, while AMD/TSLA/SOXL displayed only hundreds to a few thousand dollars on some sides. Positive basis also weakly predicted subsequent spot moves in the first minutes, suggesting futures-to-spot latency/lead-lag or mirror timestamp effects rather than a clean arbitrageable spread. This basis therefore cannot yet be treated as excess carry. The next causal test is a formal quote-alignment/latency analysis and conservative two-leg visible-book execution-cost measurement. No validated edge or live-trading authorization exists.

## Iteration 82 — Binance stock-perp funding is not the same structural carry as Hyperliquid (2026-12-15)

Live `markPrice@1s` capture is now running through [PR #33](https://github.com/rexonce/marketzero/pull/33). The first cross-sectional sample is economically informative: at around 15:20 UTC, most tracked equity perpetuals had exactly zero current funding; MRVL was about **0.50bp**, GOOGL **0.86bp**, INTC **0.83bp**, and NVDA **1.34bp** per 8-hour interval. Simple annualization of NVDA is roughly **14.6%**, but this is a changing forecast input, not realized carry.

Official Binance documentation forces an important correction to the research model. For stock-linked TradFi Perps, the interest-rate component is officially **0%**, funding settles every 4 or 8 hours, and the interval does not automatically compress to one hour when caps are hit. Generic Binance funding mechanics use a time-to-funding weighted premium index and a ±5bp clamp/deadband around the interest-rate differential. With zero interest, small positive/negative premium can therefore produce exactly zero funding — matching the live cross-section. This is fundamentally different from the Hyperliquid/trade[XYZ] structural baseline carry documented earlier. Binance positive funding is not free structural yield; it is evidence of persistent long-side/perp premium beyond the deadband, potentially compensation for liquidity, sentiment, squeeze, or index-composition risk.

The index is also not simply the bStock spot price. During regular hours it is built from third-party underlying-equity vendors and can include Binance futures prices; off-hours it transitions to smoothed order-book impact-mid modes. Therefore a long-bStock/short-perp hedge is not a mechanically identical-reference arbitrage. Its live positive basis and funding may partly reflect lead-lag, index composition, session mode, and liquidity rather than harvestable dislocation. The correct next experiment is now clear: use the synchronized spot book, perp book, mark/index, and funding streams to test whether forecast funding remains positive after alignment error, visible two-leg execution cost, and session-mode controls. No validated edge or live-trading authorization exists.

## Iteration 83 — visible-depth cost gates the carry before any intelligence claim (2026-12-15)

The first synchronized spot/perp microstructure run shows why execution must come before alpha claims. At roughly 15:30 UTC, live funding forecasts were stable but small relative to conservative visible-book round-trip cost. NVDA funding was about **1.34bp per 8h** versus approximately **2.94bp** visible round-trip cost at only $1k and **3.53bp** at $10k. GOOGL was about **0.89bp** versus **2.14bp/$1k** and **4.91bp/$10k**. INTC was about **0.74bp** versus **7.56bp/$1k**; CRCL almost zero versus **8.17bp/$1k**. Most other names had exactly zero funding. Thus no single funding event pays for entry plus exit. NVDA/GOOGL would need several consecutive similarly positive settlements with no adverse basis movement; INTC/CRCL are much weaker after cost. This is a necessary capacity gate, not a profitability result.

External research strengthened two risk controls. First, the 2026 equity-perp funding literature confirms that predictable dividends cannot be replicated by continuous premium-index funding: dividend fairness requires a discrete event credit. Binance empirically posts a special negative funding atom `-D/(Mark-D)` around ex-dates, while standard premium-index venues may post none. A long-bStock/short-perp position therefore has dividend timing, tax/net-entitlement, and funding-atom mismatch risk even if price exposure appears hedged. This is not theoretical today: Binance's public notice showed large EWY/EWT/ARTY special distributions processed on 2026-12-15, and EWY was down roughly 16% in the live bStock tape. EWY has now been added to the live mark/depth capture as a corporate-action natural experiment.

Second, 2026 oracle research warns that cross-venue agreement or lead-lag during closed/anchored windows is not necessarily price discovery: derivative self-reference and external anchoring can be observationally equivalent unless disclosure or cash-market reopening breaks the equivalence. This directly cautions against interpreting the first positive spot/perp basis correlations as alpha. Binance's own documentation says the equity-perp index changes calculation mode by session, using external vendors in regular hours and smoothed order-book impact mid in off-hours. Therefore all basis/lead-lag evidence must be segmented by regular, extended, overnight, weekend, and reopening windows before it can be causal.

Current consequence: the strongest same-venue hypothesis is now a *multi-settlement premium-harvest with strict capacity and corporate-action gates*, not structural yield and not demonstrated ML intelligence. No validated edge or live-trading authorization exists.

## Iteration 84 — depth-derived premium validates the funding deadband, but not alpha (2026-12-15)

The first causal depth20 impact-premium reconstruction is a strong mechanism check. Using the documented IMN approximation of $4k and aligning marks strictly by local receipt time, NVDA's median instantaneous funding after the zero-interest ±5bp deadband was about **1.37bp/event**, almost exactly the live stream estimate of **1.35bp/event**. GOOGL was about **1.13bp median instantaneous** versus **0.92bp streamed**. Names whose instantaneous raw premium was usually below 5bp — AMD, MU, TSLA and SNDK — correctly showed exactly zero or near-zero funding. This means depth20 is sufficient to measure the economically relevant impact book at the first leverage tier for the core names, and the deadband is a first-order binding constraint: a persistent positive premium below 5bp produces no funding at all.

The same validation also explains why contemporaneous correlation is not a useful alpha metric. The stream rate is a trailing time-weighted average over roughly eight hours, while depth20 gives instantaneous premium. Short-window correlations can be negative even when the mechanism is correct because the two series are at different timescales. The right use is forward integration: accumulate causally observed premium plus archived earlier premium into a settlement forecast, then compare the final forecast with the realized post-boundary funding rate. That experiment is not yet complete.

Funding archives independently confirm that dividend atoms are economically dominant. Irregular rows at 01:00:01 UTC include COST **-271bp**, SKHY **-118bp**, IBM **-68bp**, GLW **-23bp**, MSFT **-19bp**, AMAT **-15bp**, and MRVL **-21.9bp**. These are not noise: one atom can erase weeks of ordinary positive funding. The exact long-bStock/short-perp carry therefore cannot be validated without a causal corporate-action gate and net-of-withholding dividend accounting. Public bStock documentation confirms dividends are reinvested net of withholding taxes, fees and costs, while the perpetual funding atom is gross, creating a structural drag even when both legs are economically hedged.

Current candidates are in a relatively clean post-dividend window: NVDA and GOOGL recently passed ex-dates, INTC currently has no regular dividend, and MRVL's next announced ex-date is in January. This reduces immediate event risk but does not remove it. No validated edge exists.

## Iteration 85 — apparent basis mean reversion is not yet executable alpha (2026-12-15)

The first synchronized quote sample shows an apparently strong microstructure signal: mid-price spot/perp basis deviations are transient, and current basis has correlations around **0.6–0.7** with near-term spot-minus-perp relative returns. However this is exactly the kind of result that must be treated as an alignment artifact until proven otherwise. The two streams are only paired by integer receipt second, the spot mirror has no exchange timestamp, and most mid-basis fluctuations are only 1–3bp.

Executable top-of-book measurement weakens the result sharply. Conservative fixed-unit round trips that buy spot at ask/short perp at bid and reverse at bid/ask have negative mean and median 10-second returns across core names: NVDA about **-1.78bp mean / -1.65bp median**, GOOGL **-1.00/-1.12**, MU **-2.04/-1.98**, INTC **-5.08/-5.76**, MRVL **-7.15/-7.22**, CRCL **-6.22/-7.20**. Positive fractions are only about 2–18%. Even though entry basis is positively correlated with later relative returns, spread crossing consumes the apparent convergence. This is a useful execution-timing measurement layer, but not an alpha discovery.

The economics therefore remain coherent but restrictive: persistent funding plus favorable entry basis must overcome visible depth impact and dividend/corporate-action drag over multiple settlements. Short-horizon basis convergence alone does not currently clear the cost gate. No validated edge exists.

## Iteration 86 — first live settlement boundary confirms 8h funding, and accounting corrections strengthen but do not validate carry (2026-12-15)

The first live `markPrice@1s` settlement transition was captured cleanly at 16:00 UTC. Immediately before the boundary, final causal funding estimates for the completed interval were approximately **NVDA 1.376bp**, **GOOGL 0.985bp**, **INTC 0.481bp**, **MRVL 0.599bp**, **SNDK 0.053bp**, **CRCL 0.238bp**, and **MU/EWY zero**. At the boundary the next funding timestamp changed from 16:00 UTC to midnight UTC, confirming that the current production interval is **8 hours**, not 1 hour. The funding-rate field does not reset to zero after settlement because it is a rolling time-weighted estimate for the next boundary; therefore post-boundary `r` cannot be interpreted as a fresh independent forecast until enough new premium evidence accumulates.

A separate accounting audit found two material errors in the historical same-venue validation and corrected them in [PR #37](https://github.com/rexonce/marketzero/pull/37). First, recorded negative dividend funding atoms were being counted once as ordinary funding and again through explicit dividend cash-flow logic; they are now classified as `special_fund_event` and excluded from ordinary funding. Second, the hedge had implicitly used inverse-price dollar notionals on both legs. Binance equity perpetuals are unit contracts on the same underlying share, so the correct hedge fixes equal units: `perp_qty = spot_qty`. This removes an unintended residual position whenever spot and perp entry prices differ.

After both corrections, the frozen causal top-8 historical basket improved slightly rather than collapsing: about **+0.61% total / +3.72% annualized / Sharpe 2.01** under a conservative 28bp taker round trip, and **+0.865% / +5.27% / Sharpe 3.08** under a measured 2.5bp maker-cost assumption. Funding contributed about **+0.89%**, price/basis approximately zero, and explicit dividend leakage only about **-0.024bp** over the test window. This is stronger internal evidence that the positive carry was not created by dividend double-counting. It is still not validated alpha: the window is short, December premium compression remains a risk, corporate-action exposure is sparse but potentially huge, live execution evidence is still being gathered, and the maker-cost scenarios depend on queue/adverse-selection assumptions. No live-trading authorization exists.

## Iteration 87 — deep order flow has a real micro-structure signal, but walk-forward ML adds no validated increment (2026-12-15)

The 16:30 UTC deep-orderflow checkpoint found the recorder healthy; no restart was needed. Production depth20 capture spans about 2.5 hours with **134,601 depth rows**, **834,937 trades**, and **133,432 usable observations** across ten symbols. Median receipt spacing is near the configured 500ms, with 99th-percentile gaps generally below 0.7s and maximum gaps around 2–2.6s, so the sample is adequate for mechanism measurement though still short and single-regime.

The stable signal is simple top-of-book liquidity imbalance. Median per-symbol Spearman IC for `cumulative_depth_imbalance_1` is about **0.071 at 5s**, **0.026 at 30s**, **0.017 at 60s**, and approximately zero at 300s; `microprice_deviation_bps` is almost identical. Critically, the sign is positive in **10/10 symbols** at 5s, 30s, and 60s. This matches the order-flow-imbalance literature: Cont/Kukanov/Stoikov found short-horizon price changes strongly related to order-book imbalance, while queue-imbalance and adverse-selection research warns that such effects are generally not standalone statistical arbitrage after spread, queue position, and latency; their practical use is execution timing and adverse-selection control.

The apparently strongest spread result is not accepted as alpha. Unsigned `spread_bps` has median IC about **0.246 at 300s**, but spread cannot encode signed demand by itself and can proxy volatility, session regime, or recovery after liquidity shocks. It is therefore excluded from the directional ML baseline. Aggressor count/volume imbalances are often negative at longer horizons but unstable across short horizons and symbols; they are not yet standalone signals.

The causal ML falsification test is now explicit. At 30s, expanding walk-forward ridge validation produced mean pooled IC **-0.021** with only 1/3 positive folds. At 5s, ridge was positive in 3/3 folds but mean IC only **0.0166**, below the simple microprice baseline of roughly **0.063** in later folds. A small MLP improved to mean IC **0.0236** but was positive in only 2/3 folds and still did not beat the simple baseline. Therefore the correct decision is: use simple depth/microprice imbalance as a research execution-timing feature, but do **not** freeze or deploy an ML execution-timing model yet. Further model complexity is not justified until a longer multi-session/multi-regime sample shows incremental walk-forward value. No validated edge or live-trading authorization exists.

## Iteration 88 — official bStock multiplier mechanics imply a dynamic hedge, not a static one (2026-12-15)

Official Binance bStock documentation adds a structural correction to the carry model. Dividends are not paid in cash: the net amount after withholding taxes, fees, costs and deductions is reinvested into additional units/fractions of the same underlying security. On-chain the raw token balance can remain unchanged while a contract-level **multiplier** increases the displayed balance; Binance notices say eligible users receive the distribution in the form of additional bStocks, spot trading generally remains open, and conversion/deposit/withdrawal services pause before the record snapshot. Over time one raw token can therefore represent more than one underlying share.

The key inference for the hedge is now explicit: if the long bStock quantity/multiplier increases after reinvestment while the short perpetual quantity remains fixed, the originally unit-matched hedge becomes **under-hedged/net long** unless it is rebalanced. The current fixed-quantity accounting plus a one-time net-versus-gross dividend leakage term is best interpreted as an idealized immediate sell/reinvestment-rebalance approximation. It does not yet model the exact timestamp at which the multiplier is reflected, execution cost of selling extra bStock units or increasing the perp short, temporary conversion/deposit pauses, or the residual directional exposure if the extra units are simply held.

This is not a small implementation detail for large distributions. EWY's 2026-12-15 estimated total distribution was **16.0816 USD**, roughly low-teens percent of its pre-event price. Even if ordinary equity dividends are often only 10–25 cents, ETF capital-gains distributions can be large enough that hedge-ratio drift, reinvestment timing and rounding dominate ordinary funding income. A same-venue carry strategy therefore needs an explicit corporate-action state machine: pre-event eligibility and pause window, gross perp atom, net reinvested multiplier, post-event displayed quantity, and a frozen choice between hold-extra-units versus sell/short-rebalance. Until that state machine is validated forward, the positive carry remains research-only. No validated edge or live-trading authorization exists.

## Iteration 89 — impact-premium forecasts are now frozen ex ante; execution timing remains unproven (2026-12-15)

The impact-premium loop moved from retrospective measurement to immutable forward falsification. A causal freeze script now excludes all depth/mark rows after the cutoff, reconstructs triangular time-weighted impact premium since the settlement boundary, combines it with frozen 15m/30m future-premium assumptions, applies the funding deadband once, and appends research-only forecasts to `artifacts/binance_impact_funding_forecast_freeze.jsonl`. The first corrected freeze at **2026-12-15 16:43:29 UTC** predicted midnight funding roughly as follows: NVDA **1.45bp**, GOOGL **2.13bp**, MRVL **1.55bp**, SNDK **1.48bp**, CRCL **2.54bp**, INTC **0.28bp**, AMD/MU/TSLA/EWY approximately zero. These are forecasts to falsify at the 00:00 UTC settlement, not trading signals. A supervised freezer now appends additional forecasts every 15 minutes.

The same live microstructure sample shows why execution remains the bottleneck. Median visible-book round-trip cost at only `$1k` is about **1.13bp for GOOGL** and **2.47bp for NVDA**, rising to **3.33bp/3.45bp at `$10k`**; INTC/CRCL/MU are worse. Thus even a correct 1–2bp funding forecast does not automatically create executable profit. Conditional fixed-horizon analysis does show a real timing effect: round-trip outcomes improve monotonically when the executable entry basis is high, with correlations around **0.54–0.77** across core names. Top-quintile entry-basis round trips are slightly positive for GOOGL/MU and near zero for NVDA/SNDK, but not robustly positive after depth impact, queue position, adverse selection, or longer holding-period risk. This justifies using entry-basis/order-book imbalance as an execution-timing research feature; it does not yet justify a standalone basis or ML execution strategy.

A key mechanism correction was also made before freezing: Binance funding applies the deadband to the **time-weighted average premium**, not independently to each instantaneous premium sample. The freeze therefore uses raw premium for the mechanism forecast and treats the older averaged-after-deadband variants only as diagnostics. No validated edge or live-trading authorization exists.

## Iteration 90 — dividend-reinvestment hedge drift is now explicit, but its historical effect is small in the selected basket (2026-12-15)

[PR #37](https://github.com/rexonce/marketzero/pull/37) now models three explicit post-dividend hedge modes instead of silently assuming static units. `sell_rebalance` preserves the legacy idealization: net reinvested dividend units are sold immediately at their reinvestment value and the original unit hedge remains intact. `hold_reinvested` keeps the additional bStock units, causing a residual long unit mismatch. `short_rebalance` increases the perpetual short by the same added units, restoring the unit hedge and scaling later funding cash. Quantities are lagged into the next close-to-close step, so a reinvestment at a boundary affects subsequent price moves rather than the move that led into that boundary.

Historical sensitivity in the frozen causal top-8 basket is economically small because the selected names had little dividend exposure during the short validation window. Total return under the conservative 28bp taker assumption is approximately **+0.610483% sell-rebalanced**, **+0.610145% hold-reinvested**, and **+0.610496% short-rebalanced**; annualized returns remain about **3.72%** in all three modes. The maximum absolute unit mismatch in hold mode is only about `1.54e-6` underlying units per initial one-dollar pair unit. This does **not** mean corporate-action risk is negligible: it means this particular basket/window did not contain a large selected-name distribution. EWY/ARTY/EWT-type ETF distributions remain capable of dominating ordinary funding if such symbols enter future selections.

The result strengthens the model structurally but does not validate alpha. Exact multiplier timing and reinvestment price are still not public enough for precise accounting, execution cost of selling extra bStock units or increasing the short is not yet included, conversion/deposit/withdrawal pauses remain unmodelled, and the correct displayed-unit-versus-total-return interpretation still needs forward corporate-action observations. No validated edge or live-trading authorization exists.

## Iteration 91 — official funding display is a rolling trailing estimate, and early freezer rows exposed an operational data-coverage failure (2026-12-15)

Official Binance funding documentation contains an important implementation detail: the displayed real-time funding rate is an estimate over the **last eight hours** of premium-index data, not simply the premium accumulated since the last settlement. Binance's own example says that at 09:00 UTC the displayed estimate uses 01:00–09:00 rather than only 08:00–09:00. This explains why the websocket funding field did not reset after the 16:00 UTC boundary. It also means `stream_persistence` is a stale trailing benchmark early in each settlement interval and should become more relevant near settlement; it is not a clean measure of the current settlement interval at all forecast ages.

A simultaneous operational audit found a worse problem in the first freeze rows. Rows from 17:01 through 17:30 behaved as if depth capture began at 17:00, assigning roughly the whole 16:00–17:00 segment to a missing-data imputation even though valid depth/mark rows existed. The root cause was not the funding model: the shell passed repeated `--depth-paths/--mark-paths` flags, while argparse keeps only the last occurrence, so the freezer loaded only the current hourly file. Those immutable rows must be evaluated as a degraded operational baseline, not as the intended mechanism. Retroactive diagnostics are not replacement forecasts, but they quantify the error: for NVDA at the 17:15 cutoff, including the available 16:00–17:15 rows raises observed triangular raw premium from about **4.88bp** to **6.06bp**; the correct 30m mechanism variant would have been about **+0.54bp** rather than zero. Corrected cross-sectional diagnostics at that cutoff were approximately CRCL **+2.60/+2.31bp** (15m/30m mechanism), GOOGL **+1.76/+1.62**, INTC **+0.66/+0.76**, MRVL **+0.25/+1.11**, NVDA **0/+0.54**, SNDK **+1.16/+1.59**, with AMD/EWY/MU/TSLA near zero.

The freezer loop now passes all hourly files from the current 00/08/16 UTC funding boundary in a single argparse occurrence and uses a lock to prevent duplicate concurrent freezers. The first clean row at **17:31:51 UTC** has essentially zero missing pre-capture weight; NVDA observed triangular raw premium is about **5.77bp**, with 15m/30m mechanism forecasts **+0.25/+0.15bp**. Rows before that remain operationally contaminated and must be evaluated separately; immutable rows remain unchanged. No validated edge or live-trading authorization exists.

## Iteration 92 — the first large live bStock distribution validates the corporate-action state-machine requirement (2026-12-15)

The 01:00 UTC EWY/ARTY/EWT capital-gains/distribution event provides direct evidence that dividend adjustment is not a clean instantaneous accounting entry. Public bStock minute candles show large but asynchronous price transitions. Measured from the 00:59 close to the 01:00 close, ARTY fell about **10.0%** versus a **12.6%** gross distribution/pre-price ratio, EWY fell **7.5%** versus **11.6%**, and EWT was initially flat despite a **9.1%** distribution ratio. By 02:00 the moves were approximately ARTY **-14.0%**, EWY **-12.8%**, and EWT **-9.1%**. These are not precise dividend-only measurements because liquidity, fair-value movement and after-hours price discovery overlap, but they decisively reject the assumption that reinvestment and price adjustment happen at one known timestamp/price.

This validates the new dynamic-quantity accounting direction in [PR #37](https://github.com/rexonce/marketzero/pull/37), while also exposing its remaining approximation error. A realistic carry model must represent at least four separate states: gross perpetual funding atom, net reinvested bStock multiplier, temporary conversion/deposit/withdrawal pause, and asynchronous spot/perp price discovery. It also means short-term margin risk can be much larger than the net withholding leakage: spot and perpetual legs may not adjust at the same time even when they converge later. Until enough events are recorded forward and the exact multiplier timestamp is inferred, corporate-action-heavy symbols must remain gated out or stress-tested rather than treated as clean funding yield. No validated edge or live-trading authorization exists.

Iteration 92 correction/detail: the official event notice says spot trading itself was **not** halted, while deposits, withdrawals and 1:1 token conversion were suspended at 00:00 UTC, one hour before the 01:00 UTC snapshot. Therefore the observed asynchronous exchange prices cannot be explained by a complete spot trading halt; they reflect continuous trading under impaired arbitrage/conversion. This strengthens the interpretation that corporate-action events create a temporary broken-arbitrage regime rather than a simple instantaneous price reset. A one-time archive-analysis reminder is scheduled for 2026-12-16 06:00 UTC (`auto-599fc9cdc8654f70827f2e9ad46e031e`).

## Iteration 93 — visible-depth capacity makes funding carry a persistence bet, not a one-event free lunch (2026-12-15)

The first synchronized spot/perp depth-20 sample gives a much sharper capacity constraint than top-of-book spreads. Median visible round-trip costs for the long-spot/short-perp carry at **$1k per leg** were approximately GOOGL **1.10bp**, NVDA **2.34bp**, INTC **4.20bp**, SNDK **3.55bp**, and CRCL **7.38bp**. At **$10k per leg** they rose to GOOGL **2.68bp**, NVDA **2.92bp**, INTC **8.48bp**, SNDK **4.75bp**, and CRCL **12.98bp**. Current displayed funding-per-event was only about GOOGL **1.54bp**, NVDA **1.24bp**, INTC **0.47bp**, SNDK **0.42bp**, and CRCL **0.56bp**. Thus the simple breakeven holding length, if funding persisted unchanged, is roughly GOOGL **0.7 events** at $1k but **1.7 events** at $10k; NVDA **1.9/2.4 events**; INTC **9.0/18.1 events**; SNDK **8.4/11.2 events**; CRCL **13.1/23.1 events**.

This is the cleanest capacity result so far: only GOOGL is near one-event breakeven at very small size, and every candidate becomes a multi-day funding-persistence hypothesis once realistic depth is included. These costs still exclude maker adverse selection, incomplete depth beyond level 20, transfer/collateral friction, margin stress, corporate-action timing, and the fact that a positive basis can widen rather than converge. Conversely, a static position held for many funding events amortizes entry/exit cost, so the correct forward question is not “does one funding event cover the round trip?” but “does the positive premium regime persist long enough after costs and tail risk?” The MRVL spot-depth capture omission was also identified; it is being corrected operationally before the midnight funding evaluation. No validated edge or live-trading authorization exists.

Iteration 92 quantitative addendum: assuming a 30% withholding leakage, the theoretical *net-reinvestment* unit-price drops are ARTY **8.81%**, EWT **6.39%**, and EWY **8.09%**, versus gross distribution ratios of **12.59%**, **9.13%**, and **11.55%**. EWY's first post-event minute close at 128.75 was very close to the naive net-reinvestment price estimate of about 127.92, while ARTY overshot somewhat and EWT adjusted slowly. This is preliminary but important: it is consistent with bStock unit prices reflecting **net** reinvested distributions while the perpetual adjustment is **gross**. Tomorrow's futures candles can test the other half of the mechanism: whether perpetual prices approximately reflect the gross underlying adjustment before the special funding atom.

## Iteration 94 — cross-venue basis is persistent but locally mean-reverting; this is a new falsification target (2026-12-15)

The OKX/Hyperliquid forward snapshots show a stable negative cross-venue basis (Hyperliquid mid minus OKX mid) rather than a rapidly closing arbitrage. Over the first 93 valid 5-minute observations, mean bases were approximately MU **-11.45bp**, NVDA **-11.92bp**, SNDK **-16.35bp**, MSTR **-12.78bp**, TSLA **-16.18bp**, INTC **-13.12bp**, and GOOGL **-13.51bp**. Yet short-horizon deviations around those means appear strongly mean-reverting: lag-1 autocorrelations were only about 0.23–0.54 for most names, and level regressions implied very short nominal half-lives below about six 5-minute steps. SNDK even had near-zero lag autocorrelation.

This does **not** validate cross-venue statistical arbitrage. The estimate may be dominated by quote-alignment error, tick rounding, oracle update timing, hidden liquidity, and incomplete visible books; even if real, transfer latency prevents continuously moving collateral between venues. It does, however, invalidate the naive assumption that the current negative basis must converge all the way to zero. A better carry stress model should separate a persistent venue/oracle basis level from transient deviations around that level. It also suggests a testable timing hypothesis: for a long-OKX/short-Hyperliquid position, entry is relatively more attractive when the HL–OKX basis is unusually high versus its own recent mean, because relative PnL benefits if it declines. This hypothesis must be frozen ex ante and evaluated with execution costs before any capital conclusion. No validated edge or live-trading authorization exists.

## Iteration 95 — first real-time same-venue shadow valuation shows why funding alone is insufficient (2026-12-15)

Using synchronized live spot/perp mids from 15:03:51 to 17:49:38 UTC, the frozen research-only same-venue portfolio components selected at the 12:00 boundary had mixed short-window performance. CRCL lost about **3.58bp** on the hedged price legs as its perp/spot basis widened from about **5.96bp** to **9.88bp**; its final pre-16:00 funding proxy was only **0.238bp**, leaving about **-3.34bp** including funding. NVDA's hedged price legs were approximately flat over the capture window, while its pre-16:00 funding proxy was **1.376bp**, leaving about **+1.38bp** including funding. Weighted at 25% each, the capture-window portfolio contribution was roughly **-0.50bp** before execution, financing, margin, corporate-action and incomplete-history adjustments.

This is not a full replay of the 12:00 decision because real-time spot capture began only around 15:00 and public futures archives for the missing 12:00–15:00 window are not yet available. It is nevertheless the first synchronized live evidence that positive funding can be dominated by basis widening within hours. It also provides two exact stream-proxy settlement observations for the 16:00 funding boundary. The correct interpretation is not “the carry is dead,” because static carry is explicitly a multi-event persistence hypothesis; the correct conclusion is that entry basis and subsequent basis dynamics are first-order risk factors that must be included in the paper ledger. No validated edge or live-trading authorization exists.

## Iteration 96 — a reproducible live same-venue paper ledger is now running (2026-12-15)

[PR #34](https://github.com/rexonce/marketzero/pull/34) now includes `replay_binance_samevenue_live_shadow.py`, which values frozen same-venue decisions directly from synchronized live bStock/perpetual streams instead of waiting for next-day archives. The first systematic ledger artifact is `/home/ubuntu/repos/marketzero/artifacts/binance_samevenue_live_shadow_latest.json`. For the frozen 12:00 UTC NVDA/CRCL shadow, using only the available 15:03:51–17:54:46 capture subperiod, portfolio price PnL was about **-0.079bp**, funding proxy PnL **+0.397bp**, and total **+0.318bp** of paper equity before execution, financing, margin and corporate-action adjustments. Component contributions were NVDA **+1.154bp** versus CRCL **-0.836bp** of portfolio equity. Both final settlement proxies were only two seconds before the 16:00 boundary, so the measurement path is causally strong.

The most important observation is instability: the same manual estimate was negative only minutes earlier because spot/perp basis noise is large relative to one funding event. This is exactly why a formal ledger matters. The ledger is still a partial capture normalized at 15:03, not a complete replay of the 12:00 activation, and it deliberately excludes entry/exit cost, financing, liquidation and corporate-action states. Next validation steps are to append repeated valuations, compare the 00:00 funding forecasts with realized stream proxies, and test whether basis-at-entry improves forward outcomes. No validated edge or live-trading authorization exists.

## Iteration 97 — external industry research converges on the same mechanism and cost hierarchy (2026-12-15)

A June 2026 BlockBooster study of tokenized-equity perpetual funding arbitrage independently confirms the mechanism inferred locally: leveraged retail longs keep equity perps rich, shorts are paid funding, cross-venue fragmentation adds a second spread opportunity, and the edge is a **tail-risk premium**, not riskless arbitrage. Its most important quantitative conventions are harsher than ours: full capital is hedge cash plus perpetual margin (about **1.25×** notional), returns should be excess over SOFR, passive round-trip execution is roughly **15–20bp**, aggressive execution **60–90bp**, steady-state funding near **12% annualized** barely beats risk-free, and the strategy is attractive mainly in multi-week “event-grade” regimes near **30%** gross annualized funding. It also concludes that darting in and out of two-day windows generally loses money.

This external evidence both strengthens and disciplines the local result. Current GOOGL/NVDA funding around **1.2–1.5bp per 8h** is roughly **13–16% annualized on perpetual notional if it persists**, or only about **10–13% on 1.25× full capital** before SOFR, execution, basis and tail risk. That is below the study's preferred event-grade regime and helps explain why our local static evidence is fragile. Conversely, the study's multi-week conclusion supports our decision not to treat one-event negative round trips as a full falsification. The correct experiment is exactly the current one: low-turnover, capacity-aware, full-capital paper carry with explicit basis and liquidation measurement. The window may be closing as bStock arbitrage capital arrives, so evidence must be forward and time-stamped rather than extrapolated. No validated edge or live-trading authorization exists.

## Iteration 98 — dividend-settlement design may be a larger structural edge than ordinary funding carry (2026-12-15)

The October 2026 paper *Basis-Only Funding Is Not Dividend Fair* adds a rigorous contract-design explanation for what we are now measuring. Its core result is that premium-index funding cannot replicate shareholder cash flows for arbitrary entry/exit times because dividends are atomic cash events. Binance overlays a one-time special-dividend funding atom, while standard Hyperliquid/OKX premium-index contracts historically lack that atom. In the paper's MSFT event study, entries before ex-date and exits after ex-date on Hyperliquid left a roughly **+17bp** mean residual for the short-perp side versus a dividend ratio of **21.7bp**; posting the fair atom collapses most of that predictable block.

This is directly relevant to our live EWY/ARTY/EWT observations and to [PR #37](https://github.com/rexonce/marketzero/pull/37). Ordinary funding carry may be small compared with contract-design dividend effects: a long spot/bStock plus short perpetual hedge can have very different total-return outcomes depending on whether the spot leg reinvests net dividends, whether the perpetual references the cash ex-price, and whether the venue charges a gross special-dividend atom. The effect is not automatically free alpha—the pre-ex basis can adjust, conversion/liquidity can break, tax/reinvestment treatment leaks value, and margin risk is large—but it is a sharper structural hypothesis than generic funding prediction. The correct next research loop is an event-by-event forward dividend ledger comparing gross atoms, net reinvestment, spot/perp price adjustment timing, and cross-venue contract rules. No validated edge or live-trading authorization exists.

## Iteration 99 — live dividend natural experiment strongly rejects naive dividend harvesting (2026-12-15)

The EWY/EWT special-dividend event is an unusually clean natural experiment because both names trade as Binance bStocks and Hyperliquid equity perpetuals. Public Hyperliquid candles/funding plus Binance spot candles show that the market anticipated the distribution hours in advance:

| symbol | pre-ex HL discount vs bStock | maximum negative funding pressure | post-adjustment basis | interpretation |
|---|---:|---:|---:|---|
| EWY | roughly 4.0–6.3% on Dec 14 | about −31bp/hour, capped near −500bp premium | roughly −1bp to −19bp after 06:00 UTC | dividend was priced into the perpetual discount and funding well before ex |
| EWT | roughly 3.1–9.6% on Dec 14 | about −31bp/hour, with −24bp still at 01:00 UTC | usually within about ±50bp after adjustment | same mechanism, even more extreme pre-ex discount |

This is strong evidence against a naive “long spot, short Hyperliquid, harvest missing dividend atom” trade. Even without an explicit Hyperliquid dividend atom, the pre-ex perpetual discount and negative funding transfer much of the predictable dividend economics back to longs. A static hedge entering before the event would not capture anything close to the gross special dividend after basis convergence and funding. This also validates the paper's deeper point in a more useful form: continuous funding cannot perfectly reproduce atomic dividend fairness for every entry/exit interval, but real markets can partially or fully impound the event in the basis. The tradable question is therefore not “is the atom missing?” but **when the basis/funding path misprices the dividend net of execution, tax/reinvestment treatment, liquidation risk, and timing**. Corporate-action-aware forward ledgers remain necessary; no validated edge exists.

## Iteration 100 — first ex-ante dividend-contract shadow is frozen for AVGO (2026-12-15)

The loop has now converted the dividend-settlement research into a true forward experiment. Using the point-in-time Nasdaq dividend calendar captured on 2026-12-15, **AVGO** was frozen as the first ordinary-cash-dividend shadow: ex-date **2026-12-21**, cash dividend **$0.72**, reference Hyperliquid mid **$353.83**, dividend yield **20.35bp**. The immutable measurement grid uses entries at −72/−48/−24/−12/−6/−2 hours and exits at +2/+6/+24/+48 hours around the 14:30 UTC US market-open reference; the primary comparison is **−24h entry to +24h exit**, long bStock/short xyz:AVGO, $1000 per leg. MRVL was not selected because its forward dividend yield was below the 5bp threshold.

Forward capture is already running: all xyz contexts every minute, AVGO Binance/HL order-book impact every minute, and all bStock spot quotes every second. Early visible-depth evidence is a strong warning: at only **$1000**, current entry impact is about **4.07bp** and exit impact about **4.83bp**, or roughly **8.9bp round trip** before venue fees, adverse selection, financing, transfer latency, and dividend-crediting uncertainty. Thus even a 20bp dividend is mostly consumed by execution friction at tiny size. The experiment is valuable because the hypothesis, null, timing, and measurement grid are frozen ex ante; it is not yet evidence of a tradable edge.

Implementation is on [PR #25](https://github.com/rexonce/marketzero/pull/25): Nasdaq calendar downloader, xyz universe recorder, immutable freeze script, funding-history downloader, and replay ledger. No live-trading authorization exists.

## Iteration 101 — derivative corporate-action adjustments are venue- and asset-specific, not a single gross dividend (2026-12-15)

External primary/near-primary research on the EWY/EWT event adds another hard constraint. iShares official tables confirm the full EWY distribution was **$16.081677**: **$5.981802 income** plus **$10.099875 short-term capital gains**. EWT was **$7.451998**, split among income, short-term gains, and long-term gains. OCC-adjusted US options did **not** adjust for the whole cash distribution: EWY strikes were reduced only by the **$10.099875** capital-gains component, while the ordinary-income component remained embedded in normal dividend pricing. EWT strikes were reduced by the combined capital-gains component, about **$5.781789**. A share short, by contrast, generally owes the full payment in lieu.

This means a generic “dividend amount” is insufficient for superintelligence-grade trading. The correct causal model must decompose ordinary income vs capital gains, venue contract adjustment vs price-only adjustment, record/ex/payable timestamps, order cancellation, conversion suspension, tax/reinvestment treatment, and short-side payment-in-lieu. OKX reportedly suspended EWY-linked spot/perp trading and applied its own cash adjustment, while Hyperliquid had no discrete atom but exhibited a large pre-ex discount and negative funding. These are different settlement architectures, so cross-venue “arbitrage” around events cannot be evaluated from price candles alone. This reinforces the need for issuer/occ/venue corporate-action ingestion and is a research requirement before any live-capital interpretation.

## Iteration 102 — exact Hyperliquid funding shows the dividend cost is transferred almost mechanically (2026-12-15)

Downloaded exact hourly Hyperliquid funding history for EWY/EWT around the special-distribution event. From 2026-12-14 07:00 UTC through the 2026-12-15 01:00 UTC adjustment boundary, cumulative funding was approximately **-460bp for EWY** and **-407bp for EWT**. During the same window the mean negative premium was approximately **-412bp EWY** and **-365bp EWT**. Thus a short perpetual used to hedge a long bStock paid several percent in funding while the perpetual itself traded at a several-percent oracle discount.

This is direct quantitative evidence against naive dividend harvesting. The market did not merely “ignore” the missing dividend atom: it transferred a large fraction of the distribution through pre-ex discount plus hourly funding. The residual economics depend on exact entry time, tax/reinvestment capture, oracle adjustment, execution cost, and venue-specific treatment. Even if a small gross-residual appears in some scenarios, it is not yet an edge because the net-of-withholding scenario can reverse sign and visible execution costs remain material. AVGO remains a valid forward measurement experiment precisely because it tests whether this compensation is exact for a smaller ordinary dividend.

## Iteration 103 — execution remains the bottleneck; forward carry paper is currently negative after price noise (2026-12-15)

Three new causal measurements sharpen the execution conclusion:

1. Full-day 2026-12-14 aggTrade maker validation across 10 equity perps processed about **2.58m passive-fill observations**. At 60 seconds, the median per-symbol markout was about **-0.31bp**, the cross-symbol mean notional-weighted markout about **-0.63bp**, and the rough pooled notional-weighted markout about **-0.59bp**. Side-balanced means were less negative (about **-0.16bp** at 60s), showing that large fills are disproportionately adversely selected. Zero maker fees therefore still do not imply free execution.
2. Longer live deep-order-flow validation confirms a robust contemporaneous/very-short-horizon top-depth imbalance relation, but walk-forward models do not yet monetize it. Expanding ridge produced mean pooled Spearman IC **-0.0108** with **0/3** positive folds; the torch MLP mean was approximately **zero** (**+0.00012**) with unstable fold ICs (**+0.0013, -0.0256, +0.0247**). This is nonstationarity/regime instability, not validated machine alpha.
3. The live same-venue shadow replay through roughly 18:45 UTC shows portfolio price PnL **-0.879bp**, funding **+0.397bp**, total **-0.481bp** of paper portfolio since activation. CRCL contributed **-1.432bp** while NVDA contributed **+0.950bp**. Funding is real but currently too small to dominate short-horizon hedge noise. This is exactly why the experiment remains research-only.

No execution model, funding-carry model, or dividend model is validated for live capital. The current loop's most important deliverable is increasingly a correct measurement machine that prevents false deployment.

## Iteration 104 — December Binance archives caught up; next funding-forecast shadow frozen (2026-12-15)

The Dec 1–14 daily futures klines and premiumIndexKlines archives are now available and were downloaded for the 16-symbol overlap universe. Spot bStock candles were refreshed through the latest completed hour without truncating the historical cache. Reconstructed funding coverage is now current through the 2026-12-15 00:00 UTC settlement with coverage 1.0 for core symbols.

The archive loop was executed immediately rather than waiting for the next recurring check. Same-venue forward replay correctly remains incomplete for the 12:00 UTC frozen portfolio because intraday Dec 15 execution candles are not yet final archives; that is a data-boundary condition, not a replay failure. Funding coverage for model selection is nevertheless valid through midnight, so the next mechanism-aware funding-forecast shadow was frozen immutably for **2026-12-15 20:00 UTC**. Selection remained concentrated: **NVDA 25% + CRCL 25%**, with 50% cash.

December reconstructed funding confirms strong cross-sectional compression rather than a broad free-carry regime. Mean reconstructed funding for Dec 1–14 was about **2.17bp/day NVDA**, **1.79bp/day GOOGL**, **1.66bp/day CRCL**, but only **0.44bp/day INTC**, **0.47bp/day MU**, **0.16bp/day SNDK**, and approximately zero for AMD. Positive-day fractions were about 80% for NVDA/GOOGL versus 33% for MU and 20% for SNDK. This supports the narrow frozen selection but still does not establish net alpha after execution, margin, corporate actions, or price-hedge noise.

## Iteration 105 — control-adjusted dividend study removes most of the apparent harvesting alpha (2026-12-15)

A new causal measurement script, `scripts/analyze_dividend_event_study.py`, compares 11 completed ordinary-dividend events with matched no-event windows seven days before/after. Raw event-window hedge+funding residuals averaged **-7.27bp**. Naively adding net dividend capture made the mean look positive, but that comparison is contaminated because matched control windows already averaged **+2.49bp** from structural funding and ordinary basis noise.

After subtracting controls, the pre-dividend event effect averaged **-9.76bp**, close to the expected compensation for the dividend. Net-70% excess averaged only **+3.78bp** with a standard error of **7.93bp**; gross excess averaged **+9.58bp ± 8.61bp**. Thus the apparent positive mean is statistically weak and economically fragile: subtracting even a moderate **5bp** round-trip execution cost makes the net-70% mean negative. COST events are excluded because the bStock candle history starts after the event; only 11 events are usable. Artifact: `/home/ubuntu/repos/marketzero/artifacts/dividend_compensation_event_study.json`.

This is a strong falsification result, not a validated edge. It also explains why the AVGO forward shadow is valuable: AVGO's roughly **20.35bp** ordinary dividend is large enough to measure whether the same control-adjusted compensation mechanism holds out of sample.

Separately, extended funding-forecast validation through the first post-rule-change weekly target still shows ranking skill: mean rank IC **0.471** for the mechanism-aware model versus **0.327** for trailing-14d persistence. But the post-rule week is only one observation, top-5 future funding was negative in that week, and execution/funding compression remain binding. This supports continued forward measurement, not deployment.

## Iteration 106 — official issuer distribution ingestion is now part of the research workflow (2026-12-15)

Implemented `scripts/download_ishares_distributions.py`, which discovers official iShares product URLs and captures full historical distribution tables with point-in-time timestamps. Unlike generic dividend calendars, it decomposes each distribution into income, short-term capital gains, long-term capital gains, and total cash. First capture covered 461 rows for EWJ/EWT/EWY/EWZ/IGV/IWM/SOXX.

This immediately changes the corporate-action picture: the Dec 15 event was not only EWY/EWT/ARTY. EWJ, EWZ, IWM and SOXX also had same-day ordinary-income distributions, while EWY/EWT had large capital-gains components. Venue adjustment economics therefore cannot be inferred from total dividend alone. This ingestion layer is a necessary component of any market superintelligence because predictable corporate actions are precisely where naive price-based models hallucinate crashes or fake alpha.

Implementation is on [PR #25](https://github.com/rexonce/marketzero/pull/25); it remains measurement infrastructure, not an edge claim.

## Iteration 107 — official Binance documentation exactly defines the dividend-adjustment atom (2026-12-15)

Newly reviewed official Binance Equity Perpetual documentation confirms the core corporate-action mechanism. For an ordinary cash dividend, Binance executes a one-time **special funding settlement** with rate:

\[
\text{funding rate} = -D/M,
\]

where \(D\) is the **gross** dividend per share and \(M\) is the real-time mark price at execution. Shorts pay longs. For US equity perps, the normal schedule is ex-date minus one at **20:00 ET** — currently **01:00 UTC on the ex-date** during winter. Funding becomes hourly before the event, the contract enters reduce-only mode, mark/index deviation tightens, and ordinary funding caps are bypassed so the full dividend adjustment can be transferred. ETF dividends may be estimated rather than final and are not redistributed; leveraged ETFs are excluded.

This confirms that same-venue long-bStock/short-Binance-perp dividend harvesting is structurally negative, not positive: the short perp pays the **gross** dividend while the long bStock receives only a **net-of-withholding/fee/cost reinvested** amount through the multiplier. The Hyperliquid cross-venue experiment remains interesting precisely because Hyperliquid lacks that discrete atom, but EWY/EWT showed that basis/funding can transfer most of the economics anyway.

It also reveals a design limitation in the already-frozen AVGO shadow: its reference anchor used the US regular-market open rather than the 20:00 ET ex-date-minus-one processing time. The frozen row still straddles the event and therefore remains usable evidence, but it contains unnecessary post-event noise. Future freezes must use the venue processing clock. Immutable rows will not be rewritten.

## Iteration 108 — corrected AVGO processing-clock shadow frozen without rewriting the original (2026-12-15)

The generic dividend-freeze logic now uses Binance's documented US special-dividend processing clock: **20:00 ET on ex-date minus one**, converted through America/New_York. Tests cover both winter (**01:00 UTC**) and summer (**00:00 UTC**) behavior. This corrects the future research design; it does not rewrite the immutable original AVGO row.

A second transparent experiment revision, `AVGO|2026-12-21|processing-clock-v2`, was frozen with reference time **2026-12-21 01:00 UTC**, reference Hyperliquid mid **352.275**, dividend yield **20.44bp**, and entry grid -72/-48/-24/-12/-6/-2h. The original market-open-anchored row remains immutable and will still be analyzed as a noisier, later-entry experiment. This is methodological correction before the event, not ex-post selection after seeing results.

## Iteration 109 — leveraged-ETF distribution asymmetry is now a concrete structural research lead (2026-12-15)

Official issuer/exchange evidence confirms a sharper corporate-action edge candidate than ordinary dividends. Direxion's MUU paid a **$0.49981/share** short-term capital-gains distribution with ex-date **2026-12-10**. Binance officially confirmed that MUUB holders at the **2026-12-10 01:00 UTC snapshot** receive the **net** distribution reinvested into additional MUUB units. Binance's equity-perp methodology explicitly excludes leveraged ETFs from special dividend funding, so the short perpetual is not charged the gross dividend atom. The only compensating forces are market basis and ordinary funding.

A first corrected hourly reconstruction shows that compensation was incomplete but time-critical:

- gross dividend yield at the -24h reference was about **455bp**; net-70 economic capture about **318bp**.
- reconstructed funding at the final pre-event settlement was **-80bp**, so the short paid meaningful compensation but far less than the dividend.
- for entries -24h/-12h/-6h, hedge-plus-funding residual before dividend was roughly **-65bp to -142bp** across several exits, leaving approximate net-70 excess of **+166bp to +218bp** before execution, financing, reinvestment timing, and liquidity costs.
- for entries only -2h before processing, the perpetual was already about **188bp** below spot; net-70 excess was approximately **-33bp to -3bp** after that adverse basis move.
- the dividend declaration occurred only on **2026-12-09**, so the -24h/-12h entries are not proven causally available. This is evidence of incomplete ex-post compensation, not yet executable alpha.

This is the strongest structural anomaly found so far because the venue-rule asymmetry is explicit rather than statistical. It is still not validated: exact announcement timestamp, Binance support uncertainty before the snapshot, liquidity, execution, premium reconstruction error, one-event sample size, hedge drift at reinvestment, and adverse selection remain unresolved. The forward experiment must use issuer/calendar capture time and measure post-announcement executable entry, not assume a full-day-before entry.

Separately, the corrected ordinary-dividend control study weakened further after boundary/funding fixes: net-70 excess mean is now approximately **-0.13bp** with standard error **6.73bp**. Ordinary dividend harvesting remains falsified.

## Iteration 110 — leveraged-distribution anomaly strengthens, but execution realism is now the bottleneck (2026-12-15)

The anomaly is no longer a single MUU capital-gains event. Binance's own September notice explicitly supported leveraged/inverse-ETF distributions for **SOXS, MUU, TQQQ, and SQQQ**, with snapshot times **2026-09-22/23 00:00 UTC**. First-pass hourly reconstructions, before execution cost and using a conservative net-70% dividend-capture scenario, show repeated positive residuals rather than a one-off:

- **MUU 2026-09-22:** after the causally usable Binance notice window, roughly **+38bp to +48bp** net-70 excess across several -12h/-6h/-2h entry and +24h/+48h exit combinations.
- **SOXS 2026-09-22:** roughly **+66bp to +85bp** net-70 excess across most post-notice entry/exit combinations.
- **SQQQ 2026-09-23:** roughly **+62bp to +105bp** across many combinations; the worst measured late +24h branch still remained positive in this crude reconstruction.
- **TQQQ 2026-09-23:** mixed/much smaller, often only **+1bp to +14bp**, because its distribution was only about 20bp gross.
- **SOXL 2026-09-22:** small positive residuals, but gross dividend only about 7bp, so noise/funding dominate.

Minute-level MUU December reconstruction is more precise. Around the plausible post-announcement window on 2026-12-09, the perpetual discount was only about **-15bp at 21:48/22:00 UTC**, then widened to about **-187bp by 23:00 UTC** and about **-250bp to -350bp just before the 01:00 UTC snapshot**. A 22:00 entry would have paid the **-80bp** negative funding settlement yet still retained roughly **+164bp to +174bp** net-70 excess for +6h/+24h exits before execution and reinvestment frictions. Entering at 23:00 was approximately breakeven/negative because the market had already compensated. Entering at **00:05 after the funding timestamp** avoided that settlement and, despite a roughly **-116bp** perpetual discount, still showed about **+137bp to +147bp** net-70 excess through +6h/+24h exits. This is the cleanest evidence yet that compensation was incomplete, but it assumes the trader accepted uncertainty about Binance support because the explicit Binance MUU support notice appeared only after the ex-date.

A critical data caveat remains: bStock candles are often stale/zero-volume, so candle-close basis is not executable evidence. The perpetual leg is liquid, but the spot leg may have wide/sparse quotes. Therefore these historical values are a strong structural lead, not validated alpha. The correct forward test must use the synchronized 1s spot/perp quote and depth tape now being recorded.

Forward intelligence: Direxion publicly schedules its next income-distribution batch for **ex-date/record date 2026-12-29, pay date 2027-01-06**, with amounts available **after the US close on 2026-12-28**. Because Binance snapshots are around **01:00 UTC** (20:00 ET), there may be a short post-amount/pre-snapshot reaction window while the underlying cash market is closed but bStocks/perps trade. This is exactly the kind of temporal contract asymmetry worth testing forward.

Operational upgrades now running research-only: Nasdaq calendar capture every 15 minutes; Binance bStock corporate-action capture every 15 minutes; immutable leveraged-distribution freeze daemon using both sources; expanded 1s futures quote/mark capture and 30s spot depth capture for MUU, MVLL, INTW, SKUU, SKDD, AGPU, DRAM, SNXX, KORU, TQQQ, SQQQ, TMF, UVXY, SOXL, and SOXS. Freeze rows now predefine early-confirmation, post-amount, and fixed reference-time branches so evaluation does not invent entry rules after seeing outcomes.

## Iteration 111 — exact bStock multiplier mechanics and live capacity evidence (2026-12-15)

Official ADGM/BTech disclosures remove two important modeling uncertainties:

- Dividends are reinvested **net of 30% US withholding tax**, so the net-70% scenario is not arbitrary; it is the correct first-order tax treatment before any additional fees/costs/deductions.
- The economic credit is delivered as a **multiplier increase**, not cash. Exact September examples: MUUB multiplier `1.003951`, SOXSB `1.009026`, TQQQB `1.001347`, SQQQB `1.009841`.
- Ordinary income distributions were reflected quickly on the ex-date (examples around **02:21–06:44 UTC** after midnight snapshots), while the MUU December capital-gains distribution is scheduled at the later pay-date processing time. The holding period and hedge-drift risk are therefore event-type dependent.
- Correct accounting cannot treat the credit as riskless cash at an early exit: the extra units are unhedged until sold or offset. Forward evaluation must use the actual multiplier when available and include the price movement of those extra units.

First live microstructure capture for the expanded leveraged-ETF universe is more favorable than expected, though still small-capacity. Over the first ~24 minutes of 1s quotes, every candidate had continuous quoted markets. Median spot spreads were about **1.9bp SOXS**, **2.3bp TQQQ**, **3.2bp SOXL**, **8.1bp SQQQ**, **14.3bp MUU**, and **20–41bp** for several single-stock leveraged products. Median perpetual spreads were approximately **1.7–3.2bp** for KORU/SOXS/SQQQ/MVLL/TQQQ/DRAM/SOXL, **7.2bp MUU/SNXX**, and higher for thinner products. Visible depth at 19:07 UTC implied approximate $1k spot round-trip costs of **4.3bp SOXL**, **4.5bp TQQQ**, **4.7bp DRAM**, **8.1bp SQQQ**, **9.8bp TMF**, **10.7bp SNXX**, **14.3bp MUU**, but **25bp+** in several thinner single-stock products. At $10k, costs often doubled or tripled.

Interpretation: for large distributions of roughly 60–120bp gross, the structural residual can plausibly survive execution at **small** size, especially with zero maker fees. For small distributions of roughly 7–20bp gross, execution likely consumes the edge. Capacity is probably thousands to low tens of thousands of dollars per event, not institutional scale. This remains unproven until forward event fills, multiplier timing, funding, and hedge drift are measured together.

## Iteration 112 — exact historical multiplier accounting strengthens the structural lead (2026-12-15)

Using the exact ADGM multiplier adjustments rather than a generic net-70% cash assumption materially strengthens the September evidence. For post-announcement entries and exits after the adjustment time, approximate excess returns before execution/commissions/financing were:

- **MUU 2026-09-22:** about **+42bp to +50bp** across -12h/-6h/-2h entries with +24h/+48h exits.
- **SOXS 2026-09-22:** about **+65bp to +89bp** across post-notice entries and +6h/+24h/+48h exits.
- **SQQQ 2026-09-23:** about **+27bp to +84bp**, with later entries lower but still positive in the crude reconstruction.
- **TQQQ 2026-09-23:** mixed but often positive, about **-5bp to +30bp** depending on entry/exit; not independently compelling because the multiplier was only **13.47bp**.

These are the first results in the project that remain economically large after exact corporate-action accounting. However, they are still not validated alpha because the spot price series may be stale, the historical top-of-book/depth tape is unavailable, funding sign conventions need event-level verification, and the sample is only four events sharing one market regime. The inverse-ETF results (SOXS/SQQQ) are strongest because their distribution yields are large; this may reflect predictable collateral/t financing income embedded in leveraged-inverse products rather than a conventional dividend anomaly.

The economic hypothesis is now precise: a long bStock/short same-venue perpetual is market-neutral to first order, receives the net distribution through the multiplier, and is hurt only by pre-priced perp discount, negative funding, execution cost, financing/capital costs, and extra-unit drift. If those costs remain below the distribution in forward synchronized-quote tests, this is a real structural edge candidate. The next gate is no longer statistical prediction; it is operational forward execution evidence.

## Iteration 113 — on-chain multiplier tape converts dividend uncertainty into exact causal evidence (2026-12-15)

A major information-infrastructure breakthrough: the bStock tokens implement BEP/ERC-8056 `Scaled UI Amount` contracts on BNB Smart Chain. Public JSON-RPC calls expose `uiMultiplier()`, `newUIMultiplier()`, and `pendingMultiplier()` without credentials. Direct verification reproduces the exact historical multipliers independently of issuer PDFs, including MUU **1.003951968**, SOXS **1.009026220**, TQQQ **1.001347622**, and SQQQ **1.009841016**. This confirms both the contract mechanism and the exact September accounting.

The operational significance is large: `pendingMultiplier()` returns both the next multiplier and its effective timestamp when a change is scheduled. Therefore the exact net reinvestment ratio and processing time may become publicly visible on-chain before the corporate action is effective. A public recorder is now running every minute for all 15 leveraged candidates and writing immutable snapshots to `artifacts/bstock_multiplier_snapshots.jsonl`. This is not price prediction; it is exact causal corporate-action evidence, and it is one of the strongest data edges the project has found.

External leveraged-ETF research strengthens the economic interpretation: inverse leveraged ETFs often earn meaningful interest income on cash collateral while bull leveraged ETFs pay financing costs. Thus the strong September results concentrated in SOXS/SQQQ are economically coherent rather than purely anomalous. The structural hypothesis is that perpetual funding and pre-ex basis may fail to fully compensate for predictable collateral income distributions, especially when funding caps/deadbands and venue segmentation constrain arbitrage. Forward events will test whether the market now prices this efficiently.

The forward calendar is unusually favorable: ProShares quarterly distributions for TQQQ/SQQQ are expected around **2026-12-23**, with amounts announced after the US close on 2026-12-22, and Direxion income distributions are scheduled around **2026-12-29**. Public estimates are unreliable, but third-party calendars already indicate potentially very large SOXS/TMF yields. These are ideal forward tests because Binance snapshots occur after the post-close announcement window while bStocks/perps continue trading.

## Iteration 114 — exact multipliers falsify naive yield estimates and the simple net-70% assumption (2026-12-15)

Two important corrections sharpen the forward experiment:

1. Third-party forward yield estimates can be dangerously stale. A public calendar appeared to imply a roughly 37% SOXS December yield by projecting the **2025** $8.174 distribution, but the actual 2026 distributions were much smaller: SOXS paid only **$0.43641** in September 2026 after $0.375 in June and $2.8685 in March. The correct forward expectation is therefore closer to the recent 2026 run-rate, not a 37% windfall. Official issuer schedules control dates; third-party amounts are only hypotheses.
2. The September on-chain multiplier ratios are approximately equal to the **gross announced distribution divided by the pre-ex price**, not obviously 70% of it. Examples: SOXS $0.43641 and multiplier +90.26bp; SQQQ $0.473413 and +98.41bp; TQQQ $0.156012 and +13.47bp; MUU about $0.203 and +39.52bp. This suggests either interest-type ETF distributions were not subject to the generic 30% withholding assumption in the way initially modeled, or reinvestment-price effects happen to offset it. The exact `uiMultiplier` evidence is therefore superior to both gross and net-70% cash scenarios. Forward replay must treat exact multiplier accounting as primary and cash scenarios only as fallbacks.

This correction increases the importance of the on-chain tape: if future ETF distributions are interest-like, the harvestable ratio may be closer to gross than net70. It also reinforces that the structural lead is economically meaningful but modest — likely tens to around a hundred basis points per quarterly event for the recent inverse ETFs, not thousands of basis points.

## Iteration 115 — current visible depth says the strongest inverse-ETF events can clear small-size execution (2026-12-15)

A live depth-20 snapshot around 19:38 UTC gives approximate visible spot round-trip costs at $1k / $10k: SOXS **4.1/13.0bp**, SQQQ **7.4/12.1bp**, TQQQ **4.3/9.4bp**, SOXL **3.1/7.7bp**, MUU **14.3/28.8bp**, TMF **13.0/15.9bp**, UVXY **17.5/23.1bp**, and KORU **17.3/24.8bp**. These are not guarantees because event-time books can thin dramatically, but they are much more favorable than the September candle-volume impression.

The key comparison is against the exact September multiplier ratios: SOXS +90bp, SQQQ +98bp, MUU +39.5bp, and TQQQ +13.5bp. At $1k–$10k visible cost, SOXS/SQQQ would still have a wide margin even after adding several basis points of perpetual spread, adverse selection, and financing. MUU is marginal but potentially positive; TQQQ is not attractive at current cost. This means the forward experiment should prioritize inverse/high-distribution symbols and treat small bull-ETF distributions as noise/capacity traps unless their cost improves.

This is the first evidence that the structural lead may be executable at non-trivial but still small capacity. It remains unvalidated until the synchronized forward tape proves event-time books, funding, basis, and exact multiplier credits.

## Iteration 116 — universe inventory corrected; the same-venue leveraged overlap is narrower than the futures catalogue (2026-12-15)

A full public spot `exchangeInfo` inventory shows that many new leveraged ETF perpetuals — including MSTU, NVDL, TSLL, TZA, TBT and others — do **not** currently have corresponding Binance bStock spot pairs, so they cannot yet form the same-venue long-bStock/short-perp structure. The usable leveraged/inverse overlap is essentially INTW, KORU, MUU, MVLL, SKDD, SKUU, SNXX, SOXL, SOXS, SQQQ, TMF, TQQQ, and UVXY.

Two false candidates were removed from the distribution freezer: **AGPU is an ordinary operating company**, and **DRAM is a non-leveraged thematic ETF**. Their distributions may still matter for ordinary special-funding validation, but they are not evidence for the leveraged-ETF exclusion anomaly. This correction prevents false positives and keeps the forward experiment structurally clean.

The broader 52-ETF perpetual catalogue is still useful as a research map, but any expansion beyond the 13 true overlap symbols requires a different hedge venue or a new bStock listing. It cannot be treated as validated same-venue capacity.

## Iteration 117 — historical funding baselines show incomplete, sign-asymmetric compensation (2026-12-15)

Monthly public funding archives are now downloaded for all 13 true leveraged overlap symbols. Mean funding per 8h is near zero for many names because the deadband dominates ordinary periods, but several have strong sign asymmetry: SKDD about **-3.0bp/8h (-33% annualized)**, UVXY **-2.3bp/8h (-25%)**, SOXS **-0.58bp/8h (-6%)**, while SOXL **+1.1bp/8h (+12%)**, MVLL **+0.88bp/8h (+10%)**, KORU **+0.76bp/8h (+8%)**, and SNXX **+0.75bp/8h (+8%)**. For a long-bStock/short-perp, positive funding is received and negative funding is paid.

Around the September event window, inverse funds did show partial compensation: SOXS summed about **-18.9bp** over Sep20–24 and SQQQ about **-11.1bp**, while their exact multiplier credits were roughly **+90bp** and **+98bp**. In contrast, SOXL summed **+23.5bp** despite being a bull fund with a much smaller distribution. This sign asymmetry is economically coherent with the collateral-income hypothesis: the market appears to charge inverse ETFs some carry, but not enough to erase their distributions in the September sample.

This is now a precise quantitative forward hypothesis: event-window inverse-ETF funding will turn more negative than baseline, but insufficiently negative to offset the exact multiplier ratio after realistic execution. TQQQ/SQQQ on Dec23 is the first clean paired test because both sides share the same underlying Nasdaq-100 exposure while having opposite leverage/income mechanics.

## Iteration 118 — September minute data says timing edge was liquidity-constrained, not simply speed-constrained (2026-12-15)

Minute-level reconstruction around the Binance support notice (2026-09-21 10:00 UTC) shows that immediate entries were often impossible at even $1k because spot volume was extremely thin: first-15-minute quote volume was about **$595 for SQQQ**, **$1.3k for TQQQ**, **$1.3k for MUU**, though SOXS was more liquid at about **$9.8k**. Thus the apparently large excess returns were at least partly a liquidity/quote-validity artifact in September.

Nevertheless, the structural signal was not purely immediate-quote noise. SOXS remained positive across essentially all delays and exits, roughly **+70bp to +118bp** before full execution frictions. SQQQ remained positive but lower, roughly **+44bp to +81bp**, and often improved rather than decayed with delay because perpetual basis moved favorably. MUU was positive around **+24bp to +48bp**. TQQQ was approximately zero/negative after costs, confirming that small bull-ETF distributions are not attractive.

The key forward question is therefore sharper: liquidity has improved dramatically since September, but improved liquidity may also mean the market now prices the dividend more efficiently. If the same positive excess persists in December with executable depth, it is much stronger evidence; if it disappears, the September result was mostly illiquidity. Either outcome is valuable closed-loop falsification.

## Iteration 119 — compact leveraged tape makes the forward closed loop operationally scalable (2026-12-15)

The spot recorder now writes a compact `binance_spot_leveraged_stream` alongside the full immutable tape. It retains only the 13 true leveraged-distribution candidates from the bulk top-of-book rows plus their depth-20 books. Early size is roughly **20KB/minute versus about 1MB/minute** for the full tape, an approximately 50x reduction while preserving all fields needed for event replay.

The replay now prefers these compact hourly files and falls back to the full tape for historical hours. This makes 48-hour multi-symbol event evaluation practical without weakening causality or discarding the raw capture. The raw tape remains available for audit; the compact tape is a derived execution index, not a replacement.

## Iteration 120 — forward experiment is now frozen before the official issuer amount notices (2026-12-15)

The leveraged-distribution experiment no longer depends entirely on incomplete third-party dividend calendars. Official issuer schedules confirm ProShares' Q4 ex-date of **2026-12-23** and Direxion's income-distribution ex-date of **2026-12-29**, while explicitly warning that not every ETF pays on every date. The freezer therefore created amount-unknown forward controls for TQQQ/SQQQ/UVXY and KORU/MUU/SOXL/SOXS/TMF at 20:06 UTC on Dec15.

These are not profit assumptions: a zero or absent distribution is a valid control outcome. Their importance is operational and causal — the immutable quote, funding, depth, and multiplier tape is now anchored **before** issuer amount publication, so the later post-amount branches cannot be accused of hindsight. Replay intentionally does no heavy scan until the first measurable exit is reached.

This also creates a strong experimental design: TQQQ versus SQQQ is a matched underlying pair with opposite leverage/income mechanics, and SOXL versus SOXS is a matched semiconductor pair. The null outcome is now informative rather than merely missing data.

## Iteration 121 — tax research explains why exact multipliers can be near-gross without contradicting Binance (2026-12-15)

Binance's public bStock documentation says dividends are reinvested after **applicable** US withholding, commonly described as 30%. That does not imply every leveraged-ETF distribution is actually taxed at 30%. IRS Publication 515 and Revenue Ruling 2005-31 show important exceptions for regulated investment companies: properly designated **interest-related dividends** and **short-term capital gain dividends** paid to nonresident investors are generally exempt from US withholding, and capital-gain distributions can be treated separately from ordinary corporate dividends.

This is economically central to the anomaly. Inverse leveraged ETFs hold large cash/T-bill collateral and can generate interest-related income; their distributions may therefore be exempt or largely exempt for foreign holders. Capital-gain distributions from leveraged ETFs may likewise not face the ordinary 30% dividend rate. Consequently, the observed exact multipliers approximating gross announced amounts are coherent rather than evidence that Binance ignored withholding.

The forward model should therefore stop treating a blanket `net70` scenario as primary. It remains a conservative bound for ordinary-dividend-like portions, but event-type classification — ordinary dividend, interest-related dividend, short/long capital gain, return of capital — is itself a required causal feature. Exact multiplier evidence is the authoritative ex-post measurement.

## Iteration 122 — correction: September multipliers are much closer to net70 than gross (2026-12-15)

A key earlier inference was wrong. Comparing exact multiplier ratios with underlying pre-ex prices shows that most September events closely match **70% of the announced dividend divided by the pre-ex price**, not the gross announced amount:

- MUU: `0.20279 × 0.7 / ~35.6 ≈ 0.399%`, versus exact multiplier about **0.395%**
- TQQQ: `0.156012 × 0.7 / ~80.8 ≈ 0.135%`, versus exact **0.135%**
- SQQQ: `0.473413 × 0.7 / ~33.8 ≈ 0.981%`, versus exact **0.984%**
- SOXS exact **0.903%** is also much nearer net70 than the gross pre-ex ratio, though its exact reference price is less clean because of reverse-split/price-series complications.

Thus the interest-related-dividend exemption research is important context, but it did **not** empirically override Binance's stated 30% withholding treatment in the September bStock processing. The primary accounting scenario should return to exact multiplier when available and net70 as the conservative forward expectation; gross should be an upside sensitivity only.

This correction reduces but does not eliminate the inverse-ETF lead: exact September ratios were still about 90–98bp for SOXS/SQQQ, while event-window negative funding compensation was only about 11–19bp. The forward December test remains decisive, especially now that execution depth and synchronized quotes are being captured.

## Iteration 123 — live processing laboratory: MUU capital-gain adjustment is scheduled before any forward model is tuned (2026-12-15)

A particularly valuable corporate-action laboratory is already live. Binance announced on Dec14 that it supports the **MUU $0.49981 capital-gains distribution** for holders at the **2026-12-10 01:00 UTC** snapshot, with the on-chain multiplier adjustment scheduled for **2026-12-17 01:00 UTC**. This is not a valid pre-snapshot trading experiment — both snapshot and announcement are already past — but it is an excellent forward measurement of processing mechanics.

The ERC-8056 recorder started before the adjustment. As of Dec15 evening, `pendingMultiplier()` was still empty, meaning the operator had not yet scheduled the exact cumulative multiplier on-chain. The first appearance of that pending value will measure how much advance machine-readable notice the contract gives before the effective timestamp. No historical backfill or narrative is needed.

This event will also test exact net reinvestment arithmetic because the announced amount is known. If the new cumulative ratio corresponds closely to `0.7 × 0.49981 / reference_price`, it further confirms the net70 correction; deviation will reveal the actual reference-price or tax/fee logic. A one-time analysis reminder is set for 2026-12-17 01:30 UTC.

## Iteration 124 — multiplier credit is now separated into exit-mark and settled/rebalanced value (2026-12-15)

The leveraged replay now distinguishes two economically different quantities:

1. `exact_multiplier_mark`: the theoretical value of the extra share entitlement marked at the chosen exit price; and
2. `exact_multiplier_rebalanced`: the value obtained by selling the extra share-equivalent units at the first observed spot quote after the multiplier adjustment.

It also records whether the multiplier was credited before or after the main exit. This matters because short exits can occur before Binance's processing time. The distinction prevents a convenient but false assumption that the dividend reinvestment is instantly cash-settled at the exit. It also gives a direct measurement of extra-unit hedge drift: the difference between the exit mark and later rebalanced value is the market exposure created by the static hedge.

This does not yet include explicit commissions or queue/adverse-selection costs on the extra-unit sale, so it remains a mark/scenario rather than executable proof.

## Iteration 125 — live leveraged-ETF execution capacity is heterogeneous and event-dependent (2026-12-15)

The new synchronized depth-20 capture provides a direct causal capacity measurement. In the first post-launch sample, median visible spot round-trip cost at only $1k notional was approximately 4.6–4.8bp for TQQQ/SOXL/SOXS, 8.1bp for SQQQ, 14.5bp for MUU, and more than 20bp for several thinner leveraged tokens. At $10k, even the better names rose to roughly 8–10bp and the thinner names often exceeded 20–60bp.

This is economically decisive: inverse or bearish leveraged ETFs can have large capital-gain distributions, but their advantage is only exploitable if the distribution rate exceeds visible execution cost plus funding/basis drift and adverse selection. Small paper sizes may clear the cost gate in SOXS/SQQQ/TQQQ, while larger size rapidly consumes the edge. These are live-order-book cost ceilings, not yet evidence of positive net alpha.

## Iteration 126 — dividend-capture literature strongly constrains the leveraged-ETF hypothesis (2026-12-15)

External research reinforces the correct null hypothesis. Classic hedged dividend-capture studies find that hedging can remove much of the market risk, but more recent execution-aware work finds apparent profits disappear once bid/ask transaction costs are used. Direxion's own taxable-distribution notes also make clear that leveraged/inverse ETF distributions are not newly created yield: they are distributions of interest income, short-term gains, or capital gains already embedded in fund NAV, generated by high turnover, swaps, collateral income, and financing structures.

Therefore the December leveraged-ETF experiment is not testing whether “free dividends exist.” It is testing a narrower market-efficiency question: whether Binance's bStock/perpetual complex under-adjusts the ex-date basis and processing timing enough that the net reinvested distribution exceeds visible execution cost, funding/basis drift, tax withholding, liquidity constraints, and extra-unit hedge drift. The literature predicts costs may erase the apparent edge; the forward freeze is valuable precisely because it can falsify or measure that narrow inefficiency without hindsight.

## Iteration 127 — issuer timing makes the December test a true short-window microstructure experiment (2026-12-15)

Official issuer research sharpens the forward design. ProShares states that final distributions are announced after the close of business on **2026-12-22** for the **2026-12-23** ex-date, and not every ETF necessarily distributes. Direxion likewise says December income amounts will be available after market close on **2026-12-28** for the **2026-12-29** ex-date. Since Binance's recent bStock snapshot convention has been around **01:00 UTC**, the actionable post-amount window may be only about four hours.

This has three implications. First, the amount-unknown controls frozen tonight are causally clean. Second, the decisive tape is not a multi-day backtest; it is the short post-announcement/pre-snapshot liquidity and basis window. Third, zero or missing distributions are useful negative controls rather than failed experiments. The live synchronized depth capture is therefore pointed at exactly the right window, but capacity and adverse selection may dominate any apparent distribution yield.

## Iteration 128 — independent market-design research confirms the exact dividend-transfer mechanism (2026-12-15)

A 2026 arXiv market-design paper (“Basis-Only Funding Is Not Dividend Fair,” arXiv:2610.22839) independently formalizes the mechanism driving the AVGO and leveraged-ETF experiments. It proves that a predictable dividend is a cash-flow atom and cannot be replicated by absolutely continuous premium-index funding; a venue must match it with an event credit/atom or settlement is unfair for some holding intervals.

Its exchange-native evidence matches our design: Binance posts a discrete special-dividend funding atom of approximately \(-D/(\mathrm{Mark}-D)\), while Hyperliquid/OKX-style standard premium-index venues post none. Consequently, a spot-long/perp-short book crossing the ex-date can retain a positive dividend-sized residual on the standard venue. The paper reports dividend-sized blocks around several ex-dates, but explicitly warns this is a settlement-leg size, not an arbitrage claim net of execution, basis, financing, liquidity, or margin.

This is strong external validation of the causal mechanism, not validation of an executable MarketZero edge. It also clarifies why same-venue Binance carry is structurally neutralized: the bStock spot receives reinvested dividends, but the short Binance perpetual pays the special-dividend atom. Cross-venue Hyperliquid or leveraged-ETF exclusions are where the settlement asymmetry can exist. The remaining superintelligence question is narrower and harder: measure capacity, timing, basis convergence, funding compression, margin risk, and execution cost well enough to know whether any residual is tradable after all frictions.

## Iteration 129 — operational recorder persistence fixed; AVGO exact multiplier tracking added (2026-12-15)

The supervisor's recorder-launch bug is fixed: long-running Python recorders were keeping their launching supervisor shells alive, causing repeated supervisor passes to accumulate. The launcher now uses an explicit forked session, and the spot recorder is correctly reparented rather than tied to a waiting shell. This is operationally important because missing even short tape windows can invalidate settlement-hour and event-window forward tests.

AVGO was also added to the public BSC ERC-8056 multiplier recorder using its contract `0x76682c454467b3a1150ad8b6a92fc5ee2c21d7ed`. The dividend-event replay now supports exact multiplier evidence and, after review correction, credits only multiplier increases observed by each branch's causal exit time. An increase first seen after exit is no longer credited to that exit; pending scheduled increases are not treated as settled cash or units. This makes the AVGO forward replay measurement exact rather than dependent on a hand-chosen net-dividend scenario once processing occurs.

## Iteration 130 — Hyperliquid funding mechanism is independently reconstructed from impact premium (2026-12-15)

The first causal validation of Hyperliquid xyz funding reconstruction is strong. Official documentation defines the premium from the $1,000 impact bid/ask around the oracle, an eight-hour interest input of 1bp, a 3bp clamp, a 0.5 xyz multiplier, and hourly payment of one eighth. Using only minute snapshots from the hour preceding settlement, the formula produced mean absolute error of about **0.010bp per hour** across the first six evaluable MU/AMD settlements, versus about **0.027bp** for prior-settlement persistence. The live venue-provided funding field itself converged almost exactly to realized funding near the end of the hour.

This validates the measurement system, but not an edge. It means cross-venue funding selection can use a precise causal short-horizon forecast rather than assuming the next funding equals the previous one. The important economic caveat remains scale: the structural baseline is only about **0.0625bp per hour** (roughly 5.475% annualized), so even elevated funding near 0.10–0.12bp/hour is small relative to visible cross-venue execution cost. Forecast accuracy is necessary infrastructure, not proof of positive net carry.

## Iteration 131 — bStock corporate-action semantics contain a measurable fungibility tension (2026-12-15)

The official MUU notice exposes an important mechanism that simple dividend-capture logic misses. Binance says account holders at the **2026-12-10 01:00 UTC** snapshot are eligible, while on-chain holders receive the distribution through a global multiplier adjustment at **2026-12-17 01:00 UTC**. It also says MUUB/USDT trading and the 1:1 conversion service are not affected, with deposits/withdrawals and conversion suspended only from **2026-12-17 00:00 UTC**.

A global ERC-8056 multiplier cannot distinguish tokens bought before the snapshot from identical tokens bought afterward. Therefore, if trading remains open during the snapshot-to-processing gap, post-snapshot on-chain buyers mechanically receive the same multiplied balance. This does **not** create free money by itself: the market can capitalize the expected multiplier into the token price, and Binance's internal eligibility accounting can differ from on-chain mechanics. But it means the relevant forward question is not “can we buy before ex-date and harvest a dividend?” It is “does the bStock price, conversion route, perpetual oracle, funding, and liquidity fully capitalize a known future multiplier before processing?”

This is a sharper and more testable superintelligence hypothesis. MUU is already past its snapshot, so it cannot validate pre-snapshot capture; it can still measure post-announcement multiplier capitalization, conversion/liquidity constraints, processing timing, and hedge drift. The December 23/29 leveraged-ETF events remain the clean pre-amount forward tests.

## Iteration 132 — official xyz contract sessions/margin specifications are now causally archived (2026-12-15)

The official trade[XYZ] Specification Index was downloaded into a timestamped snapshot covering 118 instruments, including margin mode, leverage, discovery bounds, funding multiplier, mark clamp, and exact external/internal pricing sessions. This removes a hidden research assumption: those parameters are venue-controlled and can change, so future replay must know which specification was public at decision time rather than using today's table retrospectively.

Important structural facts already visible in the table: NVDA/MU/CRCL/GOOGL are Cross Margin and 24/5 externally priced, while AMD/AVGO are Normal Isolated but also 24/5; SOXL/SOXS/KORU have a daily internal-pricing hour Monday–Thursday 8–9pm ET plus weekend internal pricing. Consequently, oracle/margin/funding risk is instrument-specific rather than a single “Hyperliquid equity perp” model. This is especially relevant for corporate-action processing near 01:00 UTC, which overlaps the daily internal session for some 23/5 leveraged ETFs.

## Iteration 133 — realized December funding validates the MU/AMD direction but not yet the economics (2026-12-15)

A direct 8-hour-aligned comparison of realized OKX settlements with summed Hyperliquid hourly settlements from Dec1–15 shows that the frozen MU/AMD direction was not an artifact of one instantaneous forecast. The mean OKX-minus-Hyperliquid funding spread was about **-5.6% annualized for MU** and **-3.5% for AMD**, with the favorable negative sign in **85%** of the 41 matched 8-hour windows. This is exactly the structural pattern expected when OKX funding is often zero while Hyperliquid retains its roughly 5.475% baseline plus premium.

TQQQ and SOXS show similar negative mean spreads (**-3.7%** and **-5.8% annualized**) but weaker sign consistency. SOXL has a large opposite mean (**+14.1% annualized**) but the sign is almost evenly split, so it is not yet a stable structural candidate. NVDA's mean spread is positive while its instantaneous spread can flip sharply negative, confirming why the selector rejected it as unstable.

This strengthens the causal mechanism but does not validate net alpha. At a 5.5% annualized spread, carry is only about **1.5bp/day** before execution, transfer, basis, margin, liquidation, and corporate-action costs; the frozen MU/AMD visible-book cost estimate is about **3.03bp of portfolio equity**, so several clean days are required just to break even. The first 75-minute gross replay was positive, but cost-adjusted liquidation value was still negative. That is the correct disciplined benchmark.

## Iteration 134 — first Binance-spot/Hyperliquid forward replay is funding-positive but cost-negative (2026-12-15)

The live forward paper tracker now has enough early data for an honest decomposition. At the 21:00 UTC boundary, the frozen primary portfolio had positive funding PnL (**+1.57bp of paper equity**) and slightly positive price PnL (**+0.86bp**), but fixed entry costs (**-14.5bp**) and financing (**-1.60bp**) dominated, leaving **-13.67bp** before displayed-book impact and **-19.57bp** with first-entry impact included. The liquidity and net-capacity challengers were also negative after cost; the margin-hardened challenger was least bad (**-9.61bp**) because it took much less exposure.

This is not yet evidence against the long-horizon mechanism because most cost is paid up front and the sample is only 12–21 hours. It is evidence against any claim of immediate edge. The important positive result is that exact forward funding attribution is working: funding cash is measurable and positive. The important negative result is that financing plus execution are currently the binding constraints, so future improvement must come from lower-cost patient execution, better capital efficiency, or genuinely predictive funding selection — not from refitting price signals.

## Iteration 135 — execution-cost research materially changes the carry hurdle, but not the proof standard (2026-12-15)

Official fee research shows why the initial taker-cost replay is intentionally conservative rather than executable truth. Binance's zero maker-fee promotion for all bStock spot pairs runs through **2026-12-31 23:59 UTC**, and Convert routes are also zero-fee. Most growth-mode trade[XYZ] equity perps charge only about **0.9bp taker / 0.3bp maker** at base tier, although exceptions such as MSTR/gold-type markets are much more expensive. The forward replay's 10bp Binance taker + 4.5bp Hyperliquid taker assumptions are therefore a stress case, not the best causal execution model.

A parallel maker-promotion diagnostic is now being added using a deliberately conservative **1.5bp all-in cost per entry/exit leg**, rather than treating zero maker fees as free execution. This is still not evidence of alpha: adverse selection, queue fill uncertainty, thin bStock books, funding compression, financing, and liquidation risk remain binding. The diagnostic answers a narrower question — whether the carry mechanism is even economically plausible after patient execution — before any stronger claim is considered.

## Iteration 136 — bStock spot trade tape is now captured for execution falsification (2026-12-15)

The spot execution recorder now captures aggregated public trades as well as top-of-book and depth-20 for the priority bStock universe. Early rows show real sparse microstructure rather than a smooth quote-driven fantasy: for example SNDK trades were only fractions of one token, and UVXY printed several small marketable chunks within the same millisecond. This is exactly the data needed to test whether passive entries would have filled, whether fills were adversely selected, and whether displayed depth was actually executable.

This closes a measurement gap but creates no edge by itself. It enables the next disciplined step: replace the arbitrary maker-cost haircut with symbol-specific forward evidence on fill probability, queue adverse selection, and chase cost. Until that evidence exists, maker execution remains only a diagnostic scenario.

## Iteration 137 — conservative maker diagnostic moves carry near breakeven but still does not cross the gate (2026-12-15)

The first maker-promotion diagnostic is economically informative. With a conservative 1.5bp all-in cost per entry/exit leg, the frozen primary Binance-spot/Hyperliquid portfolio improved from **-13.67bp** under taker assumptions to **-2.17bp**; the margin-hardened challenger improved to **-1.56bp**. For the primary portfolio, funding plus price was positive enough to cover financing in the first 21 hours, but not yet the entry cost. For the margin-hardened challenger, funding plus price almost covered both financing and the smaller entry-cost footprint.

This is exactly the kind of narrow positive signal that must not be overclaimed. The result depends on only 12–21 hours,maker fill assumptions, stable elevated funding, and no corporate-action/liquidation loss. It does, however, establish a concrete falsifiable path: if the margin-hardened portfolio remains near breakeven after the entry-cost amortization window while realized funding stays positive, the next bottleneck is no longer theoretical carry existence but execution quality and capital safety. That is progress toward a closed-loop decision, not a validated edge.

## Iteration 138 — peer-adjusted AVGO basis does not show the dividend being fully capitalized (2026-12-15)

A direct historical reconstruction using synchronized hourly Binance bStock closes and Hyperliquid xyz closes gives a sharper event hypothesis than raw basis. Against a fixed large-tech/semiconductor peer basket (`AMD, MU, NVDA, GOOGL, TSLA`), AVGO's peer-adjusted basis averaged about **+1.10bp before the December 9 dividend announcement**, **-0.93bp after the announcement**, and **-6.03bp during December 15**. There is no sign that the market has added anything close to the announced **~20.5bp** dividend entitlement to AVGO's bStock/perp basis.

This is a genuine research lead, but not yet alpha. Hourly closes are noisy, venue liquidity differs, short-side Hyperliquid funding for AVGO has recently been slightly negative rather than positive, and the visible execution cost near $1k was previously around 8.9bp round trip. The decisive forward test is therefore whether the peer-adjusted basis converges toward dividend-implied richness into the last cum-dividend hours, and whether the ex-date spot drop is smaller or larger than that capitalization once exact multiplier credit, funding, and executed-order costs are synchronized.

## Iteration 139 — literature-guided cross-venue carry model is real but weak after causal validation (2026-12-15)

External perpetual-futures research materially sharpens the interpretation of the OKX/Hyperliquid spread. `Fundamentals of Perpetual Futures` (arXiv:2212.06888) emphasizes that perpetuals need not converge to spot and that trading costs create wide no-arbitrage bands; `Perpetual Futures for Stocks` (arXiv:2609.05433) shows that the funding rule itself determines the discount/carry embedded in perpetual prices; and the 2026 Ethena line of work models crowding as compressing the equilibrium basis and funding yield. Thus Hyperliquid's structurally positive xyz funding is not free money: part of it should already be capitalized into the persistent discount of Hyperliquid prices relative to OKX.

The first synchronized historical measurement supports exactly that interpretation. After correcting candle close-time alignment, OKX/Hyperliquid 4h basis for core equity perps is persistently negative and much more stable than raw prices: MU about **-12.4bp mean / 4.8bp std**, AMD **-12.2 / 6.0**, NVDA **-13.6 / 5.2**, GOOGL **-13.2 / 5.2**, CRCL **-13.8 / 6.3**, TSLA **-12.9 / 5.2**. A causal weekly walk-forward selector using only trailing funding data earned **+67.8bp over 54.5 days before cost** (about **4.54% annualized**) but only **Sharpe 0.39**. At 2bp weekly cost it falls to **3.47% annualized**, at 5bp to **1.86%**, and at a conservative 10bp full-roundtrip weekly charge it becomes negative. This is therefore a real capacity-constrained carry candidate, but not a validated superintelligence edge. The frozen MU/AMD forward shadow remains valuable because it tests the current low-cost/high-stability subset rather than the broad historical selector.

## Iteration 140 — basis mean reversion is statistically strong but fails the execution-robustness gate (2026-12-15)

The first apparently powerful cross-venue signal is not funding selection by itself but basis timing. Using a causal 14-day z-score of the synchronized OKX/Hyperliquid basis, high z means Hyperliquid is expensive relative to OKX; because the shadow is long OKX and short Hyperliquid, subsequent basis compression is profitable. The raw statistical relationship is strong: across 26 ordinary equity perps, z-score correlation with forward basis change is about **-0.46 at 1 day** and **-0.51 at 7 days**, with negative mean within-symbol correlation in **26/26** names at 7 days.

Adding a causal `basis_z >= 1` gate to weekly funding-carry selection improves the conservative 5bp-cost historical validation from **+27.8bp / Sharpe 0.16** to **+102.8bp / Sharpe 1.34** over 54.5 days. This is exactly the kind of result rule zero says to treat as a bug. The decisive stress test confirms why: keeping the same signals but delaying execution by one 4h bar turns the result negative (**-29.2bp**, Sharpe **-0.41**); two bars is only **+14.0bp**, and three bars is **+51.7bp**. A real weekly mean-reversion edge should not depend so sharply on execution phase. The likely explanation is stale-print/microstructure noise in candle closes rather than freely executable alpha.

The correct use of this result is not promotion. It is a forward falsification hypothesis: measure whether the same z-score signal survives when calculated and executed against live order-book quotes rather than candle closes. Until that prospective test passes with execution lag, it remains a research artifact candidate.

## Iteration 141 — the strong z-score result concentrates in expensive/illiquid names and does not survive the executable universe (2026-12-15)

The basis-z result was further dissected before any forward promotion. A reverse-z smoke test produced an absurd **+595bp** one-week result in EWY precisely around a special-dividend corporate-action window, confirming that raw candle-basis divergence can be an event/adjustment artifact rather than executable alpha. Even after removing EWY/EWT, the strong z>=1 result was mostly driven by illiquid/high-cost names such as GEV, MRVL, LITE, and ASML; their candle basis oscillates by tens of basis points within hours, exactly the signature of stale or non-executable prints.

The decisive executable-universe test is much weaker. Restricting validation to currently low-visible-cost core names (`NVDA, GOOGL, MU, SNDK, SPCX, SKHY, INTC`), the funding-only weekly strategy is **-30.6bp** after a 5bp cost assumption, and the `basis_z>=1` version improves only to approximately breakeven (**-0.25bp**, Sharpe **-0.01**). Thus the z-score has real marginal information, but not enough executable economic value after cost in the liquid universe. This is a successful falsification loop: it prevents a plausible-looking backtest from becoming a false paper-trading edge. The remaining forward question is narrow: whether z can serve as a risk-off gate for carry, not as a standalone alpha source.

## Iteration 142 — live order-book z diagnostics now challenge the frozen MU/AMD carry shadow (2026-12-15)

A live-orderbook z-gate harness is now implemented for the cross-venue experiment. Unlike the candle-close backtest, it computes the current executable OKX/Hyperliquid mid basis and compares it with the trailing 14-day synchronized candle-basis distribution, while also checking trailing realized funding and visible-book cost.

The first diagnostic is unfavorable for the already frozen baseline carry shadow: MU has attractive trailing funding (about **5.6% annualized**) and low visible round-trip cost (**~2.5bp**), but its live basis z is about **-1.58**; AMD is about **-1.11**. Negative z means Hyperliquid is already cheap relative to its recent mean, so mean reversion would make Hyperliquid outperform OKX and hurt the frozen long-OKX/short-HL position. Consequently the z-gated experiment currently selects cash, not a reverse trade, because reverse positions would pay away the positive funding spread and still face execution-cost/microstructure risk.

This creates a clean prospective comparison already embedded in the forward tapes: the baseline shadow tests funding carry without the gate, while the z diagnostics provide a pre-registered reason it may fail. If MU/AMD lose through basis convergence despite positive funding, the gate becomes a risk-control candidate; if they do not, the candle-z signal is further weakened. No promotion either way yet.

## Iteration 143 — execution-adjusted deep order flow is a real but marginal lead (2026-12-15)

The 19:00–22:00 UTC depth-20 tape is now large enough for a more meaningful microstructure screen: about **200k** depth observations, **318k** trades, and ten equity perpetuals. Simple top-of-book depth imbalance has positive in-sample rank IC across all ten symbols at short horizons, but rank IC is not enough. A more relevant test charges half the visible spread against the signed forward midpoint move.

That execution-adjusted test rejects most naive order-flow trading: unconditional depth-imbalance taker netting is negative at 5/30/60 seconds. Only extreme imbalance states are even marginal: at the top 20% absolute imbalance, mean net is roughly **+0.08bp at 30s** and **+0.14bp at 60s**, with positive-outcome fractions only around 51%. At 300 seconds the apparent net is stronger (**~+0.59bp**), but overlapping labels and slow volatility/regime effects make that much less trustworthy. This is exactly the kind of weak execution-timing edge that may help enter/exit an already justified carry position, not a standalone superintelligence signal. It remains unfrozen until walk-forward evidence confirms stability out of sample.

## Iteration 144 — nonlinear order-flow ML remains unproven against the simple baseline (2026-12-15)

A stricter expanding walk-forward test on the same 19:00–22:00 UTC tape used receipt-time-causal features, label-independent thinning, and a target-horizon purge. Ridge achieved positive pooled rank IC in all three folds, but the mean was only **0.034** and fold-level stability was weak (**0.028 / 0.002 / 0.072**). The sklearn MLP did worse (**mean 0.004**, one negative fold). This is important negative evidence for the superintelligence path: simply adding nonlinear model capacity does not create robust intelligence when the sample is short and the microstructure regime is unstable. The correct next step is more forward tape plus execution-adjusted validation, not premature deep-model promotion.

## Iteration 145 — candle-z was measurement-inconsistent; live order-book z creates a sharper forward test (2026-12-15)

A critical measurement flaw was found before freezing the z-gated experiment: candle closes are last-trade prints, while the live recorder uses order-book mids. At the 20:00 UTC close those two bases differed by as much as **7bp** for the same timestamp and symbol, so comparing live mid basis with a candle-last-trade distribution is not a valid z-score. This is exactly the stale-print/microstructure artifact class the loop is designed to reject.

The corrected gate therefore computes z from the recorder's own consistent live-mid basis history. The result is materially different: NVDA recently had live z about **+1.22**, instant net carry support around **5.9% annualized**, and visible round-trip cost about **2.36bp**; MU/AMD did **not** pass the z gate. Because live basis mean reversion is fast (estimated half-life only one or two 5-minute recorder steps), this is not standalone multi-day alpha. It is a test of whether order-book basis z plus current funding forecasts can improve entry timing enough to survive visible cost. A research-only instant-funding/z-gated freeze is scheduled for the 00:00 UTC boundary.

## Iteration 146 — live basis-z is real but execution-lag fragile, so it is not yet a cost-covering edge (2026-12-15)

A causal trailing 6h live-mid z-score shows strong apparent predictive power when measured immediately from the signal timestamp: mean cross-symbol rank IC rises from about **0.46 at 5m** to **0.60 at 4h**, and positive-z states earn several basis points of relative basis movement on average. But that measurement is not executable because the position cannot be opened at the same immutable signal instant in the forward experiment.

After a realistic **10-minute execution lag**, the signal weakens sharply: mean IC falls to about **0.10–0.13**, and positive-z states average only roughly **+1.2bp over 60–240m** before visible execution cost. At a 30-minute lag the 4h IC is only about **0.04**. This explains why the z gate may help entry timing but cannot yet be treated as independent alpha. The scheduled NVDA/cash shadow is still useful because it directly tests whether the smaller lag-adjusted benefit plus instant funding survives the approximately **2.4bp** visible round-trip cost.

## Iteration 147 — round-trip spread further weakens deep order-flow execution alpha (2026-12-15)

The first execution-adjusted screen charged only the entry half-spread. Correcting it to charge both entry and horizon half-spreads materially weakens the result. Extreme trailing top-of-book depth imbalance still has positive mean net at 30 seconds (**~+0.28bp** at the trailing 80% cohort and **~+0.65bp** at the 95% cohort), but the median is approximately zero and the positive-outcome fraction is below 50%. That means the mean is driven by a minority of larger moves rather than a repeatable small edge. Microprice deviation is worse after full round-trip cost, while cumulative depth and trade-count imbalance are negative. This remains a possible execution-timing feature for larger carry trades, but it is not a standalone validated trading edge and is not ready for an immutable strategy freeze.

## Iteration 148 — venue funding nowcasts are measurement-accurate near settlement but degrade with horizon (2026-12-15)

The forward cross-venue tape now validates the funding inputs themselves. Hyperliquid's asset-context funding nowcast is nearly exact for the next hourly settlement: mean absolute error is below **0.03bp** for all 15 tracked names, with correlations generally **0.83–1.00**. OKX's current-period funding nowcast is also accurate close to settlement: pooled MAE is about **0.019bp** at 15 minutes and **0.028bp** at 30 minutes.

The important limitation is horizon: OKX error rises to roughly **0.067bp at 1h**, **0.18bp at 4h**, and **0.29bp at 6h**. Therefore the instant-spread gate is a validated short-horizon measurement, not proof of multi-day carry persistence. This strengthens the experimental design rather than the alpha claim: the NVDA instant/z shadow specifically tests whether a newly positive funding regime persists, while its negative trailing realized funding is the counter-evidence.

## Iteration 149 — the first NVDA z signal was mostly one-snapshot microstructure noise (2026-12-15)

Inspecting the live z series before freezing showed the key failure mode: NVDA jumped above the z gate for a single 5-minute snapshot and immediately fell back, while SPCX similarly oscillated across the threshold within minutes. A one-print gate would therefore select noise rather than persistent executable dislocation.

A trailing 3-snapshot median basis is a better causal signal. In the lagged validation it improves positive-z lagged basis performance from roughly **+1.2bp** to **+1.9bp over 4h**, though this is still small and short-sample. After this smoothing, the current NVDA z falls below threshold and the instant/z experiment selects cash for now. This is a disciplined outcome, not a missed trade: the forward harness should only freeze a position if the dislocation persists close to the execution boundary.

## Iteration 150 — two-hour spot/perp tape tightens same-venue execution economics (2026-12-15)

The corrected visible-depth analyzer was rerun on 20:00–22:00 UTC spot/perp tape. Round-trip cost is lower than the first sample but still material: at only **$10k notional**, median visible cost is about **3.17bp NVDA**, **3.89bp GOOGL**, **6.14bp MU**, and **11.85bp INTC**. Conservative 60-second basis mean-reversion round trips remain negative in all names, with positive fractions only about **1–15%**. Thus mean reversion is falsified as a short-horizon executable strategy, while multi-day funding carry remains the only coherent same-venue hypothesis — and it must amortize several basis points of entry/exit cost before any margin or corporate-action risk.

## Iteration 151 — external evidence forces explicit active exit logic into the forward design (2026-12-15)

A 2026 high-frequency cross-exchange funding study of 35.7 million one-minute observations found exactly the failure mode the cross-venue experiment must control: about **17%** of observations had spreads above 20bp, but only **40%** of top opportunities were profitable after transaction costs and reversals; **95%** showed reversal patterns, and successful cases required both high spread and sufficient duration. Passive “set-and-forget” funding arbitrage was not enough.

The crossvenue z/freezer design is therefore updated before the 00:00 UTC freeze. New z-gated immutable decisions now include a pre-specified causal exit policy: exit after two consecutive nonpositive instant funding-spread observations, with one additional snapshot of execution delay. The replay engine implements that frozen policy rather than assuming positions stay open forever. Existing immutable rows are unchanged; this is not retroactive redesign. The literature also warns that high spread or long duration alone is insufficient, so the z gate remains an entry-timing experiment rather than validated alpha.

## Iteration 152 — instant carry is much less persistent than the static-carry thesis assumes (2026-12-15)

The forward tape itself now falsifies part of the instant-funding design. Across the 15-symbol crossvenue panel, direction-adjusted instant net carry autocorrelation falls from about **0.77 at 5 minutes** to **0.38 at 30 minutes**, **0.21 at 1 hour**, **0.10 at 2 hours**, and approximately zero by 4 hours. Positive basis-z events also tend to be followed by deterioration in net carry rather than improvement (mean 4h change about **-2.8% annualized** in this short sample). This is exactly the spread-reversal risk emphasized by the external literature.

Consequently, instant funding is useful as a causal measurement and exit trigger, but not yet as evidence of durable carry. The 00:00 z-gated freeze must be interpreted as a forward test of entry/exit mechanics under reversal risk, not as a validated trade signal. Full PR25 tests pass after the causal exit-policy and gap-safe rolling-window fixes.

## Iteration 153 — positive z helps entry timing, but cost units and funding reversal remain decisive (2026-12-15)

A short-panel interaction diagnostic shows why the z gate is still only an experiment. For lagged 4h forward outcomes, positive-z rows average about **+1.87bp** of basis improvement versus **+0.38bp** for negative-z rows, but the instant-carry proxy contributes only about **+0.08bp** over that horizon. Thus early performance is dominated by basis noise/mean reversion, while funding requires multi-day persistence to overcome visible round-trip costs of roughly **2–12bp** depending on symbol.

The sizing convention is now explicit in new z-gated decisions: **$40k paper equity**, so each 0.25 weight is the same **$10k per-leg target** used in visible-book cost measurement. This does not change any immutable row; it prevents ambiguous comparison between bp returns and fixed-size book costs. Baseline what-if replay with the new exit policy currently triggers no exit for MU/AMD, but the official immutable baseline remains static by design.

## Iteration 154 — historical carry episodes are usually too short to pay round-trip cost (2026-12-15)

A duration analysis of settled OKX/Hyperliquid funding episodes strongly reinforces the external literature. Across 988 positive long-OKX/short-HL carry episodes in 11 core names, median duration is only **4 hours** and median episode carry only **1.11bp**; just **19%** exceed 3bp and **9%** exceed 5bp before any price-basis risk. MSTR/LITE/MRVL/AMD have the best durability, while NVDA/GOOGL/INTC/MU are much weaker.

Duration is not easy to predict from the first funding print: large first bars mechanically increase episode carry but are associated with shorter subsequent duration. Positive trailing 7d carry helps only modestly — even the top trailing-carry quartile exceeds 3bp in only **24%** of episodes. Positive basis-z is again associated with worse subsequent carry, confirming the endogenous spread-reversal channel. This is a major falsification of passive static crossvenue carry as a standalone edge; the only viable hypothesis left is selective entry plus disciplined exit/execution-cost reduction, and it remains unproven.

## Iteration 155 — apparent episode-duration predictability was target leakage; real future duration is weak (2026-12-15)

An initial chronological logistic model appeared promising (AUC about **0.685**, top-decile hit rate **56%**) for predicting whether a positive carry episode would exceed 3bp. That result was mechanically inflated because the first realized funding bar was both a feature and part of the target. After correcting the target to *future* carry available to a new entrant, the base rate of exceeding 3bp falls to **9.9%**, median future carry is zero, and the same walk-forward logistic model drops to AUC **0.519**. Even its top decile reaches only **13%** hit rate and **1.53bp** mean future carry before price-basis risk and execution cost.

This is an important negative result for the superintelligence loop: carry duration is not currently predictable enough from simple funding/basis/positioning features to justify selective passive entry. Any positive forward performance from the frozen MU/AMD or z-gated experiments must therefore be treated as evidence gathering under a weak prior, not confirmation of edge.

## Iteration 156 — official venue fees are a first-order falsification of crossvenue carry (2026-12-15)

Official fee documentation exposes a major missing cost in the crossvenue experiment. OKX base-tier TradFi perpetual fees are **2bp maker / 5bp taker per trade**; trade[XYZ] growth-mode HIP-3 fees are **0.3bp maker / 0.9bp taker per trade**, while non-growth HIP-3 markets are **3bp maker / 9bp taker**. Because a round-trip crossvenue carry position opens and closes on both venues, even growth-mode markets pay about **11.8bp** in base-tier taker fees before any visible-book impact, and **4.6bp** in maker fees before adverse selection or queue uncertainty. Non-growth names such as MSTR pay about **28bp** taker round-trip before impact.

Current visible impact at the $10k target adds roughly 4–14bp depending on the name. Therefore immediate/taker round trips for NVDA/GOOGL/MU are around **16bp**, and AMD/INTC/CRCL are materially higher. Compared with Iteration154's median positive carry episode of only **1.11bp** and Iteration155's weak duration predictability, passive crossvenue carry is decisively not viable at base-tier taker execution. The only remaining hypothetical path is high-volume fee tiers plus carefully validated passive execution, and even then adverse selection and weak episode duration leave no positive prior. PR25 now records growth-mode provenance, includes base-tier fees in the freeze gate, and replays forward shadows with fee-adjusted cost. This correction is expected to make the 00:00 z-gated freeze select cash unless a symbol has exceptional measured economics.

## Iteration 157 — leveraged-distribution replay now includes the 28bp base fee wall (2026-12-15)

The forward leveraged-ETF replay previously showed price/funding/dividend scenarios but explicitly omitted commissions. Official Binance fee documentation closes that gap: regular spot trading costs **10bp per trade**, and regular TradFi-perp taker execution costs **4bp per trade** (maker 0). Because the hedged branch opens and closes both the bStock spot leg and the perpetual leg, the base taker fee wall is **28bp round-trip** before visible-book impact and adverse selection. Even if both perpetual fills were maker, the spot leg alone still costs **20bp** at the regular tier.

This sharply concentrates the forward hypothesis. At $1k visible spot impact currently ranges from roughly 2–5bp in SOXS/SOXL/TQQQ to 10bp in SQQQ and 18–34bp in thinner names, before perpetual impact. Therefore December distributions below roughly 40–60bp are unlikely to overcome base-tier execution in most names; SQQQ/SOXS remain the only economically plausible candidates because their historical net70 distribution ratios approached 90–98bp. PR25's replay now emits both raw scenarios and fee-adjusted scenarios, so the December 23/29 result cannot be overstated by omitting commissions.

## Iteration 158 — issuer/public amount capture is now point-in-time and liveness-proven (2026-12-15)

A critical forward-design gap is closed. The post-amount leveraged-distribution branches previously depended on Nasdaq or Binance calendar rows appearing quickly enough. PR25 now adds an immutable distribution-event recorder that polls:

- the official ProShares distribution API for SQQQ/TQQQ/UVXY; and
- Yahoo public chart dividend events as a secondary source for the wider leveraged/inverse candidate set.

The recorder writes heartbeat rows even when no target amount is visible, proving negative information and daemon liveness before the announcement window. The first heartbeat is `2026-12-15T23:17:57Z`; no Dec23/Dec29 amount was visible then. The freeze/replay wrappers now include this artifact as a causal calendar input, so a post-amount branch can be triggered by the first machine-readable amount capture rather than by a delayed manual check. Direxion's own site is Cloudflare-blocked from the VM, so the recorder does not bypass it; Yahoo/Nasdaq/Binance remain secondary capture paths for Direxion until an official machine-readable endpoint is found.

Historical public distribution data sharpen the candidate ranking. Recent net70 distribution yields have often been large in inverse/bear funds — roughly 98bp for SQQQ and 86–98bp for SOXS in the latest clean September observations, with TMF also high but liquidity-constrained — versus only about 4–14bp for SOXL/TQQQ. After the Iteration157 fee wall, SQQQ/SOXS are the primary plausible positive candidates; TQQQ/SOXL are useful negative controls rather than likely profit sources.

## Iteration 159 — same-venue funding is persistent enough to remain coherent, unlike crossvenue carry (2026-12-15)

A causal cross-sectional persistence test gives a more nuanced result than the episode-duration falsification. Using only settlement-rate history available at each timestamp, trailing 30d funding ranks predict future 30d funding ranks with mean Spearman IC about **0.382** across August–November forward windows; 7–14d lookbacks also remain around **0.32–0.34**. The top-four trailing basket's mean future funding over 30d is about **61.8bp** in evaluable windows, enough in principle to pay the roughly 28bp base same-venue round-trip fee if the position is held for weeks rather than churned.

This is not validated alpha: the forward targets overlap, the sample ends before the December compression can be scored, funding cash excludes spot/perp basis movement and corporate actions, and the current regime is weakening. As of the last completed settlement tape, 30d trailing funding for NVDA was about **90bp**, but the last 7d contributed only about **15bp**; the latest completed settlement rates are near zero except small positive prints in MRVL/INTC/NVDA/QQQ/CRCL/GOOGL. Therefore the correct hypothesis is not “persistent free carry.” It is a regime-dependent, slow-turnover, forecast-gated same-venue carry strategy whose entry must be validated against real forward settlement forecasts. This remains more coherent than crossvenue carry because it avoids the second venue's large fee/basis friction.

## Iteration 160 — external market literature supports the test design, not the alpha claim (2026-12-15)

External research adds two important constraints. First, the ETF ex-dividend literature finds that ETF prices fall on average by approximately the dividend amount, with positive abnormal volume; institutional dividend-capture profits exist but are concentrated, skilled, and cost-sensitive. Leveraged-ETF pricing-efficiency research also finds persistent premium/discount behavior linked to leverage resets. This means a large distribution is not by itself an edge: the correct hypothesis is narrower — a **venue-adjustment mismatch** in which the bStock holder receives ERC/BEP-8056 reinvestment while the Binance perpetual hedge does not price or deduct the same distribution atom.

Second, current tokenized-equity oracle infrastructure treats exactly this as a special risk surface. Chainlink's 24/7 smoothed equity feeds explicitly multiply oracle prices by the issuer multiplier, while DIA's 24/7 equity feeds normalize venue-specific multipliers away and raise corporate-event flags around dividends/splits/mergers. This independently validates the project's focus on exact multiplier capture and corporate-event timing. It also implies a risk: external oracle/venue prices may pause, stale-hold, or diverge around the event precisely when the hedge is most needed. Therefore the forward experiment must measure executable Binance spot/perp liquidity and basis around the event rather than assume continuous fair pricing.

The on-chain standard adds another nuance: `pendingMultiplier` is a discovery/audit surface, not proof of an irreversible distribution. Schedules can be implementation-dependent, cancelled, or superseded. The recorder therefore treats pending multiplier observations as schedule evidence, while exact PnL credit is recognized only when the effective multiplier increase is observable in the point-in-time tape.

## Iteration 161 — immutable 00:00 UTC basis-z freeze selected cash for causal economic reasons (2026-12-15)

The 00:00 UTC instant-funding/basis-z shadow was frozen immutably at `2026-12-15T23:50:12Z`, before the boundary. It selected **100% cash**. This was not a missing-data failure: 12 of 13 candidates had complete visible books, but every one failed the base-tier cost gate; all positive-carry candidates also had negative live basis-z. Representative diagnostics: MU z `-0.75` with estimated total taker round-trip cost `15.2bp`; AMD z `-0.30` cost `24.5bp`; TSLA z `-1.97` cost `17.8bp`; GOOGL had z `+0.34` but its instant funding spread was adverse and cost was `15.8bp`. No candidate came close to passing all gates.

The important interpretation is disciplined rather than trivial. The all-cash freeze preserves an immutable pre-boundary diagnostic row linking live basis-z, instant funding, and visible cost to the subsequent 00:00 settlement window, so z can still be evaluated as a forward risk variable even though the strategy does not force uneconomic entries. It also sharpens the falsification: after exact venue fees, crossvenue passive carry is not merely risky — it is usually irrational to enter at base-tier taker cost. Future crossvenue research should either use this as a negative control or shift z/execution timing to a strategy whose underlying carry remains coherent after costs.

## Iteration 162 — first 24h cross-venue evidence does not justify a new forward tracker (2026-12-16)

The first ~24.3h of consistent OKX/Hyperliquid snapshots is enough to reject a new cross-venue forward experiment. Funding spreads are persistent only in the weakest structural sense. MU and AMD kept the favorable long-OKX/short-HL sign for roughly 98–99% of snapshots with only two sign flips, but their idealized fixed-direction funding accumulation over the full day was only about **1.76bp** and **1.62bp** before price-basis PnL. The best idealized fixed-direction result was SOXL reverse carry at **3.27bp**, but it had 23 sign flips and therefore does not support stable passive positioning. NVDA, the strongest same-venue funding name, accumulated only **0.38bp** in the best fixed cross-venue direction and flipped sign 26 times.

Visible execution cost dominates this by an order of magnitude. At the measured `$10k` target, fee-inclusive taker round-trip cost is roughly **14–37bp** across candidates; even the best symbolic breakeven requires multiple days of sign persistence, while observed 24h HL-minus-OKX basis ranges were **8–27bp**. Thus one day of funding is small relative both to cost and to basis noise. Maker execution lowers the fee floor but introduces queue/adverse-selection risk and does not remove the basis problem.

The already frozen MU/AMD forward shadow supplies direct confirmation. From 20:00 to 00:02 UTC it earned **+1.36bp gross**: **+1.22bp** from favorable price/basis movement and only **+0.15bp** from funding. Exact realized OKX funding at 00:00 was zero; HL paid its small structural positive rate. After estimated visible-plus-base-taker cost, the shadow was **−15.66bp**. This is a decisive economic falsification even though the ex-post price leg happened to be positive.

Decision: **do not create a new cross-venue forward tracker**. The existing immutable baseline and the all-cash basis-z freeze are sufficient negative controls. Cross-venue z/order-book data remain useful as execution diagnostics, but passive cross-venue carry is not a viable superintelligence candidate at base-tier costs.

## Iteration 163 — first forward funding-forecast settlement test is genuinely promising, but not yet an executable edge (2026-12-16)

The 00:00 UTC frozen impact-premium forecasts were evaluated across 310 immutable forecast/symbol observations. Actuals are still **stream-proxy actuals** — the final pre-boundary Binance mark-price funding print — not official archived settlement rows, so archive validation remains necessary. Within that limitation, short-horizon funding prediction is real rather than noise.

For rows with complete interval capture, simple stream persistence had MAE **0.367bp** and Spearman **0.790** across 230 observations. The best impact/mechanism variants were worse on MAE in that cohort (**0.63–0.64bp**) but retained useful rank correlation (Spearman about **0.69–0.70**) and dramatically outperformed naive latest-impact extrapolation (MAE **2.10bp**). In the degraded/missing-pre-capture cohort, the causal impact/mechanism variants slightly beat persistence: impact-30m MAE **0.420bp** versus persistence **0.400bp**, with impact/ mechanism rank correlation around **0.66–0.74**. This is exactly the kind of nuanced forward evidence the loop needs: mechanism-aware features are informative, but not yet clearly superior when the stream itself is fresh and complete.

At the final pre-boundary freeze, the important positive names were economically meaningful and accurately ranked: CRCL proxy **1.627bp**, SNDK **1.661bp**, GOOGL **1.224bp**, NVDA **0.847bp**, MRVL **0.589bp**, MU **0.242bp**, while AMD/EWY/INTC/TSLA were zero. Mechanism forecasts were close for NVDA (**0.840**) and directionally correct but modestly conservative for CRCL (**1.529**) and GOOGL (**1.128**). This strengthens same-venue forecast-gated carry as a research lead. It does **not** yet validate execution profitability: one event is only about 0.2–1.7bp before spot/perp spread, impact, financing, basis movement, liquidity, corporate actions, and archive verification.

## Iteration 164 — live tick replay reveals the real same-venue hypothesis: funding plus basis compression, not funding alone (2026-12-16)

A live tick replay of the frozen 20:00 UTC same-venue paper decision gives an important mechanism clue. From the first executable quotes at 20:00 to roughly 00:07, both selected hedged pairs gained about **+8.5bp** before funding: NVDA `+8.51bp` and CRCL `+8.56bp`. This was not directional market beta — the spot legs lost about `−160bp` and `−190bp` while the short perpetual legs gained slightly more. The profit came because the perpetual started rich to spot and compressed toward it. At the same settlement, stream-proxy funding added roughly **0.85bp** for NVDA and **1.63bp** for CRCL per 8h event.

This is economically coherent but not yet alpha. The positive funding rate and rich perpetual are two measurements of the same crowded bullish sentiment. A long-bStock/short-perp position can therefore harvest both (a) discrete funding cash and (b) basis compression when that sentiment cools. The cost remains decisive: immediate base-taker round-trip cost is about **28bp per pair notional**, so the observed 4h gain does not justify churning. The correct forward design is exactly the current slow-turnover frozen basket: hold across multiple settlements, measure whether funding persists, and separate funding cash from basis compression. One favorable 4h basis move is evidence for the mechanism hypothesis, not proof of predictability.

## Iteration 165 — synchronized live-tape replay is now implemented; it also exposed another fake-alpha failure mode (2026-12-16)

A new PR35 layer adds two research-only tools: a tape condenser that strips multi-GB raw Binance websocket logs down to the symbols/fields needed for replay, and a live forward replayer that evaluates frozen same-venue decisions with executable spot/perp top-of-book quotes plus final pre-settlement funding stream proxies. The important correctness feature is synchronization: entry and exit marks are only accepted when both venue quote states are fresh within a two-second causal window.

Building the harness exposed a classic fake-alpha failure mode before it could contaminate the research record. The first naive implementation independently selected each venue's first post-boundary quote. Because futures capture started hours before spot capture, it combined a stale 13:37 perpetual quote with a fresh 15:03 spot quote and manufactured an apparent CRCL basis of roughly **281bp** — enough to fake a huge hedged profit. After synchronization, that artifact disappears; the real 15:03 CRCL basis was only a few bp. This is exactly why suspiciously good results must be treated as bugs until proven otherwise.

The first synchronized replay of the frozen 20:00 NVDA/CRCL decision is deliberately unfavorable rather than reassuring: using condensed tape through 00:24, weighted gross before fees was about **−2.14bp**, funding proxy contributed **+0.61bp**, and the conservative full base-taker net was about **−16.23bp**. Entry quotes were synchronized within roughly 0.6–0.7s. The lesson is not that the hypothesis is dead — it is that short-horizon basis noise is several times the funding cash, so only multi-settlement forward evidence can separate structural carry from execution/basis noise.

## Iteration 166 — high same-venue basis predicts later compression, but only as an entry-timing hypothesis (2026-12-16)

The first synchronized live-tape analysis supports the mechanism hypothesis but not yet a trading rule. Across NVDA/CRCL/GOOGL/SNDK, the perp-over-spot mid basis usually sits positive around **5–9bp**. Current basis is strongly associated with future compression: at 1h, the correlation between current basis and subsequent `basis_t − basis_{t+1h}` is roughly **0.42–0.72** depending on symbol. In a simple chronological split using a train-period top-quintile threshold, high-basis observations compressed more than low-basis observations in the test segment — for example at 15m, CRCL `+1.8bp` versus `−0.22bp`, NVDA `+1.4bp` versus `−0.06bp`, and SNDK `+2.3bp` versus `−0.31bp` on stride-reduced samples. Funding-rate forecasts were also positively correlated with 1h compression, consistent with both measuring crowded bullish sentiment.

This is still far from alpha. The sample is only part of one day, the test observations overlap heavily even after striding, GOOGL had no test observations above its train top-quintile threshold, and the market regime was broadly cooling — a regime in which high perpetual premiums naturally compress. One to three bp of expected compression is also smaller than visible execution cost unless the position is held across multiple funding settlements. The correct use is therefore not a standalone mean-reversion trade. It is an **entry-timing gate** for the slow same-venue carry basket: enter only when positive funding is accompanied by a positive/elevated executable basis, then hold long enough for funding to amortize cost. That rule now needs to be frozen forward rather than tuned further on the same day.

## Iteration 167 — passive execution cannot remove the main spot fee; conversion routing is a separate hypothesis (2026-12-16)

External Binance fee documentation corrects an important execution interpretation. bStock spot orders follow the standard spot schedule: regular users pay about **0.10% maker and 0.10% taker** per side, with BNB discounts reducing that to about **0.075%**. Therefore passive execution can reduce spread/impact/adverse-selection costs, but it does **not** make the spot leg fee-free. Even perfect passive futures execution leaves a base spot round-trip near **20bp** before futures fees. Binance's zero/negative maker bStock fees are part of a liquidity-provider program requiring substantial weekly maker-volume share, so they are not a retail/base-case assumption.

There is a potentially cheaper route: Binance describes buying the underlying stock directly and converting 1:1 into bStock with no conversion fee; direct stock trades are described as **5bp** for orders above roughly `$340` (minimum fee `$0.17`). If symmetric on exit, this could reduce the spot-leg round-trip from about `20bp` to `10bp`, but it is not yet modeled as executable evidence. Open questions are whether direct stock orders are continuously executable off-hours, whether conversion is operationally instantaneous, what price basis and settlement delay apply, and whether corporate-action/multiplier treatment is identical. This must be tested as a routing/cost hypothesis, not silently substituted into the carry backtest.

## Iteration 168 — synchronized same-venue live replay is now continuously operational (2026-12-16)

The research-only live replay loop is now integrated into the VM supervisor. Every five minutes it condenses the raw futures/spot tapes for the symbols in the latest immutable forward decision, replays that decision from its frozen boundary using synchronized fresh spot/perp quotes, and writes `artifacts/binance_samevenue_forward/live_status.json`. A post-commit verification at `2026-12-16T00:37Z` completed successfully and marked both price and funding evidence complete.

The early forward observations also demonstrate why short horizons cannot validate this carry. Within five minutes the measured gross before fees moved from about `+2.18bp` to `+0.95bp`, while the conservatively charged full base-taker round trip kept net deeply negative. This is not evidence against the long-horizon thesis by itself — most of the negative net is the amortized entry/exit cost charged immediately — but it confirms that minute-to-minute basis fluctuations are noise relative to fees. The correct evaluation unit is multiple completed funding settlements, not intraday mark-to-market.

## Iteration 169 — external industry research converges on the same strategy shape (2026-12-16)

Two independent industry research sources strongly support the *shape* of the current research design while also tightening its economics. Talos reports that real-world-asset perpetuals reached roughly `$11B` open interest by November 2026, Binance accounts for about `$4.3B`, top equity perps averaged roughly `11%` annualized funding in 2026 versus `3%` for crypto, and same-stock cross-venue funding spreads averaged about `23%`. BlockBooster's tokenized-equity funding-arbitrage study independently concludes that the exploitable strategy is **not** rapid event chasing: a two-day round trip often consumes all funding, while the viable shape is event-grade names, passive construction, and multi-week holds. Its central estimate is roughly `10–17.5%` net excess annualized on **full capital**, but only after execution, margin, and risk costs.

This is external confirmation that our slow static-carry forward design is the right hypothesis class. It also explains why the first live replay should not be judged over minutes. At the same time, it raises two stricter requirements: returns must be measured on full capital including hedge cash and margin, and thin-session wicks/liquidation risk are first-order rather than tail details. The same sources also warn that cross-venue spreads are large but operationally fragile because capital is split across venues and prices can be stale or thin — consistent with our own falsification of passive cross-venue carry at base-tier taker fees. No external estimate is evidence for our exact frozen portfolio; it is a prior that must still survive prospective falsification.

## Iteration 170 — forward loop is now self-sustaining; passive execution remains adversely selected (2026-12-16)

The remaining operational gap in the paper loop is now closed. The supervisor starts three persistent research-only loops: (1) a daily archive updater that probes Binance's public prior-day futures/premium archives before fanning out across the 118-symbol overlap universe, (2) an immutable same-venue decision freezer shortly before each 00/08/16 UTC funding boundary, and (3) the synchronized live replay monitor for the latest frozen decision. This removes dependence on manual archive/reminder intervention for the core carry experiment.

A fresh one-hour conservative end-of-queue execution diagnostic (23:00–24:00 UTC) confirms that passive fills are not free even before exchange fees. Thirty-second net markouts for filled simulated orders were negative in all ten depth-captured equity perps, averaging roughly `−0.35bp` for MU to `−1.73bp` for INTC across buy/sell sides, with fill rates around `76–94%`. The sign asymmetry is consistent with directional adverse selection during a falling session rather than a reusable alpha signal. Thus the practical round-trip cost remains at least the explicit fee schedule plus roughly 1–2bp of execution/adverse-selection drag; this strengthens the case for multi-week holding and against short-horizon basis trading.

## Iteration 171 — external benchmark narrows the economic bar: steady-state carry is not enough (2026-12-16)

Reading the full Talos and BlockBooster reports sharpens the research target. Talos independently replicated the same-venue Binance bStock/perp basis trade and estimates roughly **7–10% annualized net carry** for CRCL/SNDK/MU/NVDA after a `20bp` round-trip cost, excluding financing; SK Hynix turned negative when funding turned. That is close to our own historical measurements and supports the measurement pipeline. However Talos also documents compression: top equity funding averaged about `11%` annualized in 2026 but converged toward crypto levels after August. BlockBooster is even stricter: at steady-state `12%` gross funding the trade only barely beats risk-free under ideal execution, and the attractive central case requires roughly `30%` event-grade gross funding with multi-week passive holds.

The consequences for the forward loop are concrete:

1. Current compressed funding around high-single digits is **not sufficient evidence** for a live or even economically attractive paper strategy; it is a baseline regime measurement.
2. The static multi-week experiment remains the right design because two-day event chasing cannot amortize a round trip.
3. Weekend/off-hours behavior is a first-order stress test, not a detail. BlockBooster classifies Binance as a design whose perpetual reference can diverge from continuously trading tokenized spot when the underlying market is closed; hedge continuity, spread widening, and inability to rebalance must be measured directly.
4. Full-capital accounting must include hedge cash plus margin and subtract financing/risk-free opportunity cost. Headline funding alone is not return.
5. The cross-venue book and same-venue carry book are different experiments. Cross-venue spread convergence needs its own stop, position cap, and maximum holding period; it must not be mixed into funding-carry evidence.

This gives the loop a sharper falsification criterion: the current paper portfolio is useful infrastructure validation, but economic promotion requires forward evidence in a high-funding regime, across at least one weekend/off-hours stress window, with full-capital margin and execution evidence.

## Iteration 172 — first post-close hedge-continuity measurement does not yet show breakdown (2026-12-16)

A first intraday split of the synchronized tape around the U.S. close does not yet show the severe off-hours hedge breakdown warned about in external research. For NVDA/CRCL/GOOGL/SNDK, one-minute spot/perp returns remained highly correlated after 21:00 UTC (`0.976–0.990`), similar to the pre-close window (`0.987–0.993`). One-minute hedge residual volatility actually fell slightly post-close in the four names, and positive basis compressed by roughly `1–2bp` on average. This supports the basic same-venue hedge mechanism in ordinary after-hours trading.

The caveat is decisive: this was one weekday evening, not a weekend, holiday, liquidity vacuum, or large gap. Post-close liquidity still exists for U.S. equities, and the sample contains no weekend re-anchoring stress. The result therefore validates only ordinary after-hours continuity. The mandatory falsification window remains Friday close through Sunday reopening, when both oracle design and token liquidity can change regime.

## Iteration 173 — forecast evaluation and archive/freeze automation are now closed-loop (2026-12-16)

The validation loop no longer depends on manual intervention for its core time-based steps. Persistent research-only daemons now cover: public daily archive updating after publication, immutable same-venue freeze near each funding boundary, synchronized live replay of the latest frozen decision, continuous impact-premium forecast freezing, and automatic post-settlement forecast evaluation after each 00/08/16 UTC boundary. The weekend stress window also has a dated analysis reminder for `2026-12-21T02:00Z`.

One supervision defect was corrected: the nested 30-second supervisor loop was removed because the user cron already runs the supervisor every five minutes, and concurrent supervisor passes can race process detection or immutable writers. This slightly increases worst-case recorder restart latency but protects the integrity of forward evidence. All five core loops were verified running after the correction.

## Iteration 174 — academic market-design research makes the AVGO experiment a sharp structural test (2026-12-16)

The 2026 arXiv paper *Basis-Only Funding Is Not Dividend Fair* provides exactly the theoretical frame for the frozen AVGO experiment. It proves that a predictable dividend is a discrete cash-flow atom and cannot be replicated by continuous premium-index funding. Exchange-native evidence in the paper shows Binance posts a one-time special-dividend funding atom of approximately `-D/(Mark-D)` at `20:00 ET` on the evening before the ex-date, while standard Hyperliquid/OKX premium-index funding posts no such atom.

The economic consequence for our exact position is now explicit. A long bStock/short Binance-perp position should approximately lose the dividend benefit on the short leg because negative funding charges the short the gross dividend, while the bStock receives only the net reinvested amount after withholding. By contrast, a long bStock/short Hyperliquid-perp position can mechanically gain if the Hyperliquid price drops with the ex-dividend stock but no dividend atom is charged: the short perp captures the price drop while the bStock receives the reinvested net dividend. This is not a predictive-alpha hypothesis; it is a venue-settlement mismatch hypothesis. The paper also confirms that ordinary funding noise can be similar in magnitude to the dividend atom, so the correct identification is exact equality/timing around the ex event, not a large funding print alone.

This raises the importance of the frozen `AVGO|2026-12-21|processing-clock-v2` test. It is already immutable before the event, uses the corrected `2026-12-21T01:00Z` processing anchor, captures Binance spot quotes, Hyperliquid marks/oracles/funding, visible two-leg liquidity, and the ERC-8056 multiplier tape. The experiment must still be falsified on executable cost, exact multiplier timing, hedge drift from reinvested units, weekend liquidity, funding coverage, and liquidation/margin frictions. A positive raw price residual alone will not be evidence of exploitable edge.

## Iteration 175 — AVGO Binance control-leg capture gap closed before the ex-dividend event (2026-12-16)

A material forward-capture gap was found and corrected before the AVGO event: the production futures websocket recorder covered the main carry universe and leveraged ETFs but did **not** include AVGO. The supervisor configuration now includes `AVGOUSDT`, and the recorder was restarted with the corrected symbol list. Live rows are arriving; the first observed AVGO mark-price update carried a funding-rate stream value of about `0.61bp` for the next 8h settlement.

This does not validate the dividend hypothesis. It ensures that the forward experiment can observe the Binance control leg's premium/funding path rather than relying only on delayed archives. The decisive test remains whether Binance posts the documented discrete special-dividend atom around `2026-12-21T01:00Z`, whether Hyperliquid posts none, how both price legs adjust, and whether the residual survives exact multiplier credit, funding, liquidity, fees, and margin/friction costs.

## Iteration 176 — independent dividend-rule tracker confirms the mismatch, and historical edge is already thin (2026-12-16)

The public `arb.sh` dividend tracker independently confirms the venue-rule split: Binance pays ordinary equity dividends through a funding payment at `20:00 ET` on the day before ex-date, except leveraged funds; tradeXYZ/Hyperliquid is listed as not paying ordinary dividends. It explicitly flags the upcoming `2026-12-21` AVGO `$0.72` dividend (`~0.21%`) as paid on Binance but not on tradeXYZ. This is external confirmation of the exact structural test already frozen, not new evidence of profit.

The same external table also validates the leveraged-ETF anomaly: Binance's ordinary-dividend funding rule excludes leveraged funds. That strengthens the mechanical interpretation of the frozen leveraged-distribution experiments, while making even more important the questions of liquidity, multiplier timing, stale pricing, and hedge drift.

Our existing historical dividend-compensation event study warns against overconfidence. Across 11 ordinary events, the control-adjusted excess before dividend credit averaged `−9.8bp`; adding a 70% net dividend raised the mean only to `+3.8bp` with median `+6.5bp`, positive in about 64% of events and with large dispersion. Since visible round-trip impact for even `$1000` AVGO is already roughly `5–6bp` before explicit fees, adverse selection, financing, and hedge drift, the structural mismatch is economically thin for ordinary dividends. Larger distributions may be different, but they are also exactly where corporate-action complexity and liquidity risk rise. Thus AVGO is a measurement-critical experiment, not yet a tradeable edge.

## Iteration 177 — first completed settlement decomposes cleanly into funding plus basis compression (2026-12-16)

The first complete funding settlement for the immutable `2026-12-15T20:00Z` same-venue decision now provides the cleanest causal evidence so far. Hedge residuals remained small despite large directional moves: CRCL spot fell `156bp` while the short perp gained `155.9bp`, and NVDA spot fell `185bp` while the short perp gained `187.8bp`. At `00:47Z`, portfolio gross before fees was about `+1.17bp`, consisting of `+0.61bp` funding and `+0.55bp` price/basis compression at portfolio weight.

The decomposition matters more than the noisy total. CRCL paid about `1.60bp` funding at the 00:00 settlement but its basis did not compress (`9.75bp` entry to `9.91bp` current). NVDA paid about `0.83bp` funding and its basis compressed from `5.82bp` to `3.39bp`, contributing `+2.43bp`. This is one observation, not validation, but it is exactly the hypothesized mechanism: positive funding plus high-entry basis compression. It also explains why entry basis may be a useful gate. The correct interpretation remains settlement-scale: if gross were to persist near this pace, explicit costs could amortize in days rather than months, but funding can compress or flip and one favorable 5h window proves nothing.

## Iteration 178 — supervision race/lock defects fixed before they could contaminate forward capture (2026-12-16)

Operational audit exposed two infrastructure defects. First, the freeze loop could have repeated expensive freeze attempts inside the same boundary window; it now checks whether the immutable decision boundary already exists before invoking the freezer. Second, file-lock descriptors were inherited by child `sleep` processes, so killing a loop could leave the lock permanently held and prevent restart. The affected loops now close lock descriptors in sleeps, stale lock-holding processes were cleared, and the archive update path was corrected to write into the existing `binance_equity_funding_reconstructed` cache rather than an unused parallel directory.

These are not trading results, but they are causality infrastructure: without them the system could silently miss funding evidence, duplicate immutable freeze attempts, or update the wrong research cache. Core loops are running again after verification.

## Iteration 179 — causal basis-entry gate frozen as a parallel forward experiment (2026-12-16)

A new parallel research-only portfolio was added to [PR #35](https://github.com/rexonce/marketzero/pull/35): `funding_forecast_basis_gated_static`. It keeps the same per-name weights as the funding-only portfolio, but a name enters only if synchronized live spot/perp quotes show positive executable entry basis and current mid basis at least 0.25bp above the trailing one-hour synchronized median. Missing or stale evidence fails closed into cash. This is a fixed entry-timing rule, not fitted ML; its purpose is to test whether the previously observed basis-compression effect adds causal forward value instead of assuming it from in-sample mean reversion.

The same audit exposed and fixed two forward-selection defects before the next funding boundary. First, default model features could roll to the current UTC midnight before Binance had published the complete prior-day archive, producing an all-cash selection for data-availability reasons rather than economics; the default is now conservatively lagged to the last fully completed daily archive boundary. Second, the production freeze wrapper checked the 00/08/16 UTC funding grid but did not pass that exact boundary into the freezer, which could freeze the nearest hourly boundary instead; it now passes the intended immutable boundary explicitly. Lock-descriptor inheritance across child sleeps was also fixed so restarting loops cannot leave stale exclusive locks behind.

A dry-run using production data selected NVDA/CRCL for both portfolios at the test instant. At that instant the live gate inputs were economically meaningful rather than missing: NVDA current mid basis was about 8.48bp versus a trailing median of 6.78bp, and CRCL 7.46bp versus 4.97bp. These are only pre-freeze diagnostics, not evidence of alpha. Full tests pass; commit `eaf793e` is pushed. The first genuine parallel comparison begins only with a future immutable boundary freeze.

## Iteration 180 — live-tape basis evidence supports an overlay hypothesis, not standalone execution alpha (2026-12-16)

A causal minute-by-minute audit of the synchronized NVDA/CRCL tape since capture began shows a strong short-horizon basis-compression relation: current mid basis minus the trailing one-hour median predicts compression over 5–60 minutes, with pooled Spearman roughly 0.49 at 5m, 0.46 at 15m, 0.51 at 30m, and 0.60 at 60m. This is economically promising as an entry-timing overlay for a position that would otherwise be held.

The same audit also shows why this is not standalone alpha: after executable bid/ask crossing, even elevated-basis cases remain negative on a 15–60 minute round trip because visible spread cost dominates. For example, cases at least 0.25bp above the trailing median had mean 60m mid-basis compression of about 1.88bp but mean executable round-trip return of about -1.78bp. The correct interpretation is therefore “potential timing improvement for a multi-settlement carry position,” not a scalping edge. The sample is only several hours, overlapping/autocorrelated, and insufficient for validation.

The live forward shadow is already providing adverse evidence: after the 20:00 UTC entry, CRCL and NVDA basis both widened rather than compressed by 01:02 UTC. Weighted price/basis PnL was about -1.52bp while funding proxy cash was +0.61bp, leaving gross before explicit fees around -0.91bp. This is one short forward interval and proves nothing by itself, but it correctly penalizes the hypothesis instead of hiding noise.

Separately, Devin Review found a real causality race in the new basis-gated freezer: a long-running selection could cross the boundary and use post-entry quotes. Commit `da1caf5` fixes it by freezing the signal timestamp before quote loading, filtering quotes at that timestamp, and refusing to write the immutable decision if completion reaches the boundary. Targeted tests pass; the finding was resolved and triaged.

## Iteration 181 — AVGO dividend “edge” is already mostly priced into the cross-venue basis (2026-12-16)

The first continuous AVGO bStock/Hyperliquid comparison covers 420 synchronized one-minute states since 18:09 UTC. Hyperliquid xyz:AVGO mid trades at a persistent discount to Binance bStock spot: mean about -13.50bp, median -13.52bp, range roughly -20.8 to -8.8bp. This is close to the net-of-withholding dividend scenario (20.35bp gross, about 14.25bp at 70% net). In other words, the market is already pricing much of the dividend atom into the cross-venue basis.

This materially weakens the naive dividend-harvest thesis before the event. A long-bStock/short-Hyperliquid position does not simply collect the dividend: if the Hyperliquid discount converges toward zero after the ex-date, the hedge loses the amount that was previously discounted. The experiment remains valuable because it measures the residual mismatch and exact timing, but the current pre-event evidence is closer to market efficiency than free yield.

Funding is another adverse cost at present. xyz:AVGO current funding was about -0.20bp/hour at 01:09 UTC, because the perp trades below its oracle; for a short, that is a cost rather than carry. If sustained, even one day would cost roughly 4.8bp before execution and basis convergence. The frozen multi-entry/multi-exit shadow is therefore not a promising trade signal; it is a sharp falsification test of whether any residual remains after basis, funding, fees, liquidity, and exact multiplier credit.

## Iteration 182 — horizon bucketing changes the funding-forecast interpretation (2026-12-16)

The impact-funding evaluator in [PR #35](https://github.com/rexonce/marketzero/pull/35) now splits metrics by forecast horizon and explicitly warns that repeated freeze rows are overlapping observations rather than independent samples. This matters economically: aggregate first-settlement results hid a horizon-dependent failure mode.

Using corrected complete capture files for the 00:00 UTC settlement, the complete-coverage cohort shows that very short-horizon forecasts are strong: in the final hour, stream persistence MAE was about 0.272bp, impact-30m 0.251bp, and mechanism-30m 0.269bp, with Spearman around 0.91–0.92. At 1–2h, however, impact-30m and mechanism-30m MAE rose to about 1.08–1.14bp with large positive bias, while stream persistence MAE was only about 0.55bp. At longer horizons all methods degrade, and the naive latest-impact estimate is consistently worst.

Interpretation: order-book impact contains real short-horizon funding information, but it is not yet a durable carry-regime predictor. This argues against immediately using the mechanism forecast as a weekly allocation overlay; it may instead be useful only as a near-settlement execution/entry filter after more independent settlements. One settlement remains anecdotal, and archive validation is still pending. Commit `dc3d44f` is pushed; targeted tests pass.

## Iteration 183 — AVGO dividend replay now uses synchronized quote states (2026-12-16)

The AVGO dividend replay on [PR #25](https://github.com/rexonce/marketzero/pull/25) was upgraded before the event. Previously it independently chose the first spot quote and first Hyperliquid snapshot after each scheduled entry/exit; because the tapes have different cadences, that could pair states minutes apart and manufacture basis movement. It now treats each causal Hyperliquid snapshot as the execution state time and uses the latest Binance spot quote available at that same timestamp, failing closed if the spot state is more than five seconds old. This does not make the experiment executable, but it removes a known fake-alpha mechanism before the immutable event window. Full tests pass; commit `50f9ca7` is pushed.

## Iteration 184 — fee/weekend research tightens the economic bar (2026-12-16)

Official Binance fee documentation confirms why the conservative same-venue cost model uses 28bp round trip: regular spot taker is about 10bp per side and TradFi perpetual taker about 4bp per side. Maker fees can be zero, but the passive-fill work already shows adverse selection, so maker is not free execution. Binance also advertises a direct stock purchase plus 1:1 bStock conversion route that may be cheaper in some size/session cases, but it is session-limited (up to 24/5, not weekends), fee disclosures vary by page/version, and no public executable tape is being captured; it is not yet a validated execution route.

The upcoming AVGO event is a stressed oracle test, not a clean corporate-action experiment. Binance documentation says equity-perp weekend/holiday index pricing uses an orderbook-EWMA mode based on impact mid prices rather than external vendor quotes, with transition blending when leaving that mode. Because the AVGO special funding time is Sunday 20:00 ET before a Monday ex-date, the event occurs precisely in this weekend oracle regime. Dividend rules additionally tighten mark/index deviation and impose reduce-only around settlement. Therefore the frozen shadow must be interpreted as a market-design stress test across oracle circularity, thin weekend liquidity, funding, and dividend accounting — not as a simple dividend yield capture.

## Iteration 185 — leveraged-ETF distribution amounts are now a frozen causal forecast, not hindsight (2026-12-16)

External issuer research sharpened the experiment materially. ProShares' official 2026 year-end capital-gain estimates list only MRGR/UPV/TTT and say no capital-gain distribution is currently expected for the remaining funds, but fourth-quarter income distributions are announced separately. This does **not** eliminate the SQQQ/TQQQ experiment: inverse leveraged funds can have large recurring income distributions. Historical causal Yahoo chart evidence, using only observations already ex-dividend before the freeze, implies weighted-median scheduled distribution yields of roughly SQQQ 155.8bp, SOXS 115.2bp, TMF 102.6bp, KORU 95.1bp, MUU 39.5bp, TQQQ 19.3bp, SOXL 6.6bp, and UVXY 0bp. After a flat 70% net-dividend haircut, the strongest hypothetical gross economics are SQQQ ~109bp, SOXS ~81bp, TMF ~72bp, and KORU ~67bp. These are speculative low-confidence forecasts because income varies with rates/assets/swaps and prior year-end amounts may include reclassified income or gains.

The v2 forecasts were appended immutably to `artifacts/leveraged_distribution_amount_forecast_freeze.jsonl` before issuer amounts are announced. This creates a clean prediction test: does the simple trailing-distribution structural model forecast amounts, and does any positive harvest survive executable basis movement, funding, spread/impact, liquidity, tax withholding, and hedge drift? The September SQQQ tape shows why the anomaly might exist: the perp discount before the 2026-09-23 ex-date was only tens of basis points versus a ~140bp distribution yield, then converged positive afterward. That is a plausible incomplete-adjustment mechanism, but capacity is tiny and the upcoming forward replay is the falsification test. No validated edge or live-trade authorization exists.

## Iteration 186 — leveraged distribution economics survive first visible-cost screen, still unvalidated (2026-12-16)

Independent leveraged-ETF financing research strengthens the mechanism: short swaps can receive financing income, inverse funds can look structurally cheap on financing even while suffering drift/volatility decay, and collateral income is a real economic source of taxable distributions. This makes large SQQQ/SOXS/TMF distributions plausible without implying that unhedged ETF holders earn free money. The hedge experiment is precisely testing whether crypto perpetual markets fail to price that dividend atom.

A production capture gap was closed before the events: leveraged-perp order-book depth was not previously included in the 500ms depth recorder. The supervisor now records KORU/MUU/SOXL/SOXS/SQQQ/TMF/TQQQ/UVXY depth alongside spot depth. First visible-depth round-trip cost estimates for a $1000 leg pair are approximately SOXL 6.8bp, SOXS 8.2bp, TQQQ 8.5bp, SQQQ 11.4bp, KORU 20.7bp, MUU 30.0bp, TMF 37.5bp, and UVXY 39.8bp. Against the frozen net-70% distribution forecasts — SQQQ ~109bp, SOXS ~81bp, TMF ~72bp, KORU ~67bp — the strongest candidates pass a naive visible-cost screen. This is **not** alpha evidence: depth can be spoofed, adverse selection/finality costs are excluded, funding can move, basis convergence may consume the distribution, and exact amounts/selection are unknown. But the hypothesis is now economically meaningful rather than obviously impossible.

## Iteration 187 — on-chain multipliers independently corroborate net-70% pass-through (2026-12-16)

The public ERC/BEP-8056 multiplier tape provides strong structural evidence for the leveraged-distribution mechanism. Current cumulative multiplier excesses are SOXS 90.26bp, SQQQ 98.41bp, MUU 39.52bp, TQQQ 13.48bp, and SOXL 4.42bp. These are almost exactly 70% of the September 2026 distribution yields estimated from contemporaneous Yahoo dividend/price data: SOXS 86.4bp, SQQQ 98.1bp, MUU 40.0bp, TQQQ 13.5bp, and SOXL 4.6bp. This five-name correspondence is inference, not proof of exact crediting policy, but it independently corroborates two core assumptions: leveraged-ETF distributions are passed through to bStock holders by multiplier reinvestment, and the economically credited amount is close to 70% of gross.

Important exceptions/limits: TMF/KORU/UVXY still show multiplier 1.0 despite different forecast histories, so token listing timing, missing distributions, split handling, or issuer-specific processing must be resolved before treating them equally. MUU's separate $0.49981 December 10 capital-gain distribution has pay date December 17 and should produce a sharp multiplier test within the next day. No pending multiplier is visible yet for any frozen December event.

## Iteration 188 — exact venue snapshot corrections now control leveraged replay eligibility (2026-12-16)

Official Binance support notices show bStock dividend eligibility is based on exact record-date snapshots (for the September leveraged examples, 00:00 UTC), while conversion/deposits/withdrawals are suspended but spot trading is not. Existing immutable freezes use an approximate 01:00 UTC reference until the exact notice is captured. The replay layer on [PR #25](https://github.com/rexonce/marketzero/pull/25) now separates those concepts: frozen decision times never move, but final eligibility and exit alignment use the latest point-in-time exact venue snapshot correction. This prevents positions entered in the approximate-reference gap from being incorrectly credited with a dividend. Full targeted replay tests pass; commit `4da198d` is pushed.

This is also economically important: conversion suspension weakens the mint/redeem arbitrage channel precisely around the dividend atom. That can explain why the spot/perp basis may underreact, while also making the experiment a fragile small-capacity market-design anomaly rather than a scalable superintelligence edge.

## Iteration 189 — leveraged event replay is operationally ready before announcement week (2026-12-16)

The forward tape was validated for all eight frozen leveraged events: synchronized spot/perp entry pairs exist for every 300/900/1800/3600-second discovery branch. TMF perp quotes are much sparser than liquid names but still pair within the strict tolerance. A condensed leveraged-perp tape now retains only bookTicker/markPrice rows, reducing raw noise by roughly 12x; it is continuously refreshed and backfilled through the freeze window. The replay loop now points at the condensed tape, lowering the risk that event-week evaluation becomes a data-processing artifact rather than a market test.

This is infrastructure, not alpha. The important result is that missing data can no longer be confused with negative economics for the main quote/funding dimensions. Spot depth, perp depth, funding marks, quote tapes, issuer/public amount captures, and on-chain multipliers are all live before the ProShares and Direxion announcements.

## Iteration 190 — Binance documentation confirms the 30% withholding and automatic multiplier mechanism (2026-12-16)

Official Binance bStock documentation now confirms the exact structural assumptions behind the leveraged experiment: corporate actions are processed automatically through the multiplier, dividend value is reinvested rather than paid as cash, the net benefit is credited ahead of the traditional pay date, and US withholding tax is currently 30%. The September SOXL/SOXS/MUU/TQQQ/SQQQ support notices also confirm exact 00:00 UTC record-date snapshots and conversion/deposit/withdrawal suspensions while spot trading continues. This upgrades the net-70% multiplier correspondence from inference to documented mechanism. The remaining edge question is purely market pricing/execution: whether the perpetual basis, funding, liquidity, and hedge costs fail to compensate that documented dividend atom.

## Iteration 191 — Exact MUU capital-gain multiplier test is frozen before processing (2026-12-16)

Binance's captured official notice gives exact mechanics for the MUU short-term capital-gain distribution: snapshot `2026-12-10 01:00 UTC`, multiplier adjustment `2026-12-17 01:00 UTC`, amount `$0.49981`, with trading and conversion unaffected. IRS guidance indicates RIC net short-term capital-gain distributions are treated as ordinary dividends for foreign shareholders, so the central forecast is 30% withholding. Using MUUB prices around `$13–14`, the immutable forecast is a multiplier increment of roughly `250–269bp` under 30% withholding versus `357–384bp` under no withholding. This is a sharp structural test of tax/pass-through mechanics, not a trading edge because the eligibility snapshot had already passed before the Binance notice. Frozen artifact: `artifacts/muu_capgain_multiplier_forecast_freeze.jsonl`.

## Iteration 192 — Visible depth implies non-trivial capacity, but fees remain the largest certain cost (2026-12-16)

Latest synchronized depth-20 snapshots show that the leveraged distribution hypothesis is not merely a `$1,000` toy. Approximate one-sided pair-entry visible cost (spot buy impact plus perpetual sell impact, before fees) at `$10,000` per leg was about `5.9bp` for SQQQ, `5.9bp` for SOXL, `6.1bp` for TQQQ, `10.4bp` for KORU, and `11.9bp` for SOXS; even `$25,000` remained visible for SQQQ/TQQQ/SOXL/KORU/MUU/TMF in that snapshot. This is not executable proof because books vanish/adversely select and the two venues/legs must be synchronized. The larger certain cost is the conservative taker-fee stack: roughly `20bp` round-trip on the bStock spot leg plus `8bp` on the perpetual leg. Thus a `$10,000` SQQQ round trip might cost approximately `40bp` all-in before funding and basis adverse selection, still below the documented net-70% income-only forecast (~`75bp`) and trailing-median net forecast (~`109bp`), but with little room if the market basis adjusts. Capacity evidence improves the hypothesis; it does not validate alpha.

## Iteration 193 — Direct-stock conversion is a cheaper potential execution route, not yet validated (2026-12-16)

Official Binance materials state that bStocks can be converted 1:1 to/from the underlying share at zero conversion fee, while direct stock orders above `$340` cost about `5bp` per side versus regular spot bStock trading at `10bp` per side. SOXLB and SQQQB are explicitly shown on the bStock landing page. If leveraged direct shares are actually available for the target ETFs, a buy-stock/tokenize/untokenize/sell-stock round trip could cost about `10bp` rather than `20bp` on the long leg, before spread/impact and before conversion-suspension constraints. This is material because distribution snapshots typically occur one hour after conversion/deposit suspension. The route is therefore a hypothesis for a cheaper implementation, not evidence: availability of each leveraged direct share, exact conversion timing, corporate-action eligibility, quote quality, and post-processing resumption must be verified causally before it can enter the economic bar.

## Iteration 194 — SEC-yield income baselines are frozen as a second causal forecast family (2026-12-16)

For the ProShares events, a separate naive income baseline was frozen before announcement: quarterly gross distribution yield ≈ publicly available 30-Day SEC Yield / 4. The frozen estimates are `107.25bp` gross (`75.08bp` net at 70%) for SQQQ and `13.0bp` gross (`9.1bp` net) for TQQQ, using fact-sheet yields as of 2026-09-30. This is deliberately independent of the trailing-distribution weighted-median model (`155.8bp` gross for SQQQ, `19.3bp` for TQQQ). Comparing the two families against the announced amounts tests whether income run-rate or realized seasonal history is the better causal predictor. Artifact: `artifacts/leveraged_distribution_sec_yield_forecast_freeze.jsonl`.

## Iteration 195 — Pre-announcement basis is still far below the forecast dividend atoms (2026-12-16)

A synchronized one-hour spot/perp mid-basis sample (2026-12-16 01:00–02:00 UTC) found median bases of roughly `0.0bp` for SQQQ, `-8.1bp` for SOXS, `+8.3bp` for TQQQ, `+6.5bp` for TMF, and `+6.6bp` for KORU. Even treating these noisy executable-market differences as exact, they are far below the frozen net distribution forecasts for SQQQ/SOXS/TMF/KORU. This supports the market-design hypothesis that the dividend atom is not yet fully priced, but it is not alpha evidence: amounts remain unannounced, basis can gap at the notice/snapshot, quote staleness and liquidity noise are large, and positive basis may reflect unrelated sentiment/funding pressure. The forward replay output intentionally remains empty until the first post-reference exit horizon; this fail-closed design prevents incomplete event rows from masquerading as results.

## Iteration 196 — September historical replay shows the edge concentrated in inverse/high-income funds (2026-12-16)

A reproducible close-price replay of the five September leveraged distributions, using official issuer amounts, causal announcement/reference entry times, a conservative `28bp` fee stack, and no funding benefit, gives a sharper prior than the earlier loose screen. After fees under the net-70% scenario: SOXS was consistently positive at about `+45 to +56bp`; SQQQ was positive in every tested branch but ranged widely from only `+4bp` to `+54bp`; MUU was positive at roughly `+10 to +40bp`; TQQQ was mostly negative except weak 48h branches; SOXL was negative in every tested branch. The structural result is therefore not “all leveraged ETF distributions are alpha.” It is specifically a high-distribution/inverse-fund market-design mismatch, with SQQQ/SOXS as the clean September examples. This exactly motivates the frozen December emphasis on SQQQ/SOXS/TMF/KORU, while also warning that forecast or basis error can erase the edge. Funding, exact intraday executable liquidity, multiplier timing, and adverse selection are not yet included in this close-price replay.

## Iteration 197 — Official Direxion distribution API discovery closes the December amount-capture gap (2026-12-16)

Direxion's public Next.js infrastructure exposes `https://www.direxion.com/api/funds`, a complete official fund-data JSON endpoint that bypasses the product-page Cloudflare problem without circumventing access controls. It includes point-in-time distribution rows with exact income/short-term/long-term capital-gain components and record/ex/pay dates. The endpoint already shows the MUU `$0.49981` short-term capital-gain row and exact historical distributions for SOXS/SOXL/TMF/KORU. This is a major closed-loop improvement: December amount capture no longer depends on Nasdaq/Yahoo lag or incomplete calendar scraping. The recorder now captures Direxion official rows alongside ProShares official rows and Yahoo secondary evidence.

## Iteration 198 — GraniteShares monthly events are now frozen before amount publication (2026-12-16)

The leveraged-universe investigation found another official issuer data channel: GraniteShares product pages expose public Azure distribution endpoints with future monthly schedule rows. INTW, MVLL, SKDD, and SKUU all have potential `2026-12-29` distribution rows whose amounts are currently null. These four events were therefore frozen immutably at `2026-12-16T02:15:26Z`, before any amount publication, expanding the forward experiment from 8 to 12 events. The GraniteShares funds currently show little/no historical distribution, so they are likely controls rather than high-yield candidates; that is valuable because it tests whether the framework avoids treating every scheduled leveraged ETF as a payout. Official capture now covers ProShares, Direxion, GraniteShares, Binance notices, and Yahoo secondary evidence.

## Iteration 199 — the forward leveraged universe is now complete enough for the December event cluster (2026-12-16)

Two additional causal discoveries materially expand the experiment. GraniteShares official endpoints expose future monthly distribution schedule rows for INTW/MVLL/SKDD/SKUU on 2026-12-29 with amounts still null, and Tradr's official capital-gain PDF lists SNXX for 2026-12-28 with amount TBD. All five events were frozen immutably before any amount publication, bringing the forward cluster to 13 events. A new causal trailing-distribution forecast batch was appended at `2026-12-16T02:21:12Z`: the five new names correctly have zero-evidence/zero forecasts, while the original high-income candidates remain unchanged (SQQQ about 109bp net70, SOXS 81bp, TMF 72bp, KORU 67bp). This is important because SNXX may still carry a large unpublished capital gain despite no trailing distribution baseline; only official issuer capture can resolve it. Live futures depth and condensed tape coverage were expanded to all 13 candidates. A review bug was also fixed: exact Direxion/GraniteShares amounts now outrank later rounded Yahoo duplicates, and Tradr official PDF amounts are ranked as issuer evidence.

## Iteration 200 — Tradr capital-gain atoms can be much larger than quarterly income distributions (2026-12-16)

External issuer evidence materially raises the ceiling of the leveraged-distribution hypothesis. Tradr's official December capital-gain PDF shows final/estimated per-share distributions that are enormous relative to pre-ex prices: LITZ paid `$3.28604` income plus `$24.08994` short-term capital gain and its raw price fell from about `$32.15` to `$4.53` on the ex-date; LRCU paid `$6.62367` and fell from about `$14.04` to `$6.74`; UNX has an estimated `$13.74325` short-term gain. These are not rounding errors or split mismatches: the raw ex-date price drops approximately match the distributions. SNXX is explicitly scheduled for `2026-12-28` with amount still TBD, and the recorder now captures the official PDF hash/row every five minutes even while the amount is pending.

This makes SNXX the highest-upside forward experiment in the current cluster, but also the highest-uncertainty one: trailing distributions are zero, current visible pair-entry cost is roughly `22.7bp` before fees at `$10k`, and funding is currently positive for the short-perp hedge (~`2.15bp` per 8h). The correct causal posture is not to enter blind; it is to measure issuer amount publication, funding, basis, depth, and exact multiplier processing forward. The giant Tradr examples prove the distribution-atom mechanism can dominate every cost when it occurs, but they do not yet prove the market fails to price it.

## Iteration 201 — SNXX is a high-upside but probably zero/low-distribution control, not a blind long candidate (2026-12-16)

Deeper issuer financial research weakens the naive SNXX capital-gain narrative. Tradr's audited July 31, 2026 financials show SNXX had about `$1.398bn` net assets but a `$473.3m` accumulated deficit, including roughly `$548.1m` net realized losses on purchased options/swaps. Since then SNDK collapsed from about `$220` in September to about `$86`, while split-adjusted SNXX fell from about `$140` to `$15`, forcing the December 1-for-8 reverse split reflected in the bStock multiplier `0.125`. That does not prove the December 28 capital-gain amount is zero — tax accounting can differ from GAAP and later trading can realize gains — but it makes a large positive distribution far less certain than the TBD calendar row alone suggested. By contrast, the inverse SNDQ fund is the economically natural big-gain candidate, yet it is not available as a Binance bStock. This is exactly why the expanded freeze includes zero-evidence controls rather than treating every leveraged calendar row as alpha.

The point-in-time learning infrastructure is now stronger: a dedicated recorder archives the full 81-row Tradr distribution notice whenever the official PDF changes, including TBD/estimated/final states for every fund. This creates a causal dataset for learning when estimates appear, how often they revise, and whether distribution size can be predicted before publication.

## Iteration 202 — cross-sectional Tradr evidence sharpens the economic mechanism (2026-12-16)

A first 29-event final-row study of the Tradr notice shows a clear but imperfect mechanism. Inverse single-stock funds were the reliable nonzero payers: all ten nonzero final rows were inverse funds except the unusual LRCU case, while most long funds paid zero. The largest distributions occurred when the underlying had fallen sharply over the prior 30–90 days, making the inverse leveraged exposure profitable (for example IREN, AAOI, APLD, ORCL, and LITE inverse funds). This supports the core structural thesis: inverse leveraged ETFs can generate large collateral/financing income plus realized trading gains, while long leveraged ETFs often have little distributable income after financing costs, volatility drag, and realized losses. It also explains why SQQQ/SOXS/UVXY are structurally more interesting than TQQQ/SOXL and why SNXX is a weak long-side candidate despite the eye-catching TBD row.

The same evidence warns against a simple predictive model: LRCU paid a large capital gain despite weak recent long-side performance, so tax-realization/redemption history can dominate naive directionality. The correct machine-learning problem is therefore zero-inflated, small-sample, and event-driven; direction and recent underlying returns are useful priors, not sufficient predictors. Current visible execution costs reinforce the filter: at roughly `$10k` pair entry, liquid SQQQ/SOXL/TQQQ cost only `6–11bp`, while INTW/MVLL/SKDD/SKUU/UVXY cost roughly `44–64bp` before fees. Even a correct distribution forecast can be uneconomic in the illiquid names.

## Iteration 203 — the bStock rebase structure explains why the dividend atom may not appear in spot price (2026-12-16)

Official Binance and BNB Chain documentation clarify the mechanism: bStocks remain 1:1 convertible with the underlying share, while ERC-8056 uses a UI multiplier to scale displayed balances for splits and dividend reinvestment. Therefore the economic dividend benefit does **not** need to appear as a higher pre-ex bStock spot price. If a holder has 100 tokens and the multiplier rises from 1.00 to 1.01, the displayed share balance becomes 101 while each token still tracks/converts as one current share. The token price can remain anchored to the underlying while the dividend value accrues through quantity.

This is a crucial market-design insight: unlike an ordinary stock, where pre-ex price embeds dividend entitlement and then drops, the bStock spot price may stay pinned to the underlying share price both before and after the event because entitlement is carried by the rebase multiplier. The efficient-market adjustment must therefore occur mainly in the perpetual — a pre-ex discount, negative funding that shorts must pay, wide execution costs, conversion suspension, or illiquidity. This makes the experiment sharper: if the perpetual also stays near parity and funding remains near zero through the snapshot, the structural mismatch is real rather than merely mis-measured spot entitlement. It still does not prove exploitability after depth, fees, funding response, and market-maker repricing.

## Iteration 204 — on-chain supply shows the inverse-income trade is severely capacity-constrained (2026-12-16)

The multiplier recorder now also captures public ERC-8056 `totalSupply`, allowing a direct capacity comparison between bStock spot backing and perpetual open interest. Approximate current bStock backing versus Binance perp OI is: SOXS `$1.9m` versus `$54.4m` (29x), SQQQ `$1.2m` versus `$12.3m` (10x), KORU `$7.8m` versus `$47.6m` (6x), SOXL `$40.8m` versus `$191.6m` (5x), SNXX `$4.2m` versus `$16.5m` (4x), while TQQQ is closer at `$15.6m` versus `$23.3m` (1.5x). This is a major economic constraint: even if the SQQQ net-70% dividend forecast (~`109bp`) is correct, the entire visible bStock float would only carry roughly `$13k` of net dividend credit before costs. A `$10k` research position is meaningful; a scalable hedge-fund trade is not.

This scarcity also helps explain why the anomaly can exist: there is not enough bStock supply for crypto-native market makers to close the dividend/basis gap, while traditional ETF arbitrageurs face conversion, jurisdiction, funding, and operational frictions. Supply can expand if new underlying shares are tokenized, so the new forward supply tape is itself a causal capacity signal. Capacity evidence does not invalidate the trade; it defines its ceiling and makes execution quality more important, not less.

## Iteration 205 — September basis shows partial, not complete, dividend pricing (2026-12-16)

Hourly synchronized spot/perp closes around the September events show direct evidence of how the market prices leveraged distributions. SQQQ's median basis moved from about `-5bp` in the baseline week to `-22bp` in the final six pre-snapshot hours, then reverted to about `+6bp` in the first 24h after the snapshot. That is the correct direction for dividend pricing — the perpetual traded at a discount — but the adjustment was only tens of basis points versus a roughly `156bp` gross / `109bp` net-70% forecast distribution. TQQQ shifted only about `5bp` negative versus a `19bp` gross distribution; SOXS/SOXL showed little or no negative adjustment. This is stronger causal evidence than raw PnL alone: the market partially recognizes the dividend atom, especially in SQQQ, but historically did not fully price it.

Open-interest/positioning archives add a second clue: SQQQ perpetual OI roughly tripled into the September snapshot and top-trader position ratios became much more short-biased, while TQQQ/MUU OI also rose sharply. Some sophisticated participants were therefore already aware of the event. The anomaly is not invisible; it is a partially arbitraged, capacity-constrained market-design gap. That is exactly the kind of edge that can disappear quickly and must be evaluated forward with basis, funding, depth, and supply rather than assumed from one historical episode.

## Iteration 206 — leveraged-distribution paper policy is now frozen before amount publication (2026-12-16)

The research loop has moved from pure counterfactual shadows to an explicit prospective paper-trading policy. The immutable policy artifact at `artifacts/leveraged_distribution_policy_freeze.jsonl` freezes `leveraged_distribution_event_carry_v1_conservative` before any December issuer amount publication. At one hour before each venue snapshot, the system will evaluate at most three positive-edge candidates per ex-date using only point-in-time evidence: exact issuer/Binance/Tradr amount if captured, otherwise the frozen trailing forecast; conservative net-70% withholding; a fixed `28bp` round-trip fee; visible top-of-book spread cost; conservative convergence cost for a discounted perpetual; expected funding cost/benefit; and a `10bp` safety margin. Missing amount, quote, synchronization, or funding evidence fails closed to cash.

This is a true paper-trading gate rather than a retrospective best branch: decisions will be appended immutably to `artifacts/leveraged_distribution_policy_decisions.jsonl` at the fixed decision times (00:00 UTC on Dec23, Dec28, and Dec29), while the broader shadow replay still evaluates all counterfactual entry/exit branches. The policy is intentionally conservative and small (`$1000` per leg); it is designed to test whether the market-design mismatch survives forward costs, not to maximize capacity. No live-trading authorization or validated edge exists.

## Iteration 207 — official fee documentation makes the conservative cost gate stricter than necessary, but deliberately so (2026-12-16)

New official Binance evidence confirms three execution facts. First, the zero-maker-fee promotion for all bStock spot pairs is extended through `2026-12-31 23:59 UTC`, covering the December leveraged-distribution events. Second, direct US stock/ETF orders cost about `5bp` per side at base VIP for orders above `$340`, with zero regulatory fees absorbed by Binance and zero 1:1 stock↔bStock conversion fees. Third, Binance's fee page explicitly confirms the default `30%` US dividend withholding before credit. These facts strengthen the economic plausibility of the event-carry mechanism and imply that the frozen policy's fixed `28bp` round-trip fee is very conservative if passive/convert execution is available.

The policy is nevertheless not relaxed ex post. Maker execution has adverse-selection and non-fill risk, direct-stock conversion timing around the exact snapshot is unvalidated, and illiquid bStock books can dominate fee savings. The conservative gate is therefore a feature: any positive forward result is more convincing, while missed marginal trades are acceptable research cost. A later v2 policy can separately test maker/convert execution, but only after v1 evidence is evaluated rather than silently replacing it.

## Iteration 208 — passive spot execution shows severe adverse selection in first live bStock evidence (2026-12-16)

A conservative end-of-visible-queue diagnostic on the first hours of live bStock book/trade capture shows the central execution dilemma. Filled passive orders often lose more to adverse selection than they gain from spread capture: approximate combined buy+sell 30s net markouts are about `-19bp` for SQQQ, `-16bp` for SOXS, `-16bp` for TQQQ, `-10bp` for SOXL, and `-21bp` for SNXX. Wide-book names are worse: KORU filled passive buys/sells lose roughly `-24bp`/`-17bp` individually, while unfilled orders miss favorable moves. TMF almost never fills at the touch inside 60s. This is exactly the adverse-selection problem predicted by market-microstructure literature and independently observed in Binance futures.

Zero maker fees therefore do **not** imply low-cost execution. Passive execution may still be cheaper than the conservative `28bp` taker model for liquid names, but it is risky, stochastic, and negatively selected; taker execution is immediate but fee/spread expensive. This raises the value of direct-stock/convert routes and makes execution timing a first-order part of the leveraged-distribution hypothesis rather than an implementation detail.

## Iteration 209 — ProShares announces after the US close, creating a real venue segmentation window (2026-12-16)

Official ProShares documentation states that December distributions will be announced **after the close of business on December 22**, with ex-date December 23. This is a crucial market-design fact: the exact amount becomes knowable only after direct US equity trading is closed, while the Binance bStock/perp snapshot occurs later that evening. Direct-stock arbitrageurs therefore cannot use ordinary market-hours execution in the final pre-snapshot window; they must use tokenized bStocks, offshore venues, or wait until the ex-date when the dividend entitlement is gone. This creates a structural segmentation window that helps explain why the Binance perpetual may not fully price the dividend atom.

This evidence strengthens the causal logic of the frozen experiment: the inefficiency is not merely “the market does not know the dividend,” but “the market learns the amount at a time when the cheapest traditional arbitrage channel is closed.” It also means the frozen `reference-1h` decision is correctly positioned inside the segmentation window. The hypothesis remains unproven because crypto-native market makers can still hedge with perps/underlying derivatives and may adjust bStock/perp basis despite the close.

## Iteration 210 — reproducible spot queue validation sharpens the cost ranking (2026-12-16)

The passive-execution diagnostic is now implemented reproducibly in `scripts/validate_binance_spot_queue_execution.py` on [PR #32](https://github.com/rexonce/marketzero/pull/32), with synthetic fill/timeout regression tests and output artifact `artifacts/binance_spot_queue_execution_validation.json`. Across 87,250 conservative episodes in the first live hours, overall fill rate was only `10.3%`; liquid leveraged names filled often but with negative markouts, while wide names barely filled. Exact examples at 30s: SOXL buy/sell filled net `-3.8bp`/`-6.4bp`; SOXS `-9.6bp`/`-7.1bp`; SQQQ `-11.6bp`/`-6.7bp`; TQQQ `-7.3bp`/`-8.0bp`; KORU `-23.5bp`/`-16.8bp`. This validates Iteration 208 rather than relying on an ad hoc scan.

Combined spot+perp top-of-book spreads currently imply very different taker cost barriers: SOXS about `5.4bp`, TQQQ `4.8bp`, SOXL `6.8bp`, SQQQ `10bp`, KORU `20.6bp`, and TMF `26bp` before fixed fees. Under the frozen v1 cost model, only SOXS/SQQQ are clearly strong candidates on trailing net-yield forecasts, while KORU/TMF are marginal and TQQQ/MUU/SOXL are uneconomic. This is exactly why the policy is cross-sectional rather than blindly trading every distribution.

## Iteration 211 — issuer history shows why amount uncertainty must be explicit, not hidden in point forecasts (2026-12-16)

Direct Direxion API evidence confirms that the December income amounts will be published **after market close on Dec28** for the Dec29 ex-date, mirroring ProShares' after-close segmentation window. It also exposes large distribution instability. KORU paid a very large December 2025 income distribution but no visible September 2026 distribution and only a small March 2026 distribution; split-invariant trailing yields range from about `3bp` to `195bp`. The frozen weighted-median forecast (`95bp` gross) is therefore highly uncertain, unlike SOXS (`106–123bp` interquartile range), SQQQ (`140–195bp`), and TMF (`102–116bp`), whose histories are comparatively stable.

This does not contaminate the forward policy: exact issuer amounts should normally be captured after the close and before the fixed decision time. It does mean forecast fallback rows must be interpreted with their dispersion, not as point truths. Under current costs, KORU/TMF are only marginal even before uncertainty penalties, while SOXS/SQQQ remain the robust candidates. If exact amounts arrive, they replace forecasts causally; if they do not, missing or uncertain evidence should bias toward cash rather than heroics.

## Iteration 212 — first forward funding-forecast evaluation favors the exchange-stream persistence benchmark (2026-12-16)

The first post-settlement evaluation of the causal impact-premium forecasts is now available for the `2026-12-16 00:00 UTC` funding boundary across 310 forecast rows in 10 equity-perp symbols. Results must still be treated as proxy evidence because actuals are the final pre-boundary markPrice stream rates rather than archived official settlement rows, but target confirmation was explicit. In the clean `interval_files_complete` coverage class (`n=230` rows), simple exchange-stream persistence had the best error: MAE `0.367bp`, Spearman `0.790`. The 30m median impact model had MAE `0.630bp`, Spearman `0.701`; the mechanism-aware version had MAE `0.636bp`, Spearman `0.691`. Raw/latest impact premium was much worse (MAE `2.10bp`) and positively biased.

This is an important falsification result. The mechanism model is directionally informative but does **not** beat the exchange's own already-causal funding estimate once that benchmark is included. That does not make the research useless — it validates the measurement pipeline and clarifies the correct benchmark — but it removes any claim of forecasting superiority. Funding-carry research should therefore focus on persistence/regime/selection economics rather than pretend the impact model is currently alpha.

## Iteration 213 — live same-venue forward paper replay shows basis compression overwhelming funding so far (2026-12-16)

The executable same-venue paper replay for the immutable `2026-12-15 20:00 UTC` funding-forecast portfolio (CRCL `25%`, NVDA `25%`, remainder cash) is now live. At `03:09 UTC`, the portfolio's weighted result before fees was `-1.89bp`: funding contributed `+0.61bp`, but price/basis movement cost `-2.49bp`. Both names showed the same mechanism — entry perp premium over spot widened rather than compressed: CRCL basis moved from `+9.75bp` to `+14.76bp`, NVDA from `+5.82bp` to `+10.87bp`, costing roughly `5bp` each to the short-perp hedge. After the conservative full `28bp` round-trip fee and financing drag, the mark-to-market result is about `-16.0bp` on total paper capital, though the position is still open and the full fee is intentionally punitive.

This is exactly the kind of forward falsification the loop needs. Positive funding exists and was captured (`1.63bp` CRCL, `0.85bp` NVDA at the 00:00 settlement), but it is small relative to ordinary basis noise. Even if the position later recovers, funding carry cannot be evaluated from funding cash alone; synchronized executable basis is first-order. There is still no validated edge.

## Iteration 214 — causal basis mean reversion is the strongest new same-venue research lead, but candle-noise falsification is mandatory (2026-12-16)

A new cross-sectional test across 89 Binance equity-perp symbols found strong causal mean reversion in spot/perp basis. Using only rolling prior settlement observations (30 settlements ≈10 days, excluding the current bar), the correlation between current rolling basis z-score and the next 8h basis change was about `-0.413` across `16,051` settlement rows. The effect remains strong in liquid large-cap names: NVDA `-0.453`, TSLA `-0.539`, GOOGL `-0.524`, MU `-0.608`, CRCL `-0.518`, INTC `-0.610`. Pooled deciles are economically large: the lowest-z decile saw average next-8h basis change `+17.3bp`, while the highest-z decile saw `-18.2bp`.

This matters because a long-spot/short-perp carry position profits when basis compresses. Positive funding alone is not sufficient: rows with positive current funding actually averaged negative next-8h carry (`-1.60bp`) because positive-funding regimes often continue widening before they compress. The correct target is therefore **funding minus future basis change**, not funding alone.

However, this is not yet alpha. Hourly candle closes are not synchronized executable quotes; spread/staleness noise mechanically creates apparent mean reversion, especially because liquid-name basis variation is only a few bp. The result must now be validated with synchronized live bookTicker quotes and conservative queue execution. The next implementation should be a causal basis-carry ML validation and a forward research-only z-gated paper shadow; no live-trading implication yet.

## Iteration 215 — basis-aware ML is predictive but liquidity/execution make the edge fragile (2026-12-16)

The first causal walk-forward basis-carry validation is complete across ordinary equity perpetuals after excluding leveraged/inverse ETFs. The target was correct in structure: next-8h funding minus next-8h perp/spot basis change. Walk-forward ridge models were highly predictive in cross-section (`mean rank IC ≈0.54`), far above funding-only (`≈-0.04`) and above a transparent z-score baseline (`≈0.28`). But economic value was dominated by measurement/liquidity frictions:

- All symbols, top 8: ridge mean gross carry about `23.1bp` per 8h before cost.
- Rolling-liquidity ≥ `$100k/hour`: gross falls to about `10.45bp` per 8h.
- Rolling-liquidity ≥ `$500k/hour`: gross falls to about `5.53bp` per 8h.
- At that liquid threshold, a `5bp` round-trip cost already makes the strategy negative; only an unrealistically clean ~`2bp` all-in execution path leaves margin.
- Funding-only selection remains negative before cost, confirming that funding cash alone is not the tradable signal.

The model’s high rank IC is still important evidence that basis mean reversion exists, but much of the apparent profit may be close-price/spread/staleness noise rather than executable quote movement. This is not validated alpha. The next correct step is a synchronized live-quote forward z/carry shadow with queue-aware execution, not further backtest tuning.

## Iteration 216 — synchronized live quotes confirm basis mean reversion, but magnitude is execution-cost fragile (2026-12-16)

A direct check of the synchronized live CRCL/NVDA top-of-book tape confirms that the mean-reversion phenomenon is not purely an hourly-candle artifact. Using minute-aligned receive-time quotes, deviation from the trailing 60-minute median basis had strong negative correlation with the next basis change: at 60 minutes about `-0.63` for CRCL and `-0.51` for NVDA. Positive deviations greater than `2bp` subsequently compressed on average by about `2.3–2.5bp` over 60 minutes; negative deviations widened by about `1.6–2.4bp`.

This is real microstructure evidence, but it is not yet executable alpha. The average reversion is only a few bp, while crossing spot+perp spreads, visible depth impact, and adverse selection can consume several bp. Receive-time quote alignment is also imperfect because Binance spot REST rows lack exchange timestamps. The correct use of this result is the already-frozen forward basis-gated paper experiment, not live trading or further backtest confidence.

## Iteration 217 — leveraged-ETF distribution economics are structural interest/financing income, not magic yield (2026-12-16)

External issuer/prospectus research sharpened the strongest remaining lead. Direxion's own taxable-distribution note confirms that distributions reduce NAV dollar-for-dollar and are economically neutral for a trader in the traditional market. ProShares' official 2026 year-end capital-gain estimates (published Nov19) list only MRGR/UPV/TTT and state that remaining ProShares funds are not expected to pay year-end capital-gain distributions. Therefore, the TQQQ/SQQQ December anomaly is primarily a **quarterly income-distribution** problem, not a capital-gain surprise.

The income mechanism is structural. SQQQ holds Treasury bills, repos, and money-market collateral. Its Feb2026 NPORT schedule showed investments of about `143.7%` of net assets because inverse exposure generates liabilities/collateral economics beyond a simple 100% cash fund. With a 3-month Treasury yield around `4.39%` on Dec15, collateral income alone can plausibly support large quarterly distributions after the ~`0.94%` expense ratio; inverse swap/futures financing may add or subtract more. Long leveraged ETFs face the opposite financing drag. This explains why inverse leveraged ETFs are reliable payers while many long leveraged single-stock ETFs pay zero.

This strengthens the research hypothesis: the anomaly is a **venue-settlement mismatch**. In traditional markets the ETF price drops by the distribution. In the bStock/perp system, bStock quantity is reinvested net of withholding while the perp does not charge the distribution as a separate cash flow. Efficient markets should encode the expected distribution in the pre-ex basis; September evidence suggested only partial pricing. The forward events remain the real test, and there is still no free-money conclusion.

## Iteration 218 — exact fixed-hedge accounting confirms the basis-ML verdict rather than rescuing it (2026-12-16)

Devin Review correctly falsified four details in the first basis-aware carry validation on [PR #38](https://github.com/rexonce/marketzero/pull/38): the feature universe had been conditioned on future exit completeness, raw basis change was not identical to fixed-quantity cash carry, empty feature-valid batches could abort validation, and dividend blackouts used event evidence before proving when that evidence was public. All four were corrected and the full test suite passed. The corrected target now uses exact fixed-quantity spot/perp returns and scales funding cash by settlement-perp price over entry-perp price; dividend exclusions require explicit publication/capture evidence before the decision.

The corrected walk-forward outcome did **not** rescue the strategy. Liquid-universe ridge carry remains about `5.54bp` per 8h before execution cost at the `$500k/hour` liquidity threshold, versus `2.41bp` for the transparent z baseline and `0.18bp` for funding-only. Rank IC remains high (`≈0.55`), but that is prediction skill, not executable profit. This is a useful negative result: the model is now causally cleaner, yet still not economically validated. The live synchronized-quote forward gate remains the decisive test.

## Iteration 219 — distribution capture now has positive endpoint-health evidence, closing an operational blind spot (2026-12-16)

A forward experiment can fail silently if an issuer endpoint is down and the system merely records “no amount visible.” The point-in-time leveraged-distribution recorder on [PR #25](https://github.com/rexonce/marketzero/pull/25) therefore now appends an explicit `distribution_recorder_scan_status` row on every scan, recording each issuer/Yahoo endpoint as `ok` or `error` with row counts. The first corrected scan at `2026-12-16T03:49Z` verified all 26 endpoint queries as successful: 13 Yahoo, 5 Direxion, 4 GraniteShares, 3 ProShares, and 1 Tradr. This means “no ProShares/Direxion amount yet” is now affirmative negative evidence, not ambiguity.

Fresh synchronized quotes also show why basis must be measured at decision time rather than assumed. Around `03:48 UTC`, executable entry basis for SQQQ was approximately zero while SOXS was about `-11.8bp`, KORU `-12.0bp`, TMF `+6.6bp`, and TQQQ zero; a stale five-minute tape had shown materially different signs. The frozen policy correctly requires fresh synchronized pre-decision quotes and fails closed otherwise. No new trade edge is inferred from these snapshots; they are operational readiness evidence for the Dec23/28/29 forward tests.

## Iteration 220 — decision/replay automation is now persistent, and a fixed-horizon multiplier accounting bug was removed before the events (2026-12-16)

The leveraged-distribution experiment no longer depends only on session reminders. The VM supervisor now keeps two additional research-only loops alive: one freezes immutable policy decisions at each fixed pre-event decision time, and one replays entered decisions after their fixed exits. Both use append-only dedupe, so reminder execution and cron supervision can overlap without rewriting history.

A live integration test using the raw futures tape completed successfully in about `10.5s` for one symbol. It found synchronized SQQQ spot/perp/mark inputs with quote ages below ~`1s`, evaluated the dummy decision, and correctly selected cash because no amount evidence existed. This confirms the operational pipeline can use fresh raw quotes rather than relying on the deliberately trailing condensed tape.

Review of the replay accounting also exposed a real bug: exact multiplier credits that became effective **after** a fixed exit were previously marked into that fixed-horizon branch anyway. That would have overstated returns whenever Binance processed a distribution after the 24h exit. The fixed branch now treats post-exit credits as unavailable cash for that horizon while retaining them as longer-horizon diagnostics. This correction is on [PR #25](https://github.com/rexonce/marketzero/pull/25) before any December leveraged-distribution decision or replay row exists.

## Iteration 221 — N-PORT structure independently explains the distribution cross-section, but also exposes why long funds are fragile (2026-12-16)

A new causal structural forecaster on [PR #25](https://github.com/rexonce/marketzero/pull/25) now freezes leveraged-ETF distribution estimates from the latest public SEC N-PORT filing, the latest causally public Treasury 3-month yield (`4.39%` on Dec15), trailing underlying-proxy income yield, and documented expense assumptions. The immutable artifact is `artifacts/leveraged_distribution_structural_forecast_freeze.jsonl`. No filing filed on the same calendar day as the freeze is accepted, avoiding publication-time lookahead.

The key structural variable is collateral/cashlike assets as a percentage of NAV. Latest public filings show SQQQ cashlike assets near `168%` of NAV, MUU `126%`, SOXS `105%`, KORU `66%`, SOXL `55%`, TMF `45%`, and TQQQ `37%`. This alone explains why inverse/collateral-heavy funds can distribute meaningful income while long leveraged funds often distribute little. The frozen central estimates are: SQQQ `161bp`, MUU `120bp`, TMF `104bp`, SOXS `90bp`, KORU `85bp`, SOXL `48bp`, and TQQQ `26bp` gross quarterly distribution yield. These are broadly consistent with the trailing weighted forecasts for SQQQ (`156bp`), SOXS (`115bp`), TMF (`103bp`), KORU (`95bp`), and TQQQ (`19bp`), providing independent cross-validation. The SOXL divergence is large (structural `48bp` versus trailing `7bp`) and should be treated as uncertainty, not alpha.

N-PORT swap legs add a crucial caveat. Inverse funds receive financing legs (SOXS: about `300%` notional at SOFR plus weighted `5.92%`; SQQQ: `294%` at FEDL plus `0.83%`), while long funds pay financing legs (TQQQ: `249%` at FEDL plus `1.24%; SOXL: `231%` at an implied weighted spread around `8.67%`; KORU/MUU even higher). These financing cashflows dominate total-return economics, but the central distribution model deliberately excludes them because their tax/accounting treatment as distributable ordinary income is fund-specific and uncertain. They are recorded only as diagnostics. This is precisely the kind of structural mechanism a superintelligence loop must model: distribution yield is not magic; it is collateral income, direct holdings income, expenses, financing terms, and tax character interacting with venue settlement rules.

## Iteration 222 — causal N-PORT validation is strong cross-sectionally, and the equal-weight ensemble is now frozen (2026-12-16)

The structural collateral model was walk-forward validated on 79 completed quarterly leveraged-ETF distribution events. For each event the model used only the latest N-PORT filing publicly filed before a decision timestamp eight days before the ex-date, the prior Treasury 3-month yield, trailing underlying-proxy income, and current expense assumptions. Results: structural MAE `28.1bp`, Pearson `0.776`; trailing-distribution baseline MAE `27.8bp`, Pearson `0.757`; equal-weight ensemble MAE `25.0bp`, Pearson `0.802`, overall Spearman `0.808`. Most importantly for cross-sectional candidate selection, mean per-date rank correlation was `0.782` structural, `0.794` trailing, and `0.809` ensemble across 11 dates with at least four funds. This is strong evidence that the model understands the distribution mechanism, not yet evidence that the venue misprices it.

Official ProShares distribution FAQs independently validate the central design: distributions come from net investment income on debt securities, money-market instruments, and dividend-producing equities net of expenses; inverse funds can pay income because derivatives leave cash available to invest at prevailing interest rates. The swap financing legs remain economically important but are not treated as reliable distributable ordinary income in the central model.

A pre-announcement equal-weight ensemble is now immutably frozen in `artifacts/leveraged_distribution_ensemble_forecast_freeze.jsonl`: SQQQ `158.5bp`, TMF `103.1bp`, SOXS `102.5bp`, KORU `89.9bp`, MUU `79.6bp`, SOXL `27.0bp`, and TQQQ `22.5bp` gross distribution yield. The operational decision loop now uses this ensemble only as fallback when exact point-in-time issuer evidence is absent; exact issuer/Binance/Tradr amounts still dominate. This improves the forward experiment without rewriting any immutable decisions.

## Iteration 223 — GraniteShares/Tradr filings resolve the accounting boundary and add a new structural forward test (2026-12-16)

The remaining accounting question is now much sharper. GraniteShares' audited June2026 financial statements explicitly separate **interest income and operating expenses in net investment income** from **realized gain/loss on total-return swaps**. Financing embedded in total-return swaps therefore appears primarily in realized derivative economics, not as a simple interest-expense line that mechanically erases collateral interest income. This supports using collateral interest minus fund operating expenses as the central distributable-income model, while keeping swap financing as a diagnostic rather than a central income term. It also explains historical zero distributions: for example INTW had about `$2.42m` interest income but about `$2.98m` net expenses, producing a net investment loss; zero past distributions are therefore not evidence that current collateral income must remain zero.

Four implementation defects were corrected on [PR #25](https://github.com/rexonce/marketzero/pull/25): Treasury Bills categorized as `DBT` are now recognized as cashlike when the title identifies Treasury bills; OBFR floating-rate financing legs are parsed; N-PORT `repPdDate` is used as the holdings date rather than fiscal-year-end `repPdEnd`; and a trailing `no_evidence` zero no longer dilutes a structural-only forecast. The corrected SEC mappings were directly verified: INTW `S000088287`, MVLL `S000090913`, SKUU `S000105524`, and SKDD `S000105525`. SNXX remains excluded from the income model because its Dec28 event is an estimated capital-gain/income TBD event whose dominant term may be realized swap gain, not recurring collateral income.

A corrected structural/ensemble batch was frozen before issuer amounts. New monthly-frequency structural-only estimates for Dec29 are MVLL `84.4bp`, INTW `51.7bp`, SKDD `34.5bp`, and SKUU `20.8bp` gross. Latest public N-PORT collateral ratios are large: MVLL `266%` of NAV, INTW `177%`, SKDD `144%`, and SKUU `91%`. These are deliberately `very_low` confidence because monthly frequency, rapid fund growth, financing treatment, and zero prior distributions create major uncertainty. The important point is that they are now immutable forward predictions rather than post-announcement rationalizations.

## Iteration 224 — live leveraged-ETF basis still prices only a small fraction of expected distributions (2026-12-16)

A synchronized analysis of the live leveraged bStock/perp top-of-book tape (Dec15 20:00 UTC through Dec16 04:00 UTC) shows that expected distributions are still not efficiently encoded in executable basis. Median executable entry basis over the tape was about `-9.1bp` for SOXS, `-4.0bp` for SQQQ, `+4.6bp` for TQQQ, `0.0bp` for MUU/SNXX, and `+3.3bp` for TMF. In the latest partial hour, SOXS remained around `-9.8bp` and SQQQ around `-2.0bp`, versus ensemble gross distribution forecasts of roughly `102.5bp` and `158.6bp` respectively (`71.8bp` and `111.0bp` net of modeled 30% withholding). Even allowing for noise, visible spreads, and the fact that funding can move, the perpetual discount is an order of magnitude smaller than the distribution atom.

This reproduces the September pattern in forward data: the market partially prices SQQQ/SOXS but does not fully price the distribution. Positive or near-zero basis in MUU/SNXX/TQQQ is even stronger evidence that the crypto perpetual is anchored to spot price rather than dividend-adjusted forward value. None of this yet proves exploitable profit. The binding constraints remain fixed fees, visible depth, adverse selection, exact multiplier timing, funding response, possible post-close repricing, and capacity. But the live-basis evidence now makes the mismatch a direct forward market observation rather than only a historical PnL artifact.

## Iteration 225 — Granite distribution timing required a second correction: annual declaration, quarterly effective accrual (2026-12-16)

The first Granite structural batch used a monthly accrual divisor because the issuer API exposes monthly placeholders. That was too naive: the statutory prospectus says net-investment-income dividends are declared/paid **at least annually**, while capital gains are generally annual. The monthly rows are scheduling placeholders and prior nulls are not evidence of monthly zero amounts. However, using a full annual divisor would also be wrong because the current collateral regime emerged only recently: INTW had no cashlike assets in early 2025 N-PORTs, then moved to roughly `157%`, `204%`, `252%`, `219%`, and `177%` of NAV across the subsequent quarterly snapshots; MVLL similarly moved from low double-digit collateral ratios to `153–266%`. Audited interest income through June2026 was small because the large Treasury-collateral base was not present for the whole year.

The corrected causal approximation therefore uses a quarterly accrual divisor for the Dec29 event: it treats the latest post-regime-change N-PORT snapshot as the relevant forward income run-rate while acknowledging that the true undistributed amount depends on unknown intraperiod timing, AUM changes, financing tax treatment, and whether prior net investment losses carry forward for tax purposes. The corrected immutable structural-only gross forecasts are now MVLL `253bp`, INTW `155bp`, SKDD `103bp`, and SKUU `62bp`; confidence remains `very_low`. This is deliberately a forward falsification experiment, not a confident trade signal. A key design concern is now explicit: unvalidated structural-only forecasts can crowd out higher-confidence recurring-income candidates in a single ranked portfolio, so future policy versions should include an uncertainty penalty or a separate exploratory sleeve. Existing frozen rows remain unchanged; the corrected rows are later immutable pre-decision rows.

## Iteration 226 — exact on-chain adjustment timing is now measured, and it exposes both execution reality and accounting risk (2026-12-16)

Direct BSC log scans now give exact ERC-8056 event timing rather than inference. For MUU's September income distribution, transaction `0x0b5c00a0d9ae3643c71044ad748b7b1f441518f39be403252fa1bf42bc82cdbf` at `2026-09-22T01:11:11Z` scheduled multiplier `1.0 → 1.0039519680686277`, effective `2026-09-22T01:30:00Z`. For SQQQ's September income distribution, transaction `0xba9d4b4995d3fbab655c6a6253735c67fc8e9ae0507d7b2ea04c509daba253a2` at `2026-09-23T00:00:18Z` scheduled multiplier `1.0 → 1.0098410162425663`, effective only 42 seconds later at `00:01:00Z`. This validates the fixed 24h horizon **only when the entry truly occurs before the adjustment**: the credit is generally effective inside that horizon for income distributions. It also proves the adjustment race is measured in seconds, not hours.

Historical tick evidence shows the venue is not asleep. SQQQ bStock's last pre-adjustment minute closed at `33.67`; the `00:00` minute closed `33.37` and the `00:01` minute `33.24`. The first visible sweep occurred at `00:00:12.747`, before the multiplier transaction even appeared in its block: one seller walked the book from `33.58` down to `33.20` in a single timestamp, but the entire sweep was only about `42.79` units / `$1.43k` notional. Binance futures were already near the post-adjustment level (`33.62` at `23:59`, `33.26` at `00:00`). Thus the corporate-action adjustment is fast and competitively priced, but the executable capacity is extremely small. This is direct evidence against a large free-money interpretation and for a capacity-constrained microstructure race.

The same scan falsified ex-date processing for MUU's Dec10 capital gain so far: no `UIMultiplierUpdated` event appeared in the early ex-date window, and as of Dec16 the current multiplier remains the September income multiplier `1.003951968` with no pending update. The Binance notice test fixture explicitly says the snapshot was Dec10 `01:00 UTC` while the on-chain multiplier adjustment is scheduled for Dec17 `01:00 UTC`. Income distributions and capital gains therefore cannot be assumed to share one processing rule.

Three correctness changes are being made before any December policy decision rows exist. First, multiplier evidence is now measured relative to the actual entry execution rather than the venue snapshot; otherwise an entry after activation could be incorrectly credited with exposure it never held. Second, structural-only `very_low` Granite forecasts receive a 50% confidence weight in policy edge calculations (`low` receives 75%, `no_evidence` zero), so unvalidated collateral-run-rate estimates cannot mechanically crowd out higher-confidence recurring-income events. Third, the policy entry target moves from reference-minus-1h to reference-minus-2h (`23:00 UTC` for the current events), while the exit becomes exactly 24h after entry rather than 24h after the venue snapshot. This avoids placing the entire trade inside the midnight adjustment race and preserves three funding settlement intervals. These are conservative research-policy corrections, not evidence of alpha. A remaining limitation is that minute-level multiplier snapshots cannot always prove whether an entry inside the same minute preceded the exact on-chain effective timestamp; post-event block-log scans should be incorporated into final replay evidence.

## Iteration 227 — exact multiplier-event scanner closes the same-minute evidence gap (2026-12-16)

The minute-level recorder is no longer the only evidence source for multiplier timing. A reproducible public-RPC scanner now extracts exact `UIMultiplierUpdated` logs, block timestamps, transaction hashes, and scheduled effective timestamps, and replay code can merge those exact events with state snapshots so credit switches at the exact effective second rather than at the nearest captured minute. The scanner reproduced both known September events exactly: MUU tx `0x0b5c00a0d9ae3643c71044ad748b7b1f441518f39be403252fa1bf42bc82cdbf` effective `2026-09-22T01:30:00Z`, and SQQQ tx `0xba9d4b4995d3fbab655c6a6253735c67fc8e9ae0507d7b2ea04c509daba253a2` effective `2026-09-23T00:01:00Z`. Exact-event rows are immutable research evidence, not marketable orders. This closes an important replay-measurement gap, but it does **not** resolve the deeper Binance-internal versus on-chain entitlement question, and it does not validate any trading edge.

## Iteration 228 — audited ProShares financial statements independently validate the collateral-income mechanism (2026-12-16)

The May31 2026 audited ProShares financial statements provide strong external confirmation that the distribution model is measuring a real accounting mechanism rather than a data artifact. For SQQQ, total investment income was `$181.60m` (`$164.77m` interest plus `$16.83m` affiliated dividends), total net expenses were `$26.03m`, and net investment income was `$155.57m`; distributions to shareholders were `$159.19m`. Realized swap losses of about `$2.514bn` were reported separately and did **not** erase net investment income in the distribution accounting. The financial-highlight table reports net investment income of `5.64%` of average net assets for the year, equivalent to roughly `141bp` per quarter before retention/payout timing. That is close to the frozen December ensemble gross forecast of about `158.5bp` per quarter.

TQQQ shows the opposite but coherent structure: `$413.72m` investment income versus `$222.93m` net expenses, leaving `$190.79m` net investment income on a much larger asset base. Its reported net-investment-income ratio was `0.67%` annually, or roughly `17bp` per quarter, close to the frozen ensemble estimate of about `22.5bp`. This independently validates the direction and approximate magnitude of the NPORT structural model: inverse funds with large collateral balances can distribute substantial income, while long leveraged funds distribute much less. It also resolves an important accounting-boundary question for ProShares: swap/futures trading losses are separately realized/unrealized capital outcomes and are not mechanically subtracted from distributable net investment income in the way a naive total-return model would assume.

This is evidence for **distribution predictability**, not evidence of exploitable trading profit. The trading hypothesis still requires the venue hedge, basis, tax withholding, multiplier timing, liquidity, and price adjustment to leave residual edge after all costs.

## Iteration 229 — structural-only Granite experiments are capped rather than allowed to dominate the policy portfolio (2026-12-16)

A pre-decision portfolio-construction flaw was corrected. The unvalidated Granite structural-only forecasts are useful falsification experiments, but because MVLL/INTW/SKDD/SKUU have no trailing distribution evidence under the current collateral regime, allowing them to occupy all three slots in the same ranked portfolio would mix exploratory science with the higher-confidence recurring-income test. The frozen-forward policy now admits at most one structural-only candidate per ex-date while preserving up to two slots for recurring-payer candidates. This does not delete or rewrite any immutable forecast; it only changes future decision rows before they exist. It is a conservatism/identifiability correction, not evidence that either sleeve is profitable.

## Iteration 230 — visible depth materially reduces the pre-decision leveraged-distribution edge (2026-12-16)

A second pre-decision measurement correction is now frozen into the policy specification. Binance's official `bookTicker` semantics push updates when the best bid/ask price or quantity changes; therefore an inactive symbol does not automatically have a stale quote. The strict 10s freshness/2s synchronization gate was causing a selection bias toward frequently updating instruments and often excluded TMF even when its book was simply unchanged. The policy now allows event-driven book quotes up to 120s old, records exact ages, uses a fast condensed tape refreshed every 15s, and separately fails closed if causal depth evidence is missing.

More importantly, top-of-book spread was not enough. The corrected policy now adds visible-depth slippage for the actual `$1000` spot round trip. In an indicative current-market snapshot (not a frozen decision), depth impact changed the edge ranking materially: SQQQ about `+58.7bp` after roughly `4.1bp` depth impact; MVLL `+21.7bp` after `9.1bp`; SOXS `+13.0bp` after `8.0bp`; TMF `+12.3bp` after `8.7bp`; KORU only `+2.2bp`; MUU turned negative. This is a stronger falsification gate and a direct reminder that even a small `$1000` paper leg is not frictionless in these instruments. The corrected immutable policy version is `leveraged_distribution_event_carry_v1_1_conservative_depth_gated`; it also caps structural-only Granite experiments at one position per ex-date. These are still paper-research decisions, not live-trading authorization.

## Iteration 231 — the SQQQ multiplier is now exactly tied to issuer amount × 70% / pre-adjustment price (2026-12-16)

External dividend history gives SQQQ's September2026 income distribution as `$0.473413` per share. Using the final pre-adjustment bStock minute close `$33.67`, the gross yield is `140.604bp` and 70% of that is `98.423bp`; the exact on-chain multiplier increase was `98.410bp`. Agreement within roughly `0.012bp` is far too close to be coincidence. This is direct evidence that the bStock multiplier implements approximately **issuer distribution × 70% US withholding adjustment ÷ pre-adjustment share price**, as hypothesized. It also means the exact multiplier events are a high-quality forward measurement of the cash-equivalent dividend credit.

A second external fact sharpens the venue-design anomaly: Gate publicly settled the same SQQQ dividend on its perpetual contract as a separate funding adjustment, while Binance documents exclude leveraged ETFs from special dividend funding. Thus the Binance hypothesis is not merely “dividends exist”; it is a venue-contract-design mismatch in which the long bStock receives net reinvestment through quantity while the short Binance perp has no separate dividend charge. Whether that mismatch is exploitable still depends entirely on whether the perp/bStock basis already discounts the distribution. Current evidence says the market prices only a small fraction, but this remains a forward falsification test, not validated alpha.

## Iteration 232 — exact September event reconstruction is favorable but selection-dependent (2026-12-16)

A new reproducible public-archive reconstruction now separates spot/perp price movement, exact multiplier credit, realized funding cash, and basis change using minute closes. It is still not executable-order proof because historical spread/depth are unavailable, but it is much sharper than the earlier approximate validation.

| event | exact multiplier credit | gross hedged result | after fixed 28bp round-trip fee | funding cash | basis entry→exit |
| --- | ---: | ---: | ---: | ---: | --- |
| SOXS Sep22 | `90.26bp` | `+80.83bp` | `+52.83bp` | `0.00` | `0.0→+3.1bp` |
| MUU Sep22 | `39.52bp` | `+45.72bp` | `+17.72bp` | `+1.26bp` | `+14.1→+12.9bp` |
| SQQQ Sep23 | `98.41bp` | `+38.25bp` | `+10.25bp` | `-10.21bp` | `-35.6→+14.7bp` |
| SOXL Sep22 | `4.41bp` | `+16.92bp` | `-11.08bp` | `+0.46bp` | `+11.2→0.0bp` |
| TQQQ Sep23 | `13.47bp` | `+9.84bp` | `-18.16bp` | `+0.38bp` | `-1.2→+2.5bp` |

Interpretation: the anomaly is real enough to survive conservative exchange fees in the large inverse/high-distribution cases, but it is **selection-dependent**. Small distributions (SOXL/TQQQ) do not cover the fee hurdle. SQQQ's large credit was partly eroded because the perpetual already traded at a `35.6bp` discount and then converged upward. These results still exclude historical visible spread/depth impact and adverse selection, so they are not validated alpha. They do, however, strongly justify the current depth-gated forward experiment.

An official ADGM disclosure source was also integrated. It independently confirms the exact post-adjustment multipliers and certificate counts for MUU/SQQQ/TQQQ/SOXS/SOXL and the SNXX reverse split. One important anomaly remains unresolved: the ADGM PDF operational adjustment times do not always match the exact on-chain `UIMultiplierUpdated` effective timestamps, and the TQQQ multiplier update has not yet been found in the Sep23 on-chain scan despite the official post-adjustment multiplier being correct. The on-chain event tape remains the contract-authoritative execution timing source; ADGM is issuer-disclosure evidence and a cross-check, not a replacement.

## Iteration 233 — official outstanding certificates materially revise the capacity constraint (2026-12-16)

The ADGM weekly outstanding-certificate disclosures are now captured immutably. They show that public on-chain `totalSupply` must **not** be interpreted as total bStock issuance: Binance/RIE-held certificates can dominate the externally withdrawn on-chain float. This corrects Iteration204's backing-versus-open-interest capacity estimates upward. Approximate certificate-backed dollar value (11Dec certificate counts × current spot price) versus latest archived perpetual open interest is now:

| symbol | official certificates | backing approx. | perp OI | OI / backing | prospectus utilization |
| --- | ---: | ---: | ---: | ---: | ---: |
| SOXS | `88,147` | `$4.47m` | `$54.42m` | `12.2x` | `4.98%` |
| KORU | `1,343,899` | `$7.79m` | `$47.57m` | `6.1x` | `6.26%` |
| SOXL | `1,417,839` | `$45.78m` | `$191.63m` | `4.2x` | `23.93%` |
| SQQQ | `65,306` | `$3.21m` | `$12.34m` | `3.9x` | `0.33%` |
| SNXX | `307,913` | `$4.34m` | `$16.49m` | `3.8x` | `4.03%` |
| TQQQ | `346,356` | `$15.32m` | `$23.33m` | `1.5x` | `1.43%` |
| MUU | `408,665` | `$5.73m` | `$8.88m` | `1.6x` | `5.05%` |

The capacity concern remains real — inverse ETFs still have much larger perp open interest than spot certificates — but it is no longer evidence of an impossible one-sided market. Certificates can potentially be issued/redeemed under much larger prospectus limits, so the constraint is issuance/conversion friction and market-maker balance-sheet cost, not a fixed hard cap. One data-quality anomaly is unresolved: the official INTW row reports more certificates “trading within RIE” than total outstanding, so individual rows need cross-checking before being treated as exact accounting. These comparisons also mix an 11Dec certificate snapshot with later price/OI data and are therefore approximate, not execution evidence.

## Iteration 234 — pending multiplier evidence is now part of the frozen forward policy (2026-12-16)

Exact September chain scans now show a clear issuer-specific operational pattern: MUU, SOXS, and SOXL multiplier updates were all scheduled shortly after 01:00 UTC with the same `01:30 UTC` effective time on their 22Sep ex-date; SQQQ was scheduled at `00:00:18 UTC` and effective at `00:01 UTC` on 23Sep. This means replay must use exact per-symbol effective times rather than one generic ex-midnight assumption.

The forward decision policy was hardened before any December decision to version `leveraged_distribution_event_carry_v1_2_pending_multiplier_aware`. If a positive ERC-8056 pending multiplier is already visible before entry and becomes effective before the fixed exit, its exact ratio now outranks issuer amount and statistical forecasts. This is causal public on-chain evidence and removes amount-estimation error when available; if absent, the policy falls back to exact issuer amount and then ensemble forecast. The operational decision loop was restarted with multiplier snapshots enabled, and an immutable v1.2 policy row was appended without editing v1/v1.1. This is an information-quality improvement, not evidence of alpha by itself.

## Iteration 235 — exact TQQQ timing resolved and decision cost model hardened again (2026-12-16)

The September TQQQ `UIMultiplierUpdated` event was found on 22Sep at `23:51:10 UTC`, effective exactly at the 23Sep ex-date midnight. This resolves the scanner concern: the event was scheduled before ex-date rather than emitted after it. The important forward implication is mixed — exact pending multiplier evidence is valuable when visible, but in this event it appeared only nine minutes before effectiveness and after the frozen `reference-2h` decision time, so issuer amount/forecast evidence still matters.

Implied net reinvestment conversion prices (`distribution × 70% / exact multiplier ratio`) are close to executable bStock prices around the event but do not consistently match either official prior closes or the post-adjustment minute close. The exact conversion-price rule therefore remains unresolved; pending multiplier observations are the cleanest way to eliminate this uncertainty when available.

The forward policy is now version `leveraged_distribution_event_carry_v1_3_two_sided_depth_gated` because perpetual hedge depth is a separate visible cost. At the latest diagnostic snapshot, perpetual depth added roughly `0–7.1bp` round trip across candidates. Current indicative pre-decision economics at one arbitrary timestamp are not commitments, but after two-sided visible costs the strongest forecasts were approximately SQQQ `+61bp`, MVLL `+32bp`, SOXS `+19bp`, TMF `+5bp`, and KORU `+4bp`; MUU/SOXL/TQQQ/SNXX/UVXY/INTW/SKDD/SKUU were negative. These are time-varying diagnostics only and remain subject to issuer amount, exact multiplier timing, basis convergence, funding, adverse selection, and immutable forward replay.

## Iteration 236 — basis movement is the dominant falsification variable (2026-12-16)

The exact September reconstructions decompose almost mechanically into `multiplier credit - basis change`. Comparing that simple decomposition with observed gross hedged results gives residuals of only about `+5.0bp` MUU, `+1.4bp` SOXL, `-6.3bp` SOXS, `-9.9bp` SQQQ, and `+0.1bp` TQQQ. Thus the forward question is not primarily whether the multiplier credit exists; it is whether pre-decision basis and post-event basis repricing leave any residual after execution and funding. SQQQ's large `+50.2bp` adverse basis move consumed about half its `98.4bp` credit, while SOXS lost only `3.1bp` to basis. This is direct evidence that entry basis alone is not a sufficient cost model, but five events are far too few to fit a reliable predictive correction without overfitting.

The official BTech prospectus adds two important mechanism facts: the issuer may advance dividend entitlement through the multiplier before receiving cash, using operational resources/loan funding; and multiplier updates are intended to be published on-chain before the activation time. This validates pending-multiplier monitoring as intended public disclosure rather than an exploitation of private infrastructure. It does **not** specify the exact conversion price used to turn net cash into additional underlying exposure, so exact pending ratios remain the strongest causal evidence when visible.

## Iteration 237 — visible capacity is meaningful but still cost-constrained (2026-12-16)

A current visible-depth scaling diagnostic shows that the leveraged-distribution trade is not merely a `$1k` toy in headline book depth. Approximate visible round-trip spread+impact cost before fixed fees was `13.2bp` for SQQQ at `$10k` and `26.2bp` at `$50k`; TQQQ `11.2/24.0bp`; SOXS `18.7/33.5bp`; SOXL `11.1/12.1bp`; KORU `19.9/25.3bp`. MVLL/INTW/SKDD/SKUU/SNXX/UVXY were much more expensive or incomplete at larger size. These are instantaneous visible-book costs only, not executable proof, and they exclude the fixed `28bp` round-trip fee model, adverse selection, basis movement, and funding.

The practical implication is narrow but important: a strong distribution such as the current SQQQ forecast could theoretically remain positive at `$10k` and perhaps marginally at `$50k` if basis behaves, while weaker forecasts such as SOXS/TMF/KORU are much closer to zero after realistic costs. Capacity therefore needs to be modeled as a marginal-cost curve rather than a binary liquid/illiquid label. TMF's latest snapshot was incomplete even at small size in this diagnostic, reinforcing fail-closed treatment when depth evidence is missing.

## Iteration 238 — MUU tax prior corrected before the exact event (2026-12-16)

A legal review corrected the earlier MUU capital-gain forecast before the adjustment occurred. The prior freeze treated short-term capital gains as ordinary dividends because they lose separate character inside the RIC. That is incomplete: IRS field advice `20164001F` and IRC `871(k)(2)`/`881(e)(2)` say properly reported RIC **short-term capital gain dividends** received by nonresident aliens and foreign corporations are generally exempt from US withholding, a relief made permanent in 2015. I appended an immutable pre-event correction to `muu_capgain_multiplier_forecast_freeze.jsonl` rather than editing the original row.

The exact discriminator is now sharper: roughly `357–384bp` supports near-zero withholding; roughly `250–269bp` supports operational 30% withholding despite the statutory exemption; another value implies a different conversion price or partial treatment. The operational alternative remains plausible because the exemption depends on reporting/designation and withholding documentation. This is exactly the type of falsifiable pre-registration the loop needs.

## Iteration 239 — September path analysis motivates the frozen short-horizon comparisons (2026-12-16)

Minute-path reconstruction shows that most of the September anomaly appeared immediately after multiplier effectiveness rather than slowly over 24h. Illustrative exact hedged PnL before funding/fees: SQQQ was about `+56bp` ten minutes after effectiveness versus `+48bp` at 23:00; SOXS jumped from `-37bp` before its `01:30` adjustment to `+85bp` at `01:30` and stayed near `+85–89bp` through 04:00; TQQQ captured about `+11–13bp` almost immediately. MUU continued improving for several hours, while SOXL remained small and noisy. This is not enough evidence to change the immutable fixed-24h policy, but it strongly justifies the already frozen shadow comparisons at reference+2h/+6h/+24h/+48h.

Mechanically, the jump occurs because the multiplier credit becomes effective while the market's ex-dividend price adjustment has already happened. The key exploitable question is therefore whether the perpetual/spot basis fully prices the credit before activation. September says it often did not; December forward replay will test whether that was a one-off or a persistent structural segmentation.

## Iteration 240 — SNXX capital-gain evidence strongly favors the zero/low forecast (2026-12-16)

Tradr's audited annual financials through 31Jul2026 show SNXX had about `$13.36m` interest income but `$14.52m` expenses, hence negative net investment income, and a very large net realized loss of about `$548.1m` across purchased options and swap contracts. Unless the post-July measurement period produced extraordinary realized gains sufficient to absorb that loss position, the structural prior for the 28Dec capital-gain distribution remains zero or low. This is consistent with the current Tradr estimate row still being `TBD` and the frozen policy assigning zero expected distribution until final issuer evidence appears.

This is economically different from the inverse/collateral-income cases. SNXX is not simply a low-confidence version of SQQQ/SOXS: its distribution mechanism depends primarily on realized gains after expenses, while inverse funds can generate recurring income from large cashlike collateral balances. The correct forward model therefore separates income accrual, realized capital gains, withholding character, and issuer-specific measurement periods rather than using one generic yield extrapolation.

## Iteration 241 — Operational bottlenecks closed before event week (2026-12-16)

Two operational risks were corrected before the December distribution decisions. First, the immutable decision loop was switched from scanning the raw leveraged perpetual tape to the already synchronized condensed tape. A representative candidate evaluation fell from long enough to miss the fixed decision boundary to about `1.7s` per symbol, while preserving the same causal book/mark inputs. Second, inactive high-frequency tapes older than six hours are now gzip-compressed by a persistent loop; replay readers transparently support `.jsonl.gz`. The first compression pass reduced the three largest active tape directories to roughly `1.5GB`, `933MB`, and `509MB`, protecting the forward experiment from disk exhaustion before the 23/28/29 December events.

These changes do not alter the immutable policy economics. They reduce measurement failure risk: missing the exact decision time or losing the quote/depth tape would have made the forward test uninformative regardless of whether the trading hypothesis is true.

## Iteration 242 — AVGO validates the ordinary-dividend multiplier mechanism pre-event (2026-12-16)

The 21Sep2026 AVGO ADGM disclosure gives an exact natural experiment: dividend `$0.65`, multiplier `1.000000 → 1.001269`, and adjustment at `06:44 UTC` on the ex-date rather than the traditional pay date. The implied conversion price is `$358.49` under 30% withholding versus an impossible `$512.13` without withholding; contemporaneous AVGOB executable prices were about `$360.9`, only `0.66%` from the net-of-withholding implication. This is strong direct evidence that ordinary bStock dividends are operationally reinvested net of 30% withholding and that conversion uses a near-contemporaneous executable price.

An immutable AVGO December processing forecast has now been frozen in `artifacts/avgo_dividend_multiplier_forecast_freeze.jsonl`: the central expectation is an ex-date-morning multiplier increment near `14.16bp` at the current `$355.875` reference price. The pre-registered discriminatory ranges are `13.62–14.82bp` for 30% withholding versus `19.46–21.18bp` for no withholding across a `$340–370` conversion-price band. This makes the 21Dec AVGO event a sharper tax/timing test rather than a generic dividend-basis drift observation.

## Iteration 243 — Exact AVGO archive state corrected the processing clock; delayed-MUU forward experiment frozen (2026-12-16)

The first AVGO processing forecast was intentionally append-only and has now been corrected by a v1.1 row. Direct archive-state calls show AVGOB's multiplier was already `1.001269208611258` at exactly `2026-09-21 00:00 UTC`; the later `10:44 GST` ADGM timestamp was therefore operational disclosure/publication timing, not contract activation. The correct ordinary-dividend prior is activation at or before ex-date midnight UTC, with the scheduling transaction potentially appearing earlier. This materially strengthens the value of the continuous pending-multiplier recorder.

A new immutable forward experiment, `MUU|2026-12-17|delayed-capgain-activation`, has been appended to the leveraged shadow freeze. At freeze, MUU spot/perp mids were `$14.075/$14.085` (basis only `+7.1bp`) while the already public `$0.49981` capital gain implies roughly `248.6bp` net-of-30%-withholding or `355.1bp` without withholding at that price. The test is sharp: if post-ex current holders economically receive the delayed global multiplier, the market appears to underprice the credit; if they are excluded, the basis adjusts, or execution/timing consumes it, the null wins. Entries are frozen from the discovery timestamp and additional controls are frozen one/two hours before the estimated activation window. This is research-only, but it is the cleanest current test of whether the tokenized total-return/perp price-only mismatch is economically fungible.

## Iteration 244 — Exact AVGO chain event proves a public pre-activation signal (2026-12-16)

The September AVGO `UIMultiplierUpdated` transaction is now exactly preserved: tx `0xdb97b078a0081072da3a1c8e09078b9490278513c9c80218b444bee4cc42e7ce`, block `2026-09-20T23:41:11Z`, multiplier `1.0 → 1.001269208611258`, effective exactly `2026-09-21T00:00:00Z`. Thus the exact distribution amount and effective time were publicly visible on-chain **18m49s before activation**. Archive state independently confirms the same pending schedule. This is not private information; it is a public machine-readable corporate-action feed that the continuous recorder can exploit or falsify forward.

The append-only AVGO forecast is now at v1.2.1: central expectation is 30% withholding, ex-date-midnight activation, and a near `14bp` December increment, with exact chain evidence controlling final evaluation. This sharply upgrades the ordinary-dividend experiment design. The same pending-feed logic is already active for leveraged distributions, but AVGO is the first ordinary equity whose exact public lead time has been reconstructed end-to-end.

## Iteration 245 — Conversion-price mechanism empirically identified (2026-12-16)

The September/AVGO exact events reveal a much stronger rule than “near market price.” Using contemporaneous bStock prices around the scheduling minute, the implied effective distribution fraction is almost exactly 70% across independent symbols:

| event | contemporaneous-price implied net fraction |
| --- | ---: |
| AVGO ordinary dividend | `69.9998%` |
| SQQQ income | `69.9911%` |
| MUU income | `69.9034%` |
| TQQQ income | `69.9241%` |
| SOXS income | `70.2184%` |
| SOXL income | `69.0072%` |

The AVGO case is especially sharp: the net-of-30% implied conversion price was `$358.4911`, while the observed AVGOB price at the exact scheduling minute was `$358.49`. This is effectively a direct mechanism identification, not a statistical fit. The working rule is therefore:

`multiplier increment ≈ 0.70 × gross cash distribution / contemporaneous bStock reference price near scheduling`

SOXL’s small distribution is less exact, plausibly because the underlying moved during the low-liquidity scheduling minute or because tiny operational deductions matter proportionally. Nevertheless, the cross-symbol evidence strongly validates flat 30% operational withholding for ordinary/income distributions and shows that conversion uses a near-real-time token reference price rather than a fixed official prior close. The unresolved forward question is now concentrated where it should be: whether short-term capital-gain distributions such as MUU receive the same flat 30% treatment or the statutory withholding exemption is operationally applied.

## Iteration 246 — EWY/EWT/ARTY exact multipliers found before archive publication (2026-12-16)

The Binance kline archives for 15Dec are still unpublished, but public spot API history plus direct BSC log scanning already reconstruct the special-distribution events. Exact `UIMultiplierUpdated` events were appended to `artifacts/bstock_multiplier_exact_events.jsonl`:

| symbol | scheduled UTC | effective UTC | multiplier increment | tx |
| --- | --- | --- | ---: | --- |
| EWY | `2026-12-15 00:43:11` | `2026-12-15 01:00:00` | `10.1898%` | `0x2a5e3309...984c02` |
| EWT | `2026-12-15 00:47:11` | `2026-12-15 01:00:00` | `8.6853%` | `0x3c1656ec...daf332` |
| ARTY | `2026-12-15 00:52:11` | `2026-12-15 01:00:00` | `14.3725%` | `0xf620d355...96180f` |

These are ordinary large iShares distributions, not leveraged-ETF distributions. Public machine-readable leads were therefore about 17, 13, and 8 minutes respectively. Spot prices began a large ex-distribution repricing at 01:00 UTC; EWY fell from about `$139.18` at 00:59 to `$128.75` at 01:00 and `$121.31` by 02:00, while ARTY fell from `$59.39` to `$53.43` and `$51.10` over the same checkpoints. This is a live-scale rehearsal for tomorrow's smaller MUU event and validates that exact chain scanning can recover event evidence even when Binance archives lag.

The conversion-price/tax rule is not yet uniform across these large mixed component distributions. A component-aware hypothesis — capital gains exempt, ordinary income withheld 30% — fits EWY/EWT much better than flat-30% or no-withholding when using pre-event reference prices, but ARTY appears closer to a post-ex/low reference denominator. This mixed result is exactly why tomorrow's single-component MUU capital-gain event is a clean discriminating experiment.

## Iteration 247 — Internal-credit versus on-chain-multiplier segmentation clarified (2026-12-16)

The official MUU announcement has a crucial two-mechanism structure: Binance-account holders at the `2026-12-10 01:00 UTC` snapshot receive the distribution **in the form of additional MUUB bStocks**, while on-chain holders receive the distribution through the global multiplier at `2026-12-17 01:00 UTC`. This resolves much of the apparent contradiction in the delayed-MUU experiment.

Implications:

1. For normal pre-event paper positions, using the exact global multiplier ratio as the quantity-credit estimate remains economically reasonable because pre-snapshot Binance holders should receive an equivalent additional quantity even if the internal operational mechanism is separate.
2. Post-snapshot Binance buyers are very unlikely to receive the same credit merely because the global on-chain multiplier increases; internal eligibility is snapshot-based.
3. Therefore the frozen delayed-MUU branch is primarily a market-segmentation/price-discovery experiment, not a realistic executable Binance spot strategy. A positive return in that branch would indicate either pricing confusion or indirect exposure, not proof of actual credit eligibility.
4. Future decision policy must ensure entries occur before the relevant internal snapshot, not merely before on-chain activation. The current `reference-2h` entries are generally before the 01:00 UTC ex-date snapshot/activation boundary, but each official announcement still needs snapshot-time validation.

This materially strengthens the causal interpretation of the main pre-event leveraged-distribution shadows while weakening the executability interpretation of the delayed-MUU branch.

Pre-event forecast discipline update: `artifacts/muu_capgain_multiplier_forecast_freeze.jsonl` now has an immutable v3 row. It upgrades near-zero withholding on MUU's pure short-term capital-gain distribution to the central case because EWY/EWT exact increments are within roughly `0.7%` relative of component-aware predictions using official prior closes, while flat-30% is far worse. ARTY remains an explicit exception/uncertainty, so the forecast is still a hypothesis rather than a precise point estimate.

Scheduling-signal market reaction check: after the exact public scheduling transactions but before 01:00, EWY/ARTY moved only about `-59bp`/`-167bp`, versus roughly `-804bp`/`-1154bp` by the effective minute; EWT did not trade at all in the scheduling minute. Thus the machine-readable signal was not fully arbitraged before activation, although the directionally correct trade is not obvious without the tax/conversion model and this is not itself an executable edge.

## Iteration 248 — Pre-decision snapshot-clock correction (2026-12-16)

A forward correctness flaw was found before any December leveraged-distribution decision: the frozen operational reference of `01:00 UTC` was only an approximate processing time, while official September Binance notices used `00:00 UTC` ex-date record snapshots and exact ProShares multiplier activation occurred near midnight. Under the old clock, decisions at `reference-2h` would have occurred only one hour before the eligibility boundary.

A new immutable policy freeze, `leveraged_distribution_event_carry_v1_4_snapshot_clock_gated`, has been appended. For same-day leveraged events the decision anchor is now ex-date `00:00 UTC` minus two hours; special non-same-day events such as the delayed MUU capital-gain test retain their explicit reference logic. This does not edit any earlier freeze or policy row. The correction is implemented on [PR #25](https://github.com/rexonce/marketzero/pull/25), so December decisions should now occur at `22:00 UTC` on the prior day rather than `23:00 UTC`.

## Iteration 249 — Second verified funding-settlement evaluation (2026-12-16 08:00 UTC)

The 08:00 UTC settlement evaluation is now coverage-valid: every evaluated row has complete interval files, a final pre-settlement mark-price row within 796ms, and post-settlement confirmation of the next funding target. This is still a stream-proxy evaluation, not official archived funding history.

Forecast accuracy now shows a real horizon effect:

| horizon | best variant | best MAE | stream-persistence MAE | interpretation |
|---|---:|---:|---:|---|
| <1h | offhours 30m median | 0.074bp | 0.091bp | small but consistent improvement |
| 1–2h | offhours 30m median | 0.116bp | 0.210bp | materially better than persistence |
| 2–4h | offhours 30m median | 0.116bp | 0.379bp | strongest causal improvement |

The off-hours coefficient-adjusted variants also retain moderate positive rank correlation at longer horizons (Spearman roughly 0.45–0.52 at 2–4h). The heavier mechanism variants overestimate at longer horizons and are worse than the simpler off-hours median. This validates part of the funding-mechanism measurement layer, but **not** a trading edge: execution spread/impact, financing, basis movement, liquidity, and regime instability still dominate.

## Iteration 250 — External tokenized-market evidence sharpens capacity priors (2026-12-16)

Two external research/data sources now independently support the session's interpretation of tokenized-equity corporate actions. CF Benchmarks' xStocks corporate-action methodology confirms the multiplier accounting identity: raw balances stay fixed, user-facing exposure is raw balance times multiplier, and when the multiplier rises the token price should fall by a corresponding amount so total holder value is preserved. This is direct external evidence for the mechanical price adjustment observed around bStock multiplier activation.

A 2026 SSRN study of 57 Backed Finance xStock tokens adds two important market-quality facts: token-to-NAV deviations revert with an estimated half-life of roughly 0.4 trading days, but returns over exchange-closed intervals have approximately zero beta to the underlying because depth is insufficient for effective off-hours price discovery. This strengthens the capacity constraint: even if cross-market mispricing is real, executable size and liquidity timing may matter more than signal accuracy. It also warns against interpreting the large EWY/EWT/ARTY post-adjustment dislocations as freely harvestable without order-book evidence.

## Iteration 251 — EWY/EWT/ARTY spot archives confirm mechanical adjustment plus premium compression (2026-12-16)

The published Binance spot minute archive for 15 December is now available and confirms exact mechanical multiplier-price behavior:

| token | pre-01:00 reference | multiplier | neutral post-multiplier price | 01:00 close | end-of-day close | end-day vs neutral |
|---|---:|---:|---:|---:|---:|---:|
| EWYB | 139.18 | 1.101898 | 126.31 | 128.75 | 117.82 | -6.72% |
| EWTB | 81.63 | 1.086853 | 75.11 | 81.72 | 70.84 | -5.68% |
| ARTYB | 59.39 | 1.143725 | 51.93 | 53.43 | 50.56 | -2.63% |

This is strong evidence for the corporate-action identity: price per token falls approximately inversely to the multiplier, while exposure units rise. But it also shows large residual premium compression/basis movement beyond the mechanical adjustment. Therefore multiplier credit cannot be evaluated from token price alone; unit-adjusted quantity accounting and hedge-side dividend/funding treatment are essential. For ordinary equity/ETF perps the discrete dividend funding transfer offsets the spot multiplier credit before tax; for leveraged ETFs the documented exclusion of special dividend funding remains the key anomaly under forward test.

## Iteration 252 — Compressed-tape replay gaps closed before event week (2026-12-16)

A second compressed-tape gap was found and fixed before it could contaminate the forward replay: same-venue condensation previously skipped gzip-compressed raw tapes, and a completed gzip archive could also fail to replace a partial active-hour condensed file. Both issues are fixed on [PR #35](https://github.com/rexonce/marketzero/pull/35); compressed inputs are now included, output names strip the `.gz` suffix, and immutable compressed archives replace partial condensed output once their archive mtime is newer. Deep order-flow analysis on [PR #25](https://github.com/rexonce/marketzero/pull/25) now also reads gzip files and supports symbol filtering so validation can scan the 1.5GB depth tape without loading all 23 symbols into memory. These are measurement correctness fixes, not alpha evidence.

## Iteration 253 — Authoritative public RWA feed resolves token/share units live (2026-12-16)

A major data-infrastructure upgrade is now live on [PR #25](https://github.com/rexonce/marketzero/pull/25): Binance's public Web3 RWA endpoints expose the full supported bStock universe (128 BSC assets), contract addresses, spot symbols, current share multipliers, and per-asset dynamic token data without credentials. A persistent recorder is now writing these snapshots every minute for the leveraged universe plus core carry names.

This resolves a critical unit question with live evidence. Example at the first capture: MUUB raw/on-chain token price was about 14.0754 and `sharesMultiplier` was 1.003951968; dividing by the multiplier gives 14.02, matching the contemporaneous CEX MUUB spot quote near 14.00–14.01. Thus Binance spot bStock quotes are share-equivalent UI prices, while raw Web3 token prices must be divided by `sharesMultiplier` before comparison. The broad one-shot chain scan across 74 registry/leveraged contracts also found **no pending multiplier** anywhere as of the scan, including MUU.

This is measurement infrastructure, not alpha. It materially reduces the risk of unit-mixing in dividend/distribution replay and gives a live authoritative feed for market status, corporate-action halts, holder counts, circulating supply, and multiplier changes.

## Iteration 254 — Live bStock capitalization confirms severe capacity constraints (2026-12-16)

The first authoritative RWA dynamic snapshot gives rough on-chain/CEX certificate market caps for the leveraged-distribution universe: TQQQ $16.0m, KORU $8.2m, AGPU $4.5m, SNXX $4.4m, INTW $3.0m, MUU $2.6m, SOXS $1.9m, SQQQ $1.2m, MVLL $1.0m, UVXY $0.84m, TMF $0.46m, SKDD $0.44m, and SKUU $0.29m. Even before order-book impact, the economic capacity of any distribution-capture strategy is therefore small. A $10k position is roughly 0.8% of SQQQ certificate market cap and 1.1% of MVLL; the strategy cannot scale to institutional size without moving the market.

This is important negative evidence against a naive “free distribution yield” interpretation. The forward experiment remains valuable as a market-structure test, but any positive result must be interpreted as capacity-constrained microstructure rather than a scalable superintelligence edge.

## Iteration 255 — Raw Web3 klines reveal the mechanical order-book race directly (2026-12-16)

The public Binance Web3 token kline endpoint can retrieve minute-level raw token prices after the fact; `startTime` alone pages forward even when the documented `startTime+endTime` combination returns `illegal parameter`. EWY raw-token klines around the Dec15 activation show the key mechanism directly: raw prices were roughly 141.8 before midnight and often remained near 141 after the multiplier rose to 1.1019, while the CEX share-equivalent quote necessarily fell because `referencePrice = rawTokenPrice / multiplier`. Raw liquidity was extremely thin and unstable, with minute prices oscillating between about 127 and 141.

This strengthens the causal interpretation of the event race. The post-midnight CEX price drop is primarily a unit conversion, not an economic loss to pre-event holders. The exploitable phenomenon, if any, is stale resting orders or slow market participants continuing to quote in the old unit for seconds/minutes after conversion. That also explains the very small observed capacity: the edge is a microstructure race against stale liquidity, not a broad mispricing of the underlying security.

## Iteration 256 — Deep order flow is real but far too small to trade directionally (2026-12-16)

The gzip-hardened deep order-flow scan completed across six core equity perps: 703k depth snapshots, 1.35m trades, and 702k causal observations. Top-of-book depth imbalance is statistically real but economically tiny: Spearman IC falls from about 0.139 at 5s to 0.060 at 30s and 0.040 at 60s; the top-vs-bottom quintile midpoint difference is only about 1.0bp at 30–60s. Deeper cumulative imbalance is weaker, and aggressor trade imbalance is essentially zero or slightly negative after 30s. Spread itself has larger nominal associations at long horizons, but it is an unsigned illiquidity/volatility state variable rather than clean directional evidence.

This is another falsification of the “ML order-flow alpha” hypothesis. Order imbalance may help execution timing at the margin, but a roughly 1bp midpoint effect cannot pay visible spread/impact and adverse selection. It is not a standalone superintelligence edge.

## Iteration 257 — Candle-boundary lookahead correction changes September reconstruction economics (2026-12-16)

Devin Review correctly identified a real lookahead bug in the minute-kline reconstruction: at exact minute boundaries it used the close of the candle that had just opened. This affected entries, exits, and funding settlement marks. The bug is fixed on [PR #25](https://github.com/rexonce/marketzero/pull/25), and the five September reconstructions were rerun causally into `artifacts/leveraged_distribution_event_reconstructions_causal.jsonl`.

Corrected fixed-fee-before-impact results are: **SOXS +61.35bp, SQQQ +16.15bp, MUU +6.21bp, SOXL -22.04bp, TQQQ -23.02bp**. The prior values (SOXS +52.83, MUU +17.72, SQQQ +10.25, SOXL -11.08, TQQQ -18.16bp) are superseded. The broad conclusion survives but weakens: the anomaly is even more selection-dependent, and MUU's positive edge is much smaller than previously estimated. This is exactly why causal reconstruction and immutable forward tests matter.

## Iteration 258 — Public metadata validates the leveraged-ETF universe boundary (2026-12-16)

A one-off capture of Binance's public RWA metadata for all 128 supported bStocks found exactly 13 leveraged/inverse/ultra funds: SOXL, KORU, MUU, MVLL, SNXX, INTW, TQQQ, SOXS, SQQQ, UVXY, TMF, SKDD, and SKUU. This confirms the current leveraged-distribution universe is complete among supported bStocks. It also corrects classification noise: AGPU is an ordinary operating company and DRAM is the unleveraged Roundhill Memory ETF, so neither belongs in the leveraged-ETF distribution hypothesis merely because they are volatile or ETF-like.

This boundary matters because the structural distribution anomaly is specific to high-cash collateral/inverse or leveraged fund mechanics. Broadening it to ordinary stocks or ordinary ETFs would weaken the causal interpretation.

## Iteration 259 — Tax-law prior strengthens tomorrow's MUU capital-gain discriminant (2026-12-16)

External tax evidence strengthens the no-withholding legal prior for capital-gain distributions: long-term capital-gain dividends from a RIC generally flow through without U.S. withholding for foreign investors, and properly reported short-term capital-gain dividends are also exempt under IRC 871(k)(2)/881(e)(2), subject to exceptions and reporting requirements. Therefore tomorrow's exact MUU multiplier is a sharp operational test rather than a legal coin flip: close to the gross conversion path (~357–384bp at the freeze price) supports correct component-aware withholding; close to 70% (~250–269bp) supports conservative flat operational withholding despite the legal exemption. Intermediate values imply partial reporting, fees, costs, or another deduction.

This matters beyond MUU because EWY/EWT's December multipliers already fit a component-aware model well. If MUU confirms exempt capital-gain treatment, the structural income model must separate ordinary income from capital gains rather than applying a flat 30% net factor.

## Iteration 260 — External venue design confirms the anomaly is exchange-specific (2026-12-16)

External documentation sharpens the market-design interpretation. Kraken/MTF xStocks perpetuals handle cash dividends as discrete funding payments from shorts to longs, while structural events rescale positions and orders. OKX tokenized-stock documentation says small-dividend open orders are generally **not** cancelled or modified, with deposits/withdrawals/internal transfers paused during processing. These are exactly the two ingredients behind the Binance anomaly: leveraged ETFs are excluded from Binance special dividend funding, while multiplier/unit conversion can leave stale order-book liquidity briefly mispriced.

This is important negative/positive evidence at once. Positive: the mechanism is externally plausible and not a data artifact. Negative: it is a narrow venue-design race with tiny capacity, and other venues that correctly use discrete funding or rescale orders may close the gap. It is not evidence of a general stock-market forecasting advantage.

## Iteration 261 — EWY raw-token price discovery took hours, not seconds (2026-12-16)

Corrected public raw-token kline pagination now retrieves sparse pages properly. EWY's raw-token reference price (`raw close / 1.101898`) remained noisy and fragmented for hours after the Dec15 activation: median reference about 128.0 in hour 1, 128.2 in hour 2, then 124.8/126.0/123.5/127.6 in hours 3–6, before stabilizing near 120.1 in hours 7–8, close to the contemporaneous CEX share-equivalent quote. Individual raw prints still alternated across economically impossible levels for hours because on-chain liquidity is thin and fragmented; the “raw price” is a last-trade print, not a clean oracle.

This is important forward evidence for MUU. The mechanical unit conversion is instant, but cross-venue price discovery can remain fragmented for hours. Any profitable race is therefore not just a seconds-long latency game; however, the liquidity is so thin that the observed dislocations are not directly scalable. Raw klines must be smoothed and volume/liquidity-weighted before they can be used as a fair-value signal.

## Iteration 262 — public market-status tape exposes a measurable venue-segmentation window

The new high-frequency public RWA recorder captured its first complete session transition on 2026-12-16. Binance Web3's global market status moved from `overnight/open` to `paused` around the scheduled 08:55 UTC close with reason `MARKET_PAUSED` / "Paused for session transition", then reopened as `premarket/open` at approximately 09:01 UTC. During that pause Binance's centralized MUU spot book continued updating: indicative mids moved from about 14.065 at 08:55 to 14.06 at 09:00 and then 14.075/14.135 after reopening. The public Web3 dynamic price also moved during and after the transition (MUU share-equivalent reference roughly 14.06→14.10 during the pause and 14.16 by 09:02), which means the interface pause is not a universal halt in the underlying blockchain/market data. This is direct evidence that CEX spot, centralized perps, Web3 execution eligibility, and on-chain price discovery are separate microstructure regimes with transition windows. It strengthens the case for recording exact market status around corporate actions, but it is not evidence of executable arbitrage: the observed cross-venue differences are small, unstable, and still subject to liquidity, conversion eligibility, and execution-cost constraints.

**Status:** measurement infrastructure validated; no trading edge established.

## Iteration 263 — eligibility audit prevents a false carry entry in the MUU delayed-activation test

A pre-decision audit found two operational/economic gaps before tonight's 22:00 UTC decision boundary. First, the persistent policy-freeze loop omitted the 2026-12-17 ex-date, so the nearest MUU experiment would not have produced an immutable decision row; the loop now includes it. Second, the official Binance MUU notice shows that the eligibility snapshot was 2026-12-10 01:00 UTC while the on-chain multiplier adjustment occurs on 2026-12-17 01:00 UTC. Buying immediately before the activation is therefore **not** ordinary dividend carry: a post-record-date buyer should not be assumed to receive the distribution merely because the global ERC-8056 multiplier later increases. The v1.4 policy now fails closed to cash when the captured underlying calendar ex-date/record date differs from the activation-date shadow row, and it deduplicates the superseded MUU v1/v2 rows so the same economic exposure cannot be entered twice. The MUU event remains a sharp market-segmentation experiment: the correct comparison is price movement **without** assuming credit versus scenarios that incorrectly or alternatively assign the multiplier credit. This is a correctness fix, not evidence of alpha.

**Status:** false-positive carry path closed before the first decision; forward segmentation evidence still pending.

## Iteration 264 — MUU is a delayed-adjustment segmentation test, not a normal ex-date dividend test

Official Binance FAQ/notice evidence sharpened the correct causal framing. MUUs record/eligibility snapshot was **2026-12-10 01:00 UTC**, so the underlying market price has already been trading post-distribution for days. The 2026-12-17 01:00 UTC on-chain multiplier adjustment should therefore **not** create a new fundamental ex-dividend price drop. Instead, if the multiplier rises by x%, the economically consistent raw on-chain token price should also scale upward by roughly x% relative to an unchanged share-equivalent reference price. That raw-price move is mostly backing/unit scaling; it is not free alpha by itself.

The sharp question is segmentation: Binance says internal-account eligibility is fixed at the earlier snapshot, but the ERC-8056 multiplier is global for raw tokens. Since bStocks can generally be withdrawn on-chain (subject to restrictions) and deposits/withdrawals suspend only one hour before activation, a post-record buyer might economically capture the global adjustment if withdrawal/conversion is frictionless. If that arbitrage works, CEX spot should outperform the perp before activation and spot/perp basis should move materially negative. If segmentation or restrictions dominate, basis should remain near zero despite a >200bp multiplier increment. At the immutable pre-freeze (`muu_delayed_activation_segmentation_freeze.jsonl`, sha256 `8345f13d4429cdc47375b27db56461c7b0fe1ca5a8ca0337c1dcf249a0d395a1`), MUU spot mid was 14.08 and perp mid about 14.095, only a small positive perp premium — far below the potential credit. MU price action also explains most of the morning MUU move, so this is not yet evidence that the market is pricing the adjustment.

**Status:** causal numeric predictions frozen before the event; no trade, no validated edge. Tonight's exact chain/market tape will discriminate segmentation versus fungible arbitrage.

## Iteration 265 — public RWA “price” is not evidence of executable on-chain liquidity

A direct response audit invalidated part of the initial RWA/CEX-basis interpretation. For MUU, Binance's dynamic RWA endpoint currently reports `token_volume24h = 0`, no high/low, and a token price exactly equal to a one-cent share-equivalent reference price multiplied by the ERC-8056 multiplier. Therefore the dynamic `token_price`/`reference_price` pair is best treated as a venue/oracle-like reference feed when volume is zero, not as an independently executable on-chain market price. Comparing it with Binance CEX spot is still useful as a reference-basis/session-segmentation tape, but it is not proof of cross-venue arbitrage or executable liquidity. The recorder now captures `token_volume24h`, and the analyzer counts zero/missing-volume observations explicitly. The high-frequency MUU recorder was restarted so this field is captured before tonight's event.

This is an important falsification step: the raw kline/trade tape remains the correct source for actual on-chain price discovery; when it has no rows, there is no demonstrated executable Web3 liquidity regardless of how smooth the reference price looks.

**Status:** measurement interpretation corrected; no validated edge.

## Iteration 266 — Dec15 EWY/EWT/ARTY archives show fast perp adjustment but fragmented bStock liquidity

The 2026-12-15 Binance daily archives are now published for futures klines, premiumIndexKlines, and spot bStock klines. Around the 01:00 UTC special-dividend adjustment, the perpetuals adjusted within the event minute while bStock spot adjustment was inconsistent and liquidity-thin:

| symbol | funding atom vs preclose | futures 01:00 move | spot 01:00 move | approx. 01:00–01:05 spot volume | approx. 01:00–01:05 futures volume |
| --- | ---: | ---: | ---: | ---: | ---: |
| EWY | 1156.5bp | -1004.0bp | -749.4bp | $0.07m | $28.5m |
| EWT | 923.4bp | -727.4bp | +11.0bp | $0.005m | $1.06m |
| ARTY | 1260.9bp | -876.9bp | -1003.5bp | $0.005m | $0.42m |

Premium-index prints at 01:00 were small (about +12bp EWY, -31bp EWT, zero ARTY), implying the futures adjustment primarily tracked the underlying/index dividend shock rather than a persistent futures-versus-index dislocation. The apparent EWT spot non-adjustment at 01:00 is therefore best interpreted as stale/fragmented bStock price discovery, not automatically executable arbitrage: only about $4–5k of spot volume printed in the first six minutes.

A simple pre-event long-spot/short-perp accounting exercise using exact multiplier credits shows why the dynamic hedge is path- and liquidity-sensitive. Before fees/impact, EWY was about +41bp at 01:00 and +96bp at 01:05, but about -166bp by 02:00 and -300bp by 23:59. EWT appeared +684bp at 01:00 only because the spot print was stale; by 01:01 it was about -186bp and by end-of-day about -286bp. ARTY fluctuated around zero early and ended about -104bp. These calculations use candle closes, assume exact multiplier credit is immediately economically usable, and omit fees, depth, funding cash timing, rebalance cost, margin, liquidation, and conversion constraints; they are diagnostic, not executable PnL.

**Falsification verdict:** the official archive evidence does not support a simple riskless corporate-action arbitrage. It supports a narrower hypothesis: bStock spot liquidity/price discovery can lag the index-aware perpetual for minutes, but capacity is extremely small and the residual dynamic-hedge return is unstable and often negative. No validated edge.

Artifact: `/home/ubuntu/repos/marketzero/artifacts/ewy_ewt_arty_20261215_archive_analysis.json`.

## Iteration 267 — issuer component data sharpens, but does not solve, the multiplier conversion rule

External issuer evidence confirms the exact final EWY/EWT/ARTY distributions used by Binance futures. EWY paid `$16.081677` (`$5.981802` income + `$10.099875` short-term capital gains). EWT paid `$7.451998` (`$1.670209` income + `$2.319082` short-term gains + `$3.462707` long-term gains). The ADGM prospectus says dividends are reinvested net of 30% U.S. withholding for non-U.S. holders and that the issuer can operationally advance the adjustment before reimbursement, but it does **not** publish a precise conversion-price formula.

The exact on-chain multipliers create a useful constraint. If capital gains are withholding-exempt while ordinary income is taxed 30%, the implied reinvested amounts for EWY/EWT divided by the exact multiplier increments map almost exactly to the prior-day NAVs: EWY implies about `$14.287` and a `$140.21` denominator versus prior NAV about `$140.17`; EWT implies about `$6.951` and an `$80.03` denominator versus prior NAV `$80.17`. A flat 30%-on-everything rule instead implies implausibly low `$110.47`/`$60.06` denominators. This is strong evidence that capital-gain components were not taxed like ordinary income. However, it still does not prove the price basis: post-ex market prices were far lower, so matching prior NAV may reflect a contractual/accounting convention rather than an actual open-market reinvestment price. ARTY remains inconsistent: its 14.372% multiplier implies about `$7.29–$8.35` depending on post/pre price, close to its `$7.477` gross amount but not uniquely explained by the same rule.

**Research consequence:** tomorrow's MUU event is now an even cleaner discriminant because it is almost entirely a capital-gain distribution. A roughly 355–384bp multiplier increment supports capital-gain exemption; roughly 250–269bp supports flat 30% withholding; intermediate values imply fees, timing, supply dilution, or a different conversion price. Conversion-price mechanics remain unresolved and must not be assumed in any trading model.

## Iteration 268 — live MUU mints expose the post-record issuance tension

A focused recent-block scan captured two MUU issuance transactions shortly before the delayed activation: `0x90b024dbc57f638c38ba0569e3e2fe75fcb6a47a3babecd69144c6fa9b2cf4fc` minted `324.90663335` raw MUUB units at `2026-12-16T09:30:24Z`, and `0x92e37db4ac35607a414549fa465e6f65c057fbf47708b4454424e48365f6ff3d` minted `90.23179527` at `09:35:22Z`. Both were minted through the issuance contract and immediately transferred to `0x52854a35cf896a57b3a861ba7fbd2171f2445ef2`, publicly labeled as a Binance hot/deposit-and-withdrawal wallet. Total raw supply rose from about `185,640.94` before these mints to `186,056.08`, a `+0.224%` increase after the Dec10 record snapshot and before the Dec17 multiplier activation.

This does **not** prove user-level exploitation: the recipient is an exchange omnibus wallet, and the underlying beneficiaries may have been eligible internal holders at the Dec10 snapshot. But it exposes the exact structural tension the segmentation experiment is designed to test. If post-record CEX buyers can mint/withdraw raw units and the global ERC-8056 multiplier later increases all raw balances, then post-record supply can dilute or capture value unless Binance/Nest adjusts issuance quantity, conversion price, or internal eligibility accounting. If instead issuance is fully entitlement-aware, these mints are operationally neutral.

**Pre-event measurement implication:** supply growth, holder count, hot-wallet mint flows, spot/perp basis, and the exact multiplier increment must be analyzed together. Supply growth alone is not alpha evidence, but it is now a necessary input to the MUU total-return calculation. Artifact: `/home/ubuntu/repos/marketzero/artifacts/muu_recent_transfer_scan.json`.

## Iteration 269 — pre-event MUU depth is deeper than top-of-book implied, but still unproven under stress

A second immutable pre-event evidence row is now frozen in `/home/ubuntu/repos/marketzero/artifacts/muu_delayed_activation_capacity_freeze.jsonl` (`sha256 c11238c8517075ba1730ec04795d5b9e9d3481a14d4b96f908caf7eb35205478`). At about 09:44 UTC, spot depth-20 showed roughly `$108k` of visible MUU asks and perpetual depth-20 roughly `$1.70m` of bids. Indicative visible-entry cost was about `7bp` for a $100–500 spot buy, `9.3bp` at $1k, `11.8bp` at $2k, and `13.3bp` at $5k; the perpetual short leg was about `3.6bp` through $20k because the top bid was deep. Spot/perp mid basis was only about `-3.6bp`, still far from a >200bp multiplier credit.

This materially corrects the earlier top-of-book-only capacity impression: a small research-sized hedge is not mechanically impossible from visible depth. It still is **not** executable-capacity proof. Visible orders can vanish, exact event liquidity can fragment, the spot leg may suffer adverse selection, withdrawal/conversion can suspend, and the post-multiplier rebalance may dominate the entry cost. The correct forward test is now sharper: if the basis remains near zero while exact multiplier evidence implies a >200bp credit and visible depth does not evaporate, market segmentation/operational friction is strongly supported; if basis moves sharply negative before activation, fungible arbitrage is supported. No trading edge is validated yet.

A continuous public-chain transfer watcher is also live and now records MUU mint/burn/transfer coverage every 30 seconds in `artifacts/bstock_transfer_events.jsonl`; implementation is on [PR #25](https://github.com/rexonce/marketzero/pull/25).

## Iteration 270 — reconstructed MUU supply shows most raw tokens were minted after the record snapshot

A gap-filled public-chain scan now covers MUU Transfer events from the Dec10 01:00 UTC record snapshot through 09:35 UTC Dec16 (`artifacts/muu_transfer_history_since_record_full.json`). The control week before the snapshot shows zero Transfer/mint events. From the snapshot forward, the scan found `171,645.60` raw units minted and no burns. Compared with current raw supply `186,056.08`, this implies only about `14,410.48` raw units (7.7% of current supply) existed immediately before the record snapshot.

The minting pattern is operationally important. `145,922.28` raw units were minted on Dec10 alone, beginning 35 minutes after the snapshot, mostly in repeated batched mints to the Binance omnibus wallet. After the Dec13 Binance announcement, another `19,694.44` raw units were minted: `16,385.46` on Dec15 and `2,462.31` on Dec16 through 09:35 UTC. This post-announcement flow is consistent with increased demand/inventory, but it is **not** proof of user-level exploitation because all observed issuance goes into the exchange omnibus and may represent internal eligible holders or operational migration.

**Structural implication:** the global multiplier will mechanically scale raw units that were minted after the record snapshot. Whether that is economically correct depends entirely on Binance/Nest's internal entitlement and backing accounting. If the post-snapshot mints represent snapshot-eligible internal positions or pre-existing underlying inventory, there is no inconsistency. If they represent post-record purchases, those buyers participate in the delayed distribution asset even though ordinary equity buyers would not — the exact market-segmentation hypothesis. This supply reconstruction is now essential evidence for tonight's activation analysis. No trading edge is validated.

## Iteration 271 — MUU spot/perp basis did not price the delayed distribution after the announcement

Public archive candles now give a direct pre/post-announcement control. MUU spot volume was already large before the announcement: about `$2.39m` on Dec9 and `$6.64m` on Dec10, versus `$3.42m` Dec14 and `$2.50m` Dec15. Thus the post-announcement mint flow in Iteration270 cannot be interpreted as unusual demand by itself; Dec13 was a weekend and mechanically had low volume.

More importantly, the spot/perp basis did not move in the direction implied by fungible delayed-dividend pricing. Median minute close basis was roughly `0bp` on Dec9–10, `-7bp` on Dec11–12, and `-14bp` on Dec13–15. If post-record bStock buyers were widely expected to capture a >200bp activation credit, spot should have outperformed the perpetual and moved to a large positive premium. Instead the basis became slightly more negative/stable at only a few bp scale. This supports the market-segmentation/no-recognition branch of the frozen experiment, but it is not yet proof: activation uncertainty, conversion restrictions, fees, liquidity, and ordinary market-making spreads can rationalize small negative basis.

**Falsification consequence:** the issuance spike after Dec13 is much weaker evidence of event-driven positioning than it initially appeared. Tonight's exact multiplier/basis dislocation remains the decisive test, not mint counts alone. Artifact: `/home/ubuntu/repos/marketzero/artifacts/muu_spot_perp_basis_dec13_15.csv`.

## Iteration 272 — ADGM prospectus makes the delayed-activation anomaly structurally coherent

The ADGM prospectus provides the missing legal mechanism. It states that the issuer must hold the underlying for all outstanding Certificates 1:1, that cash dividends/distributions received in respect of that underlying are reinvested, and that the reinvestment is reflected through a proportional Multiplier adjustment for Certificate balances. It also says the issuer may reflect the net dividend entitlement **before receiving the dividend**, using operational resources including a Binance NCCL revolving loan, and that activation occurs on or around the payable/effective date rather than the underlying record date.

This makes the MUU anomaly structurally coherent rather than a mere data artifact. A bStock is not the underlying ETF share; it is a beneficial interest in the issuer's custody pool. If that pool contains a dividend receivable or reinvestment claim, a post-record certificate buyer may economically buy into that pool even though a direct post-record equity buyer would not receive the distribution. The delayed global ERC-8056 multiplier is exactly the mechanism that can transfer that pool-level benefit to current raw-token holders.

The same documents also reveal why this is not riskless free money: holders have no direct dividend/corporate-action rights, precise economic equivalence is not guaranteed, processing depends on Alpaca/BTech/Binance operational performance, conversion orders can settle T+1 and be temporarily unbacked, withdrawals/conversion can pause, and the issuer's obligations are limited-recourse. Most importantly, the prospectus does not specify how post-record minting is adjusted so it cannot dilute the distribution pool. That missing minting rule is the central structural question.

**Updated hypothesis:** the MUU event is a real market-design test of pool-level dividend entitlement versus record-date intuition. If the exact multiplier is large and spot never priced it, the anomaly may be economically real but operationally capacity/risk constrained. Tonight's activation evidence remains necessary; no validated edge or live authorization yet.

## Iteration 273 — September MUU cleanly validates the 30%-withholding conversion mechanics for ordinary income

The September MUU event provides a clean control because it was pure ordinary income (`$0.20279`, no capital-gain component). The exact multiplier increment was `0.3951968%`. Around the 01:30 UTC activation, MUU traded near `$35.77–$35.81`. Using those contemporaneous prices, the implied reinvested fraction of the gross distribution is about `69.7–69.8%` — almost exactly 70%. Equivalently, `$0.20279 × 70% / 0.003951968 = $35.92`, within about 0.4% of the contemporaneous market price.

This is strong evidence that for ordinary income the mechanism is approximately:

`multiplier increment ≈ (gross distribution × 70%) / contemporaneous bStock reference price`.

The small residual can be fees, execution price, rounding, or the exact reference timestamp. This materially strengthens the central forecast for tonight's MUU **capital-gain** discriminant: if short-term capital gains are operationally treated the same as ordinary income, expect roughly `250–269bp`; if they are exempt under the RIC short-term-capital-gain rules, expect roughly `357–384bp`. EWY/EWT/ARTY remain mixed/outlier cases and cannot by themselves identify the rule as cleanly as tonight's single-component MUU event.

## Iteration 274 — Binance's MUU notice leaves a seven-day record/activation seam that EWY did not have

The official notices show a crucial asymmetry. For EWY/EWT/ARTY, the internal eligibility snapshot was at `2026-12-15 01:00 UTC`, the same time as the multiplier/activation event, and deposits/withdrawals plus 1:1 token conversion were suspended one hour earlier. That design closes most post-snapshot transfer seams.

MUU is different. The internal eligibility snapshot was `2026-12-10 01:00 UTC`, but the on-chain multiplier activates at `2026-12-17 01:00 UTC`. Trading is unaffected, the MUU/MUUB 1:1 token conversion service is explicitly **not affected**, and only deposits/withdrawals plus Binance Convert suspend at `2026-12-17 00:00 UTC`. Thus there is a seven-day window in which post-record internal buyers may potentially acquire MUUB and move or hold it in a form that mechanically benefits from the later global multiplier.

The exact announcement wording separates the two paths: Binance-account holders at the Dec10 snapshot are “eligible,” while on-chain holders receive the distribution “through a multiplier adjustment.” Because ERC-8056 multiplies raw balances globally, it cannot distinguish raw units representing snapshot-eligible internal positions from raw units created or acquired afterward. Binance/Nest can still neutralize the seam operationally through mint quantity, conversion price, withdrawal eligibility, or internal reconciliation, but the public notice does not state how.

**This is now the sharpest structural hypothesis of the loop:** MUU may expose a record-date/activation-date market-design mismatch that the EWY design avoided. The absence of spot premium so far either means the market does not understand/price the seam, or Binance's operational minting/conversion accounting neutralizes it. Tonight's exact multiplier, raw-price response, and post-event redeemability evidence discriminate those explanations. This is still not a validated edge and no live trading is authorized.

## Iteration 275 — A pre-registered hypothetical paper trade now tests the MUU seam forward

The loop has moved from passive observation to a rigorous research-only paper-trade freeze. At approximately `2026-12-16T10:23Z`, before the `2026-12-17T01:00Z` activation, an immutable hypothetical `$10k` long-MUUB / `$10k` short-MUU-perpetual entry was frozen using visible depth-20 sweeps. Immutable row sha256: `949cbe31d8b1f4b483f491852693792242141e3234c7dce07eee83d6e1d1a2d0`.

Frozen execution evidence:

- spot buy vwap `$14.014438` for `713.549822` units, about `13.89bp` above spot mid;
- perpetual short vwap `$14.015031` for `713.519643` units, about `7.11bp` adverse to perpetual mid;
- spot/perp mid basis at the freeze was effectively `0bp`;
- initial quantity mismatch was only about `$0.42`, so the position is close to market-neutral before fees/impact;
- no order was placed and no credential or live capital was used.

This is now a clean pre-registered test. If the 30%-withholding path applies, the credit is roughly `$0.7×0.49981/14.014 = 2.50%` of spot notional. If no withholding applies, roughly `3.57%`. Visible taker entry cost is about `21bp` combined before exchange fees and exit/rebalance cost, so the seam is potentially positive if the multiplier credit truly reaches post-record holders. The experiment can still fail because depth may be illusory, conversion/withdrawal can reject or delay, the operator can mint entitlement-adjusted quantities, the multiplier may exclude post-record positions operationally, or the market may gap before exit.

Artifact: `/home/ubuntu/repos/marketzero/artifacts/muu_delayed_activation_paper_trade_freeze.jsonl`. This is a measurement shadow only — not an actual position, recommendation, or live-trade authorization.

## Iteration 276 — The exploit hypothesis is a withdrawal/raw-token treatment, not ordinary spot exposure

A necessary correction sharpened the experiment. Binance's FAQ explicitly says buying on or after the ex-date means **no dividend for that cycle**. Therefore an ordinary post-record MUUB spot purchase held inside Binance should not receive the distribution; the near-zero spot/perp basis is not evidence against the seam. The only potentially exploitable treatment is narrower: acquire MUUB after record, withdraw or otherwise hold it as **raw on-chain ERC-8056 units** before the withdrawal suspension, and test whether the global multiplier mechanically scales those units anyway.

A second immutable pre-activation freeze now defines treatment and control explicitly:

- control: hypothetical long MUUB kept inside Binance + short MUU perpetual — expected credit zero under the official FAQ;
- treatment: identical hypothetical entry, but assumed withdrawn/delivered-out as raw on-chain units before `2026-12-17T00:00Z` — expected credit only if mint/withdrawal operations do not entitlement-adjust or reject it.

Immutable v2 row sha256: `abf842ed653ec5edd42d3b9633ac4ae2bc73cadb8b1acaf1840d767cc181e7ee`. The first v1 paper row remains unchanged as entry evidence but is no longer interpreted as sufficient to capture the distribution without the withdrawal leg.

This correction substantially strengthens the causal design. The expected market outcome is now subtle: spot need not price the dividend because ordinary internal buyers are ineligible; only a small withdrawal-capable cohort could exploit the global multiplier. That also explains why the anomaly can coexist with near-zero basis and tiny on-chain holder counts. It remains operationally fragile and unvalidated.

## Iteration 277 — A missed 78,873-unit burn overturns the earlier MUU supply interpretation

Reanalysis of the completed transfer history found a major correction to Iteration270: there **was** a large burn, `78,873.00676684` raw MUU units, at `2026-12-15T23:27:44Z` in transaction `0x883c2940fee9863bd96f58b24c58dfa37e4a18a70c2776cc81c3f4500768ecbb`. The hot-wallet address first transferred exactly that amount to `0xc94e485510c458860f89d23dcb8dd34bd10e6b8b`, which burned it in the same flow.

Corrected supply reconstruction:

- post-record minted raw units: `171,645.60004`;
- burned raw units: `78,873.00677`;
- net post-record supply increase: about `92,772.59327`;
- current supply about `186,056.08317` therefore implies pre-record raw supply near `93,283.48989`, not the previously inferred `14,410`.
- every mint in the scan was paired in the same transaction with a transfer from the minting address into the same Binance/hot-wallet address. There is still no evidence that these mints went directly to external user wallets.

This weakens the earlier “post-record buying/mint exploitation” inference. The supply nearly doubled net after record, but the dominant flow is operational omnibus issuance plus a large redemption/burn, not visible external on-chain positioning. It also means the withdrawal-seam experiment is even more binary: public chain data currently does **not** show a broad external race into raw MUU before activation.

## Iteration 278 — Integer-UI mints are direct evidence that post-record minting is not entitlement-adjusted

The strongest neutralization hypothesis was that Nest/Binance might mint fewer raw units for post-record conversions so that, after the pending multiplier activates, the holder ends up with only the purchased UI quantity. The chain data does not support that hypothesis.

Several post-record mints are exact integer quantities when measured in **current UI units** using the active multiplier `1.0039519680686277`. The clearest late example is transaction `0x4936ae43fdb93f557d7c4418baeb60db068ef4e3073909f5f065833a08e4e181` at `2026-12-15T19:35:30Z`: it minted `70.72051478` raw units, which equals `70.999999996` UI units — effectively exactly 71 shares under the ERC-8056 formula. Six Dec10 mints show the same exact-integer pattern. If minting were adjusted for the pending Dec17 multiplier, these quantities would not align to integer UI under the current multiplier.

This does **not** prove any external user exploited the seam: the mints were operationally transferred into a Binance/hot-wallet address, and internal-account eligibility can still be separate. But it does strongly suggest the minting process uses the current multiplier mechanically and does not embed a forward entitlement adjustment. Therefore raw units withdrawn or otherwise held on-chain before activation appear structurally exposed to the global multiplier unless operations intervene later.

This is the most important positive evidence for the seam hypothesis so far. It remains balanced by the fact that holder count is flat, no external race is visible, withdrawal can be delayed/rejected, and no live trade or real conversion has validated the path.

## Iteration 279 — Historical pending-multiplier publication is too late to neutralize pre-suspension withdrawals

Exact September chain events show pending multiplier publication typically occurs only minutes before activation: AVGO lead `18m49s`, MUU `18m49s` (`01:11:11` transaction for `01:30` activation), SOXS about `21m49s`, SOXL about `13m50s`, TQQQ about `8m50s`, and SQQQ only about `42s`. EWY/EWT/ARTY December machine-readable leads were similarly only about 8–17 minutes.

For tonight's MUU event, withdrawals suspend at `00:00 UTC` but activation is `01:00 UTC`. If the historical pattern holds, the exact pending multiplier will not appear until roughly `00:38–00:59 UTC` — after external withdrawals are already closed. Therefore the system cannot rely on the public pending multiplier to entitlement-adjust ordinary pre-suspension withdrawal/conversion minting unless a separate private operational process performs that adjustment. The integer-UI mint evidence in Iteration278 suggests no such adjustment is embedded in mint quantity.

This further sharpens the forward experiment. A participant acting before midnight must estimate the multiplier from public issuer/tax/conversion evidence rather than the exact chain value. That is precisely the type of structural, research-driven decision the paper loop is designed to test. It is also why broad market prices can remain inefficient: the exploitable path is operationally narrow, uncertain, capacity-limited, and not available to ordinary internal spot holders.

## Iteration 280 — The seam appears caused by exchange processing latency, not ordinary dividend design

The chronology is important. Direxion/OCC had already made the MUU short-term capital-gain distribution public before the Dec10 record/ex-date: the OCC memo is dated Dec9 and states record/ex-date Dec10, payable Dec17. Binance's bStock support notice was published only Dec13 — after the record date had already passed. Binance therefore snapshot internal accounts retroactively at Dec10 01:00 UTC but scheduled the on-chain multiplier for the payable date, Dec17 01:00 UTC.

This differs from EWY/EWT/ARTY, where Binance's notice preceded the Dec15 snapshot/activation and conversion/withdrawal could be closed before the event. The MUU seam is therefore not a normal feature of dividend markets; it is a consequence of late venue-side corporate-action processing combined with a global multiplier whose activation follows the payable date.

If confirmed, the broader research signal is not simply “buy dividends.” It is a more specific market-design anomaly: **late tokenized-venue corporate-action processing can create exploitable seams when record-date entitlement and raw-token scaling diverge**. Such seams should be rare, capacity-limited, operationally fragile, and subject to rejection/freezing risk. That rarity does not invalidate the experiment; it makes exact forward evidence more valuable.

## Iteration 281 — Formal seam mechanics

The seam can be written exactly. Let `M0` be the active ERC-8056 multiplier before activation and `M1 = M0(1+g)` after activation. A post-ex-date conversion of one underlying share into one UI bStock creates approximately:

`raw = 1 / M0`.

If that raw quantity is not entitlement-adjusted, then after activation the same raw balance represents:

`UI_after = raw × M1 = (1/M0) × M0(1+g) = 1+g` shares.

Thus the holder starts with one share-equivalent and mechanically ends with `1+g` share-equivalents. If the post-ex share price is `P`, the gross windfall is approximately `gP` per share, before fees, spread, impact, rejection/freeze risk, funding, and hedge cost. For MUU, `g` is roughly `2.5%` under 30% withholding or `3.57%` if exempt.

The ordinary internal spot buyer is different: Binance says they are not snapshot-eligible, so their internal ledger need not credit `g`. That is why the seam can exist without MUUB spot repricing. The exploitable quantity is limited to the subset of users who can actually withdraw or otherwise hold raw units through activation. This is a precise, testable market-design hypothesis rather than a generic dividend-carry claim.

## Iteration 282 — The seam detector generalizes, and MUU is the only high-severity case in the captured notice tape

A reusable parser now scans Binance bStock notices for record/activation timing seams: snapshot time, multiplier activation time, withdrawal suspension, conversion suspension, and explicit “conversion not affected” language. Across the captured corporate-action tape it finds exactly one high-severity case: MUU, with a `168h` snapshot-to-activation delay and `167h` of post-snapshot withdrawal availability before suspension. No other captured notice currently reaches high severity.

This is important for two reasons. First, it validates that tonight's event is genuinely unusual rather than a generic feature of all bStock corporate actions. Second, it converts the discovery into repeatable intelligence infrastructure: future late-processed corporate actions can be flagged before activation rather than reconstructed afterward.

Code is on [PR #25](https://github.com/rexonce/marketzero/pull/25) in `scripts/scan_bstock_activation_seams.py`; tests cover both the MUU high-severity shape and the EWY no-seam shape. The scanner is measurement infrastructure only and does not itself establish executability.

## Iteration 283 — EWY's massive pre-event burn shows the operator/market-maker structure, not a liquid public race

A repeated-union public-chain scan of mint/burn events around the Dec15 EWY/EWT/ARTY activation found a striking comparator to MUU. EWY had almost no minting in the 10-hour window (`0.073` raw units) but a very large burn of `67,746.62883` raw units at approximately `2026-12-14T23:50:20Z`, ten minutes before the conversion/withdrawal suspension, plus another `287.772` after midnight. Current EWY raw supply is only about `57.5k`, so the main burn was larger than the entire current supply. The burn came from the same redemption-style address later observed in the MUU burn (`0xc94e...6b8b`).

This helps explain why EWY had no meaningful executable race: a large fraction of supply was redeemed/burned into the traditional-stock side before the snapshot/activation boundary, and public bStock liquidity was tiny. It also confirms that the operator/market-maker structure actively manages supply around corporate actions.

ARTY differed: minting continued even after the nominal midnight suspension (`89` raw at approximately `00:30`, `78` at `00:35`), but the amounts were small. EWT had only `5` minted. The scan is best-effort because public BSC log RPCs can be intermittently incomplete, but it used repeated union queries and is strong evidence for the large burns.

Key implication: corporate-action supply management is active and venue-specific. The MUU seam cannot be assumed executable merely because a global multiplier exists; redemption/mint operations can dominate public liquidity. Nevertheless, the MUU integer-UI mint evidence still shows no obvious forward entitlement adjustment in the mint amount itself.

## Iteration 284 — Statutory evidence now favors the gross/no-withholding MUU path

The exact statutory chain is stronger than the prospectus's generic 30% dividend language. IRC §881(e)(2) states that no tax is imposed under the foreign-corporation regime on any properly reported **short-term capital gain dividend** received from a regulated investment company. MUU's distribution is explicitly reported by Direxion/OCC as a short-term capital gain. BTech Holdings is a foreign corporation. Therefore the legal baseline is gross receipt, not 30% withholding.

This does not guarantee operational treatment: Alpaca or the custodian could still conservatively withhold if reporting/documentation is imperfect, and the issuer deducts fees/costs. But it shifts the central expectation toward the gross path. At the frozen paper entry vwap near `$14.014`, the gross increment is approximately `356.6bp`, versus about `249.6bp` under flat 30% withholding. Tonight's exact multiplier is therefore an unusually clean natural experiment in both tax mechanics and market design.

This also reinforces the conversion-price control from Iteration273: ordinary income in September was reinvested at almost exactly 70% of gross; capital gains tonight should be near 100% if the statute is operationally respected.

## Iteration 285 — Execution-cost policy is now frozen before the MUU event

The cost model is no longer post hoc. Immutable cost-policy row sha256 `81be6bc39ae63be37894f80a5a49b198d1f40d84224d3c708c5cd2b60b2be63f` freezes the evaluation rules before activation:

- regular Binance spot: `10bp` maker or taker per side;
- regular TradFi perpetual: `0bp` maker, `4bp` promotional taker per side;
- conservative all-taker fixed round trip: `28bp` total;
- entry impact is the already frozen visible-depth cost (`13.89bp` spot + `7.11bp` perp);
- exit impact must be measured forward, not filled in favorably afterward;
- exact observed funding is included;
- central withdrawal cost is zero with a `5bp` sensitivity;
- operational rejection is treated as failure, not averaged away.

This makes the forward test much harder to game. Even before exit impact, the conservative cost hurdle is roughly `49bp` (`28bp` fixed + `21bp` visible entry), so the gross/no-withholding credit near `357bp` has a large apparent buffer while the 30% path near `250bp` has a smaller but still material buffer. That buffer is precisely why the operational seam—not forecast accuracy—is now the dominant uncertainty.

## Iteration 286 — External MUUB venue capture adds a second public price test

Public LBank ticker/depth capture is now running every 30 seconds and is supervised across VM restarts. This matters because MUUB is not solely a Binance-internal market: external public venues and BEP20 withdrawal routes can reveal whether the seam is being priced outside Binance.

Initial evidence does **not** show a large dividend premium. Around `2026-12-16T10:49Z`, Binance MUUB was approximately `13.95/13.96`; LBank depth was approximately `13.94/13.98` with mid near `13.96`. LBank's last-trade ticker was higher, but last prints are stale/noisy relative to live depth. Thus the executable cross-venue spread was essentially overlapping, not a `250–357bp` premium. This is another forward measurement stream, not yet evidence for or against the treatment path.

Code is on [PR #25](https://github.com/rexonce/marketzero/pull/25); raw tape is `/home/ubuntu/repos/marketzero/artifacts/external_bstock_venue_snapshots.jsonl`.

## Iteration 287 — Return denominators and withdrawal cost assumptions are fixed

Two final measurement choices are frozen. Capital-convention row sha256 `686928fd45c030929ebaebf5e1fdce4b8613377baab37baef3ba38aeb040c111` requires results to be reported in four ways: USD, bp of the `$10k` per-leg notional, percent on `$20k` fully collateralized capital, and percent on approximately `$13.33k` practical 3x-margin capital. This prevents the event from looking artificially large merely because margin denominators are chosen afterward.

Public fee evidence also indicates Binance BEP20 bStock withdrawals are zero-fee or near-zero (minimums are small), so the central cost model uses zero withdrawal cost with a `5bp` sensitivity. This makes the seam economically meaningful even at `$10k` if the treatment path truly works — but also highlights why rejection/delay, not fee level, is the binding operational risk.

## Iteration 288 — New post-record supply is still going to the operational hot wallet, not external holders

A new MUU mint appeared at `2026-12-16T10:45:18Z`: `455.85150375` raw units in transaction `0x9b54afae3b7a63ad8d372ebe5755dc31e560ff7561bb097554992eadb0e83d8f`, immediately transferred to the same Binance operational hot wallet. Total raw supply is now about `186,511.93`.

The first supply-ownership breakdown shows:

- hot wallet: `121,875.73` raw units;
- minting/redemption addresses: zero;
- unlabeled/other holders: `64,636.21` raw units, about `34.7%` of supply.

Crucially, the new mint increased the hot-wallet balance, not the unlabeled balance. Thus there is still no visible external on-chain race into raw MUU. Either potential exploitation remains unrecognized/inaccessible, or participants are waiting closer to the withdrawal suspension. A persistent supply-breakdown recorder now captures this split every 30 seconds; code is on [PR #25](https://github.com/rexonce/marketzero/pull/25).

## Iteration 289 — External raw MUU supply appears unchanged since the record snapshot

Combining the transfer ledger with the pinned supply breakdown gives an exact ownership identity. Current raw supply is `186,511.93467`; hot-wallet raw balance is `121,875.72687`; unlabeled raw supply is `64,636.20780`. Post-record minting is now about `172,101.45154`, and the large burn was `78,873.00677`. Because every observed mint went into the hot wallet and the burn came out of it, the implied pre-record unlabeled supply is also `64,636.20780` — exactly unchanged.

This is strong negative evidence against a visible external exploitation race so far. Post-record supply has almost doubled operationally, but the incremental raw units remain inside Binance's operational hot wallet. No external holder cohort is visibly positioning for the global multiplier. If exploitation occurs, it is therefore likely to happen very close to the midnight withdrawal cutoff, remain inside Binance operationally, or fail because withdrawals/conversion are not actually available.

This measurement is much stronger than watching holder count alone and will be a key pre/post activation comparison.

## Iteration 290 — No ordinary post-record Binance withdrawals are visible at all

The transfer ledger is even sharper than aggregate supply. Since the Dec10 record snapshot, the Binance hot wallet has only one material outgoing transfer: the `78,873.00677` raw-unit transfer to the redemption/burn address on Dec15. There are no visible ordinary user withdrawals from the hot wallet to external addresses. The only non-mint incoming hot-wallet transfer is about `0.8917` raw units.

This means the external raw-token treatment leg currently has no visible participation from Binance users. If anyone exploits the seam through Binance, they either have not withdrawn yet, use another venue/custody path, or the scan still has residual RPC completeness risk. The result also explains why unlabeled supply is unchanged: post-record issuance is internal/operational, not external positioning.

Forward discriminator: a genuine exploitation race should create material hot-wallet outflows to non-operational addresses before `2026-12-17T00:00Z`. Absence of those outflows is strong evidence that the seam is unrecognized, inaccessible, or operationally blocked.

## Iteration 291 — The precise duplication mechanism is now clear

The seam is best understood as a conflict between two incompatible entitlement ledgers:

1. **Internal ledger:** Binance will credit users who held MUUB at the Dec10 snapshot, regardless of what those users do afterward.
2. **On-chain ledger:** the smart contract multiplier scales every raw token globally at activation, regardless of when its current owner acquired it.

Therefore a post-snapshot buyer who acquires MUUB and withdraws it before activation can potentially receive the multiplier benefit on-chain, while the snapshot seller can also receive the internal credit. If both happen, the same underlying dividend economics may be credited twice. This is the actual structural duplication being tested — not merely “post-record holders receive a dividend.”

New post-record minting creates a second related issue: raw units minted at the current unadjusted multiplier can dilute the pending distribution unless the minting process entitlement-adjusts them. However, that dilution primarily harms existing holders; it is not required for the withdrawal duplication exploit.

This interpretation explains why the key evidence is specifically **hot-wallet outflows to external wallets**. Simply holding or trading inside Binance cannot prove the duplication. A successful exploit requires post-snapshot acquisition plus withdrawal before cutoff, then unadjusted activation of that external raw balance.

## Iteration 292 — The Dec10 market adjustment proves the duplication is economically material

Newly reconstructed minute-level spot/perp history shows a sharp eligibility-date adjustment exactly at the `2026-12-10T01:00Z` internal snapshot:

- `00:59`: MUUB spot `13.62`, MUUUSDT perp `13.14`, displayed basis `+365bp`.
- `01:00`: MUUB spot `13.13`, perp `13.19`, basis `-45bp`, with about `$92.7k` spot quote volume in that minute.
- `01:01–01:05`: basis stayed near `-17bp`.

This is almost exactly the announced `$0.49981` distribution on a roughly `$14` price — about `357bp` gross. The market therefore *did* recognize the ex-date economics and reprice MUUB sharply at the snapshot boundary. This is not an unnoticed dividend.

The consequence is important: a post-snapshot buyer pays the lower ex-dividend price on Binance. If that buyer can withdraw the raw token and the global on-chain multiplier then credits it anyway, the buyer captures a distribution the internal market explicitly removed — while the snapshot seller may still receive Binance's internal credit. That is the clean duplication channel.

The absence of material post-record hot-wallet outflows is therefore even more surprising. It suggests the channel is operationally blocked, unknown to most users, or constrained by eligibility/custody rules despite being technically observable.

## Iteration 293 — External venues show active markets but segmented transfer access

Public venue evidence now covers direct LBank and Hotcoin quotes plus CoinGecko's Binance/LBank/KCEX ticker-depth summaries in the same tape. The latest CoinGecko evidence shows KCEX as the deepest external MUUB venue, with roughly `$250k` visible cost-to-move-2% on each side and multi-million-dollar daily volume. Hotcoin is much thinner but still quotes about a `72bp` spread.

Operational access is fragmented:

- **Binance:** withdrawals reportedly open until `2026-12-17T00:00Z`; spot trading and 1:1 conversion remain open.
- **KCEX:** MUUB deposits were already closed Dec7 and withdrawals close Dec19; trading remains active until then.
- **LBank:** deposits were suspended Dec14 at `02:45Z`; no matching withdrawal suspension was found in public notices.
- **Ourbit:** delisted MUUB Dec8 before the record event.

This fragmentation makes the chain tape critical. A real user-facing duplication attempt should show observable hot-wallet or venue-custody outflows before their respective cutoffs. So far Binance shows none. External venue data now records whether prices/depth react even if direct withdrawals stay unused.

## Iteration 294 — The market priced the *gross* distribution, not a 30%-withheld amount

The minute-level adjustment is quantitatively informative. Immediately before the snapshot boundary, MUUB was about `13.62`; the 01:00 candle closed at `13.13`, a `$0.49` one-minute adjustment. The announced distribution is `$0.49981`, so the observed move is about `98%` of the gross amount.

This strongly favors the gross/no-withholding hypothesis for the on-chain multiplier: about `357–384bp` rather than the flat-30% alternative around `250–269bp`. The move is much too large for a clean 30%-withheld value (`~$0.35`).

Caveat: the adjustment can include market-maker quote movement and normal MUU volatility in the same minute, so it is evidence rather than proof. But it now lines up with statutory evidence that short-term capital-gain dividends paid by a RIC to foreign holders are not U.S.-taxed. Tomorrow's exact on-chain multiplier is a sharp discriminant.

## Iteration 295 — Post-record minting may shift the seam from users to the operator

The clean ledger model now has two channels:

- **External withdrawal duplication:** a post-snapshot buyer withdraws existing raw MUUB; both the withdrawn token (global multiplier) and snapshot seller (internal credit) may receive value.
- **Post-record mint dilution:** new raw units minted at the pre-adjustment multiplier dilute the pending dividend pool. Those new raw units also receive the global multiplier even though they did not exist at record.

The second channel is especially important because almost `172k` raw MUUB was minted after the snapshot and routed to the operational hot wallet. If those units back post-record internal customer balances whose holders are not eligible for the internal credit, then the resulting multiplier surplus can remain inside Binance/issuer operations rather than accruing to those customers.

This may explain the lack of an external user race: the exploitable value may be captured operationally by the platform through mint/holding mechanics, while ordinary internal buyers cannot access it unless withdrawals execute to external addresses. The paper experiment remains a valid measurement of the *user-accessible* leg, but the operator-level dilution is a separate ethical/structural issue now measurable in the tape.

## Iteration 296 — Post-record minting creates a much sharper multiplier discriminant

A critical conservation-of-backing model is now frozen. If all raw units participate in one global multiplier and post-record minting was not entitlement-adjusted, the multiplier increment should be diluted by the pre-record supply fraction.

Frozen inputs:

- pre-record raw supply `R0 ≈ 93,283.49`;
- latest raw supply `Rt ≈ 186,511.93`, so `R0/Rt ≈ 50.02%`;
- current multiplier `M0 = 1.0039519681`;
- announced gross distribution `$0.49981`;
- frozen reference price `$14.014438`.

Under conservation, `M1-M0 ≈ M0 × net_distribution / price × R0/Rt`. This yields four distinct outcomes:

| Mechanism | Expected increment |
|---|---:|
| gross, no dilution | ~357bp |
| 30% withheld, no dilution | ~250bp |
| gross, global post-record dilution | ~179bp |
| 30% withheld, global post-record dilution | ~125bp |

The exact on-chain event therefore distinguishes three questions at once: withholding treatment, whether post-record mints are entitlement-adjusted, and whether the operator bears/dilutes the discrepancy. Freeze sha256 `945e29f55b06c5344c772ed9b65d230133368e79acb19b1b9d38039ecb579709`.

## Iteration 297 — Supply drift is itself a measurable corporate-action risk

The broad on-chain tape shows many leveraged bStocks mint continuously, not only during event processing. In the latest ~8.5h window, examples include SNXX `+17,059` raw units, SOXL `+11,175`, SOXS `+5,052`, SQQQ `+1,410`, and MUU `+1,985`. MUU's exceptional seven-day snapshot-to-activation gap allowed post-record supply to roughly double; ordinary same-day events should dilute much less, but the effect is not zero.

This adds a new causal variable for every future leveraged-distribution decision: record-to-activation raw-supply growth. For the policy freeze, high supply growth between snapshot and activation should either lower the predicted multiplier increment or fail closed when issuer entitlement adjustment cannot be verified. This is especially important because the seam scanner can identify delayed activations before issuer amounts are known.

## Iteration 298 — Verified contract source confirms the dilution channel

The MUU proxy resolves to a Sourcify-verified implementation. The source confirms the exact mechanics needed for the seam:

- `mint(uint256 amount)` mints **raw units** directly to the issuer/operator caller; it does not mint a UI amount and does not apply a forward dividend entitlement adjustment.
- Every transfer, mint, and burn checks the external compliance contract; transfers can be paused through the pause manager.
- `setUIMultiplier(newMultiplier, effectiveAt)` is callable by admin/issuer roles; it requires a future effective timestamp and scheduled changes can be overwritten by an authorized caller.
- `TransferWithUIAmount` reports UI amount using the **current** multiplier, not a pending one.

This is now code-level evidence for the dilution hypothesis: if operator minting creates post-record raw units at the unadjusted multiplier and the same pending multiplier later scales all raw units, the new supply participates in the dividend unless the operator manually reconciles it. The event outcome near `125/179/250/357bp` will directly test which operational convention was used.

## Iteration 299 — Contract control-state capture now live

The supply recorder now pins one block and records not only balances but also `mint_enabled`, `burn_enabled`, compliance address, pause-manager address, and multiplier effective timestamp. Current MUU state: minting and burning are both enabled; no pending multiplier effective timestamp is visible. This closes a critical observation gap before withdrawal suspension and activation: if the operator disables mint/burn or changes operational contracts before the adjustment, the forward tape will show it at the exact pinned block.

## Iteration 300 — Pause/blocklist surveillance is live

The compliance and pause-manager contracts are also Sourcify-verified. Their source shows token-level pausing, global pausing, per-token blocklists, and a global sanctions list. The supply tape now records at each pinned block whether MUU is paused, whether all tokens are paused, and whether labeled operational addresses are blocked/sanctioned. Current state: unpaused, not globally paused, and none of the labeled operational addresses are blocked or sanctioned. This converts the operational-freeze hypothesis into a directly observable forward variable rather than a post-hoc excuse.

## Iteration 301 — Operational role membership now resolved from chain

The supply tape no longer trusts hard-coded role labels alone. At every pinned block it reads `DEFAULT_ADMIN_ROLE` and `ISSUER_ROLE` membership directly from the verified token contract, merges any newly granted operational addresses into the balance and compliance queries, and records the exact role-member list. Current membership matches prior labels: one admin and three issuer/operator contracts. This closes a surveillance gap where a newly granted operational wallet could silently warehouse post-record supply while being misclassified as an external holder.

## Iteration 302 — Ex-dividend literature sharpens the interpretation

Classic ex-dividend microstructure research supports the current test design. Boyd and Jagannathan find that marginal price drop is often close to one-for-one with the dividend, but the relation becomes nonlinear when tax-neutral arbitrageurs, dividend capturers, and taxable investors coexist with different transaction costs. Koski shows that after explicitly modeling bid/ask execution, tax-neutral short-term traders generally cannot profit at observed prices. That is exactly the right null hypothesis here: a large apparent dividend credit is not edge unless it survives realistic spread, depth, adverse selection, timing, and operational accessibility. The MUU seam is interesting precisely because the normal one-for-one price adjustment already occurred at the record snapshot, while the wrapper's global multiplier credit is delayed by seven days; this creates a nonstandard segmentation test rather than a conventional dividend-capture trade.

## Iteration 303 — Post-record MUU minting is continuing

A new `141.30567356` raw-unit mint appeared at `2026-12-16T11:20:23Z` and was transferred immediately to the Binance hot wallet. Total raw supply is now `186,653.24034348`, hot-wallet inventory `122,017.03254785`, while unlabeled supply remains exactly `64,636.20779563`. Under the frozen conservation formula this moves the gross diluted discriminant only slightly (about `178.8bp` versus the frozen `179.077bp`), but it proves post-record inventory creation is still active hours before suspension. So far it remains inside labeled operational custody; no external user withdrawal race is visible.

## Iteration 304 — Contract governance risk is first-order, not tail risk

The verified contracts show three direct controls that can invalidate a seemingly executable seam: the operator can overwrite a pending multiplier before activation, pause one token or all tokens, and block/sanction specific wallets. These are not theoretical audit notes; they are live contract powers. Therefore any forward valuation of the withdrawal/conversion seam must include an operational-intervention state variable. A user-side exploitation path can be economically positive before intervention yet worthless after a wallet is blocked or transfers are paused. This is a central reason the experiment remains research-only paper evidence rather than a live-trade authorization.

## Iteration 305 — Near-zero external on-chain mobility before the seam

A repeated-union scan across public BSC endpoints for Dec14–16 found no missing ranges in the control scan. Excluding operational mint/burn/hot-wallet flows, only two external-touching MUU transfer transactions appeared: one real but tiny Binance DEX Router trade of `0.00525358` raw units (about `$0.07`) and one dust transfer of `1e-18`. No token pause, token-specific blocklist, role change, multiplier overwrite, or multiplier scheduling event appeared in the scan window. Two global sanctions-list additions did occur, but none of the sanctioned addresses currently holds MUU. This is strong evidence that the large unlabeled supply is static/custodial rather than actively racing the seam.

## Iteration 306 — Exact archive state falsifies the earlier pre-record supply estimate

Pocket's archive-capable BSC endpoint successfully returned pinned historical `eth_call` state at the exact record snapshot block `138438777` (`2026-12-10T01:00:00Z`). Exact raw supply was `138,440.47121687`, not the previously inferred `93,283.48989337`. Hot-wallet raw inventory was `73,325.37609166`; unlabeled supply was `65,115.09512521`. The result is identical one block before/after and the multiplier was the current `1.0039519680686277`, so this is direct archive evidence.

This materially corrects the dilution discriminant. Using current supply `186,653.24034348`, `R0/Rt` is about `74.17%`, not `50.02%`. The revised discriminant is approximately:

- gross / no dilution: `358.0bp`
- gross / global dilution: `265.6bp`
- 30% withheld / no dilution: `250.6bp`
- 30% withheld / global dilution: `185.9bp`

The exact multiplier test is now less clean than originally framed because gross+dilution and withholding+no-dilution are close. Even more important: within 10,000 blocks after the record snapshot, total supply had already risen to `167,283.78622922`; post-record inventory expansion began almost immediately, but it remained in operational custody rather than external wallets. The earlier freeze remains immutable evidence of what was believed pre-event, but the final analysis must use exact archive supply rather than the erroneous reconstruction.

## Iteration 307 — Archive checkpoints show operational inventory swings, not a public race

Direct archive supply checkpoints now show the exact shape of post-record supply management:

| UTC checkpoint | total raw | hot-wallet raw | unlabeled raw |
|---|---:|---:|---:|
| Dec10 01:00 record | 138,440.47 | 73,325.38 | 65,115.10 |
| Dec10 02:15 | 167,283.79 | 102,168.69 | 65,115.10 |
| Dec14 18:00 | 412,373.54 | 347,737.33 | 64,636.21 |
| Dec15 14:25 | 247,535.66 | 182,899.45 | 64,636.21 |
| Dec15 23:21 pre-burn | 262,236.60 | 197,600.39 | 64,636.21 |
| Dec15 23:27 post-burn | 183,363.59 | 118,727.38 | 64,636.21 |
| Dec16 11:36 | 186,653.24 | 122,017.03 | 64,636.21 |

This is decisive market-structure evidence: post-record supply did not merely drift; it tripled and then was repeatedly burned/re-minted inside operational custody. Meanwhile unlabeled supply has been exactly static since at least Dec14 and changed only about `478.9` units after the record. There is still no evidence of a user-accessible withdrawal or accumulation race. Therefore the exact multiplier outcome will test operator accounting conventions, but it cannot by itself validate an executable public arbitrage: the external supply needed for that arbitrage appears not to have moved.

## Iteration 308 — Corrected discriminant is now frozen before activation

A new immutable row `muu_corrected_archive_supply_discriminant_v1` was appended without editing the earlier incorrect freeze. Its self-hash is `281eef7e3853856718764f28b0a03c8e9d54d47ad33f42787a64915b0af50f3b`, and it pins the archive checkpoint artifact hash `ab1b3bcfaf800efa34b3fb13c1084e183874698f382f251f02b5e5cb9f8e1f65`. This preserves the forward protocol honestly: the old row documents the initial supply misconception, while the corrected row is the pre-event baseline for final evaluation.

## Iteration 309 — True unlabeled float is only about 1.7k raw units

Binplorer's indexed holder table identifies the largest previously unlabeled balances. The top non-hot-wallet holder is Binance Cold Wallet 28 with `49,856` raw units; the next large holders are a Binance/Ceffu deposit wallet (`8,570.41`), a bStock custody proxy (`3,391.60`), and Binance 138 (`1,097.61`). After labeling those four wallets in the live supply tape, unlabeled supply falls from `64,636.21` to only **`1,720.60` raw units** (roughly `$24k` at `$14`). This radically reduces the plausible capacity of any public on-chain withdrawal/multiplier race. Most apparent “external” supply is actually exchange/custody inventory, not independent self-custodied users.

## Iteration 310 — Indexed top-holder surveillance is live

A Binplorer `getTopTokenHolders` recorder now captures the top 100 MUU holders every 60 seconds into `artifacts/muu_holder_snapshots.jsonl`, supervised like the other research loops. The first row confirms the concentration: Binance hot wallet `122,017.03`, Binance Cold Wallet 28 `49,856.00`, Binance/Ceffu deposit `8,570.41`, custody proxy `3,391.60`, and Binance 138 `1,097.61`. This gives direct forward evidence if any new large non-custodial wallet appears before or after activation.

## Iteration 311 — Indexed history confirms the seam was not publicly exploited

Binplorer token history since the record block confirms the same conclusion with much better coverage than raw public-RPC logs. Of 799 indexed operations since `2026-12-10T01:00Z`, the only notable non-operational-looking flows were market-maker/router churn: the largest was a `77.123` raw-unit custody-proxy↔DEX-router cycle that returned to custody later the same day; another `29.659` unit route moved from an external seller into the same custody proxy. Binance 138 redeemed `477.549` raw units on Dec12, which explains the observed fall in unlabeled supply. Net external-holder flow is negative, not accumulation; direct deposits into the Binance hot wallet were only about `0.94` and `0.89` units. Combined with the new holder labels, the public-race hypothesis remains falsified unless a new large non-custodial holder appears in the next holder snapshot.

## Iteration 312 — Exact record-date holder composition is now reconstructed

Direct archive calls at the exact record block `138438777` show total raw supply `138,440.471`; Binance hot wallet `73,325.376`; Binance Cold Wallet 28 `49,856.000`; Binance/Ceffu deposit `8,570.408`; bStock custody proxy `3,360.292`; Binance 138 `1,575.154`; leaving only **`1,753.241` raw units** in all other wallets. At the latest pinned block, total is `186,653.240`, hot wallet `122,017.033`, and true unlabeled supply is `1,720.598`. Thus almost the entire post-record net supply expansion is concentrated in the Binance hot wallet (`+48,691.657` raw), while independent on-chain float was static. This strongly suggests the dilution/mismatch question is about Binance custody/backing inventory rather than public self-custody traders. It does not prove whether that inventory represents eligible user entitlement, market-maker inventory, or unallocated operational backing; the activation multiplier and post-event accounting are needed to distinguish those cases.

## Iteration 313 — Prospectus implies a structural one-cohort-must-lose design constraint

The ADGM Reddit bStocks prospectus states that each Certificate is backed 1:1 by underlying shares held in segregated custody, and that dividends on that custody position are reinvested and reflected proportionally through the Multiplier. It also makes the off-chain CSD Master Ledger the primary record of title even for delivered-out on-chain positions. Applying those rules to MUU exposes a structural constraint: raw units minted after the Dec10 ex/record date should be backed by post-ex MUU shares that do **not** receive the capital-gain distribution. A single global multiplier cannot simultaneously give pre-ex raw units the full dividend entitlement and post-ex raw units zero entitlement. If the multiplier is diluted by post-ex supply, pre-ex holders subsidize post-ex holders; if it is not diluted but still applies globally, post-ex certificates become economically over-credited relative to their backing unless the issuer minted them at an adjusted raw quantity or otherwise segregates entitlement in the CSD ledger. The exact MUU activation multiplier is therefore not just a tax test: it is a direct measurement of how the issuer resolves a legally and mechanically impossible one-size-fits-all corporate-action design.

## Iteration 314 — U.S. tax prior favors no withholding on the MUU short-term capital-gain dividend

The legal prior is now stronger: IRC §871(k)(2) exempts properly reported short-term capital gain dividends of a regulated investment company from the normal 30% U.S. withholding tax for nonresident investors, subject to exceptions and valid documentation. MUU's `0.49981` distribution is explicitly labeled a short-term capital gain by Direxion/OCC. Therefore the clean legal base case is no withholding; a multiplier near the 30%-withheld scenarios would instead indicate conservative issuer/broker withholding, misclassification, non-RIC treatment, or operational deductions rather than the straightforward statutory treatment.

## Iteration 315 — A precise pre-activation entitlement-adjustment observable

Under the gross no-withholding scenario, the credit fraction is about `3.5755%`. If post-ex raw units were minted without entitlement adjustment, correcting them retroactively requires reducing their raw quantity by about `c/(1+c)=3.452%`. Applied to the current net post-record supply increase of `48,212.769` raw units, that is approximately **`1,664` raw units**. This creates a sharp forward observable: a targeted pre-activation burn/inventory reduction near that magnitude is evidence of operational entitlement correction; no correction plus a no-dilution multiplier implies over-credit of post-ex inventory unless the CSD ledger overrides displayed balances; a globally diluted multiplier implies pre-ex holders subsidize post-ex inventory. This prediction was immutably frozen before activation (`muu_postex_inventory_adjustment_forecast_v1`).

## Iteration 316 — Operational burns cluster in a nightly reconciliation window

Exact burn timestamps are not random: major burns occurred at `23:27:45Z` Dec10, `23:27:58Z` Dec14, and `23:27:44Z` Dec15, with smaller weekend burns near `23:26Z`. This looks like an end-of-US-session custody/redemption reconciliation batch. Because the activation is `01:00Z` and deposits/withdrawals suspend at `00:00Z`, tonight's roughly `23:27Z` batch is the final major opportunity for pre-activation inventory correction. A focused reminder was created for `23:35Z` to test the frozen `~1,664` raw-unit entitlement-adjustment observable and to update the final dilution reference.

## Iteration 317 — Corrected causal interpretation: Dec10 was the ex-date price drop, not the multiplier activation

A critical framing correction: the Dec10 `01:00Z` spot/perp repricing was the underlying MUU ex-dividend price drop, not the bStock multiplier activation. The multiplier activation is deferred to the Dec17 payable date. Therefore tonight's test is not “will the price drop again mechanically?” The correct question is whether post-ex certificates economically carry an embedded reinvestment claim that the market has failed to price. In a traditional market, post-ex buyers have no such claim. In the bStock design, if the global multiplier credits activation-time holders regardless of acquisition time, then post-ex certificates do carry that claim and are underpriced when they trade near the ex-dividend underlying price. At activation, the economically clean outcome is not another price drop: price per UI unit can stay near the underlying price while quantity increases. The profit mechanism is monetizing the extra units, not predicting a second ex-dividend drop.

## Iteration 318 — September disclosures imply the multiplier formula is not supply-diluted

The exact ADGM disclosure for MUU's September dividend states pre-adjustment certificates outstanding `56,175.732228`, post-adjustment `56,397.736928`, multiplier `1.003951`, and adjustment on the Sep22 ex-date. The pre-adjustment number matches direct archive supply (`56,175.735`) almost exactly. Critically, the multiplier increment is a per-underlying dividend reinvestment rate, not a supply-weighted dilution calculation: it is consistent with roughly `70% × $0.20279 / ~$35.9`. Prior frozen entries in the September reconstruction were mostly **before the snapshot**, so they were not clean post-record seam tests. The current MUU case is structurally different and much sharper: the snapshot was Dec10 but activation is deferred to Dec17, while post-record supply expanded substantially. If the same non-diluted per-underlying formula is used, post-record inventory receives the full credit mechanically; if the formula is reduced toward the diluted scenarios, that would be evidence of a process change or explicit supply adjustment.

## Iteration 319 — The real seam is on-chain custody, not an ordinary internal Binance spot purchase

The corrected structure has three distinct holder classes: (1) Binance users holding at the Dec10 snapshot, explicitly eligible; (2) Binance users buying after the snapshot, explicitly not eligible under the announcement; and (3) on-chain holders at activation, for whom the verified ERC-8056 multiplier mechanically increases displayed UI balance regardless of acquisition time. The exploitable seam is therefore not simply buying MUUB inside Binance after the snapshot. It requires obtaining self-custodied on-chain raw units before the deposit/withdrawal cutoff, then monetizing the multiplier credit afterward. This also explains why the frozen internal spot/perp paper trade is a market-pricing/control measurement rather than proof of entitlement. EWY/EWT/ARTY hypothetically show enormous post-snapshot profits **if** activation-time holders are credited, but their conversion/deposit/withdrawal services were suspended before the snapshot, closing most of that path. MUU is different because conversion was announced as unaffected and withdrawals remained open until Dec17 00:00 UTC. The absence of meaningful user withdrawals so far is therefore central evidence of segmentation, operational friction, lack of awareness, or non-recognition risk — not evidence that the mechanical seam does not exist.

## Iteration 320 — Unit economics: why the post-ex on-chain credit is real value if honored

A key conceptual correction: the multiplier is not a stock split-like cosmetic requote. The ex-date price drop already removed the distribution value from the certificate/underlying price. At activation, reinvestment increases the number of economic units represented by each raw certificate. If UI price remains anchored to the underlying unit price — as September path evidence indicated — the holder's total value rises through extra units. Therefore an activation-time post-ex on-chain holder can capture real value if the raw units are honored. The central uncertainty is not arithmetic but recognition/control: the CSD master ledger remains primary, delivered-out positions are monitored, and delivery-in can be delayed/refused for compliance or eligibility reasons. Live market evidence now shows segmentation: Binance MUUB spot and MUU perp mids are both about 14.115 (zero basis), while external MUUB venues quote materially differently (KCEX/LBank around 14.14–14.18). That pattern is consistent with internal users not expecting post-snapshot credit and with external/self-custody liquidity being segmented, but it does not prove that a compliant self-custody withdrawal will be honored or monetizable.

## Iteration 321 — Correction: EWY/EWT/ARTY are not valid post-snapshot seam analogues

Archive state falsified the preliminary iShares interpretation. EWY, EWT and ARTY all switched from multiplier 1.0 to their final multipliers exactly between 00:59:59 and 01:00:00 UTC on Dec15 (block 139397851→139397852). Their pending multipliers were already visible before activation (at least by 00:53:36 UTC) but absent at 00:00:50 UTC. Therefore the minute-level calculations that hypothetically applied the multiplier to entries after 01:00 were invalid: those entries occurred after activation and cannot receive the credit again. EWY/EWT/ARTY confirm ordinary tightly scheduled activation and provide evidence about pending-multiplier visibility, not evidence about a delayed post-record seam. MUU remains the first true delayed post-record test because its snapshot was Dec10 and activation is Dec17 01:00 UTC.

## Iteration 322 — iShares activation evidence sharpens, rather than validates, the MUU thesis

Exact archive/event evidence shows EWY/EWT/ARTY pending multipliers appeared only minutes before the shared 01:00 UTC snapshot/activation: EWY at 00:43:11 (16m49s before), EWT at 00:47:11 (12m49s before), and ARTY at 00:52:11 (7m49s before). Exact `UIMultiplierUpdated` transactions are preserved in `artifacts/ishares_exact_multiplier_schedule_events_dec15.json`. At activation, futures prices fell approximately by the distribution factor (EWY about 10.0%, EWT about 7.2%, ARTY about 8.5%), while quantities increased through the multiplier. Thus ordinary same-minute activation is mostly wealth-preserving, not free profit: the price per UI unit falls as units increase. This does **not** invalidate the MUU seam; it sharpened why MUU is unusual. MUU's underlying/certificate price already dropped on the Dec10 ex-date, while activation is delayed until Dec17. If activation-time on-chain raw units still receive the full multiplier without a second proportional price drop, post-ex acquisition at the already lowered price captures real value. The decisive forward question is therefore whether MUUB undergoes a second activation-time price adjustment or remains anchored near the post-ex underlying price while quantities increase.

## Iteration 323 — Discriminant ambiguity is now explicit and frozen

MUU raw supply continued growing to about 187,196 raw units, so the discriminants moved and now overlap: gross/no dilution about 357.5bp; gross/global dilution about 264.4bp; 30%-withheld/no dilution about 250.3bp; 30%-withheld/global dilution about 185.1bp. Because 264bp and 250bp are close, the activation multiplier alone cannot cleanly separate withholding from supply dilution. A pre-event addendum (`muu_discriminant_ambiguity_addendum_v1`, sha256 `17d687c85104733d853ce47d0938810eeff986e5dd80ccf5f393a3443b6da441`) freezes this ambiguity. Final interpretation must jointly use exact activation supply, pre-activation mint/burn/reconciliation, pending event timing, holder composition, and post-activation monetization/price behavior.

## Iteration 324 — External issuer/OCC evidence shows the MUU delay is anomalous, not inherent

Official Direxion data and the OCC adjustment memo independently confirm MUU's exact terms: $0.49981 short-term capital gain, record/ex-date Dec10, payable Dec17. iShares evidence shows EWY/EWT/ARTY had payable dates Dec18 but their bStock multiplier still activated at the Dec15 ex-date, proving that BTech can and does publish/activate multiplier adjustments before cash receipt using operational funding, exactly as the prospectus allows. Therefore MUU's delayed activation on the payable date is not forced by the structure; it is a discretionary or operational anomaly. That anomaly creates the first clean post-record seam. It also means tonight's result informs not only taxation/dilution but whether the operator recognizes and corrects delayed-activation inconsistencies in future leveraged-ETF capital-gain events.

## Iteration 325 — A tiny real withdrawal proves the path mechanically works, but no post-announcement exploit race is visible

Exact post-record chain history contains one small non-operational hotwallet outflow: 0.49302006 raw MUUB on Dec10 21:31:50 UTC to `0xb98f5d4e0a3d4cad7863786c1ed275f3a771989b` (`0x4500c252...f0bacf`). Nineteen seconds later the wallet routed the tokens through on-chain liquidity and received 6.284700633 USDT (`0xfd901776...382d976`), an effective ~12.75 USDT per raw unit before comparing with contemporaneous CEX prices. This is direct evidence that post-record withdrawal, self-custody transfer, and DEX monetization mechanically work. However it occurred before the Dec13 distribution announcement and the user did not hold for activation, so it is not evidence that anyone is exploiting the current seam. No comparable post-announcement user withdrawal race is visible in the indexed history. This strengthens the operational-feasibility leg while strengthening the market-unawareness/segmentation leg.

## Iteration 326 — Basis sign convention made explicit

To avoid a sign error in tonight's interpretation, the event analyzer now reports both `spot_premium_bp_vs_perp` and `perp_premium_bp_vs_spot`. The intuitive exploit-pricing signal is **positive spot premium**: informed arbitrage should buy MUUB spot and short the perp, driving spot above perp. Near 12:24 UTC spot was about 14.20 and perp about 14.215, a spot premium of about -10.6bp, so there was still no evidence that the market was pricing a large post-record credit. Earlier uses of the unqualified word "basis" may follow the opposite convention in frozen artifacts and must not be mixed.

## Iteration 327 — Supply growth is concentrated, not broad adoption

Binance's public RWA API shows MUUB `bn_holder` unchanged at 38 and `bn_trader` unchanged at 259 from 08:20 to 12:28 UTC while raw circulating supply rose from about 185,641 to 187,405. This is direct evidence that the post-record supply expansion is concentrated in existing operational/custody/holder inventory rather than a broad public race to exploit the seam. The same API confirms the unit relation: raw token price is approximately reference/UI price times the current multiplier. Static holder count plus zero visible user withdrawals remains strong evidence against public exploitation so far.

## Iteration 328 — On-chain monetization capacity is tiny; Delivery-in is the real exit bottleneck

Tracing the small Dec10 swap identified the MUUB liquidity venues used by the router. The two apparent pool/contracts currently hold only about 3.858 and 0.275 raw MUUB respectively — roughly 4.1 raw units total, or tens of dollars. Dexscreener does not show a meaningful MUUB/USDT pair. Therefore buying or selling size directly on-chain is not a practical $10k exit path. The economically meaningful monetization path is delivery-in back to Binance after processing, or possibly a centralized external venue if deposits reopen. This materially increases the importance of the prospectus risk that Delivery-in may be delayed or refused after compliance screening. The seam can be mechanically real yet economically trapped if the operator does not honor post-record delivered-out units on re-entry.

## Iteration 329 — The correct executable design would be probe-then-scale, not blind size

Because Delivery-in is the bottleneck, the rational low-risk execution design for any future authorized live test is a staged operational probe: withdraw a small amount, confirm self-custody, deliver it back before the cutoff, verify acceptance, and only then decide whether a larger withdrawal is justified. The probe tests the exact compliance/re-entry path without committing meaningful capital to the trapped-liquidity failure mode. This is now a core design principle for the repeatable corporate-action seam scanner: mechanical credit, withdrawal feasibility, delivery-in acceptance, hedge cost, and monetization capacity are separate gates that must all pass. No live test is authorized in this session.

## Iteration 330 — Live basis still rejects credit pricing

Minute-aligned live quotes from 01:33 to 12:28 UTC show MUUB spot almost always below the MUU perp, typically by about 4–20bp. Hourly mean spot premium versus perp stayed negative in every hour (roughly -7bp to -19bp), despite the possible credit being an order of magnitude larger. The spot price rally from about 13.12 to 14.20 therefore reflects underlying/market movement, not recognition of the delayed multiplier. This is strong forward evidence for market segmentation or non-recognition, but because the on-chain mechanical path is separate, it does not by itself falsify the self-custody seam.

## Iteration 331 — Seam scanner now distinguishes post-record announcements

The repeatable scanner already flags MUU as the only high-severity activation seam: 168h snapshot-to-activation delay, 167h withdrawal-open window, and conversion unaffected. It is now upgraded on [PR #25](https://github.com/rexonce/marketzero/pull/25) to record whether the Binance notice itself was published after the record snapshot. MUU was published about 93h after snapshot, confirming that this is not merely a pay-date delay but a post-record announcement/operational lag. That distinction is critical for future automation because post-record announcements create the cleanest exploitable-information asymmetry. Tests pass; commit `eb9fb8f` is pushed.

## Iteration 332 — Formal trilemma of the delayed global multiplier

The verified ERC-8056 source confirms that `balanceOf`/`totalSupply` remain raw-denominated while UI balances are display-scaled; transfers and mints do not automatically encode entitlement cohorts. For a delayed distribution, let the dividend pool belong economically to pre-ex backing shares, with record supply `S0` and activation supply `S1 > S0`. A single global multiplier then has only three possible outcomes: (1) entitlement-preserving dilution, where the credit rate is scaled by roughly `S0/S1`; (2) full-rate credit, where post-ex units receive a windfall and the issuer/operator or pre-ex holders absorb the inconsistency; or (3) off-chain non-fungibility, where the CSD master ledger overrides uniform chain display by cohort, contradicting simple fungible-token treatment. There is no fourth outcome that preserves full entitlement, uniform backing per raw unit, and a single global multiplier. Tonight's MUU evidence is therefore a direct measurement of which branch of a structural trilemma the operator chooses.

## Iteration 333 — External research supplies the right formalism: partial state-transition markets

New 2026 research on tokenized financial markets (Naviglio/Tarantelli, “Designing Tokenized Financial Markets”) formalizes exactly the problem visible in MUU: economically conceivable actions are not necessarily executable because eligibility, inventory, custody, compliance, settlement latency and oracle/reference data restrict the feasible state transitions. This is a better model for the current system than treating price series alone as the world. The corporate-action seam should therefore be represented as a gated state machine: information → entitlement → acquisition → delivery-out → multiplier credit → delivery-in → monetization. A trade is viable only if every transition is admissible under the operator's rules. This literature-grounded state model is now a core design direction for the repeatable scanner and is a more promising path to structural trading intelligence than blindly adding nonlinear ML capacity.

## Iteration 334 — ERC-8056 itself proves UI credit is not sufficient evidence of economic profit

The official ERC-8056 specification states that raw `balanceOf`, `totalSupply`, `transfer` and settlement amounts must remain raw; scaled UI amounts must not be used for settlement, pricing, collateralization, AMM reserves, share accounting, liquidation, or authorization limits. The multiplier is therefore not magic value creation. It is economically meaningful only because the issuer's backing per raw unit and the raw-denominated reference price are supposed to change after reinvestment. For MUU, observing a multiplier increase is not enough: the decisive evidence is whether raw-denominated reference/venue pricing and actual Delivery-in credit treat post-record raw units as fully backed. This sharply reinforces the trilemma. A compliant self-custody position can still be economically trapped if the CSD values or recognizes its raw units differently from the cosmetic UI display.

## Iteration 335 — Dec10 minute tape shows a near-exact gross ex-distribution adjustment

Minute archive reconstruction around the MUU record snapshot is much sharper than the earlier coarse inference. Immediately before `2026-12-10T01:00Z`, MUUB spot traded at a large positive premium to the MUU leveraged-equity perp (`+317bp` at 00:57, `+365bp` at 00:59). In the exact `01:00` minute MUUB fell `-359.8bp` while the perp rose `+38.1bp`, moving the basis to `-45.5bp`; by 01:01 it was nearly flat. This is almost exactly the pre-registered gross credit scale (`~358bp`) and confirms two things simultaneously: the dividend claim was already removed from the post-ex price, and the market priced the claim closer to gross than to a 30%-withheld value. Therefore, if post-record self-custodied raw units also receive the full global multiplier tonight, the windfall is real rather than already represented in price. The ex-drop is not evidence against the seam; it is the necessary condition that makes erroneous post-ex credit valuable.

## Iteration 336 — A second, potentially repeatable race appears: post-snapshot stale-price selling

Trade-level evidence adds a new hypothesis distinct from post-record multiplier credit. MUUB had no trades in the final minute before the Dec10 record snapshot. Trading resumed one second after the boundary at about `13.54`, then cascaded toward `13.12–13.15` over roughly twenty seconds; about `8,612` units traded in the first two minutes. Because eligibility is fixed at the snapshot, a pre-snapshot holder could in principle keep the distribution entitlement while selling into the still-elevated post-snapshot price. Hedged with the perp, this becomes a latency/liquidity race rather than a directional dividend bet. This is not yet validated alpha: trade prints do not prove executable bid depth, snapshot cutoff timing is operationally uncertain, and the observed capacity was small. But it is a sharper, more repeatable structural mechanism than generic ML prediction and should be tested forward with exact quote/depth capture around upcoming record timestamps.

## Iteration 337 — Forward race capture is now active

The post-snapshot race hypothesis is no longer just historical reconstruction. A separate research-only recorder is now continuously capturing depth-5 approximately once per second and aggregate trades every five seconds for 17 leveraged/event-critical bStocks (`MUU,TQQQ,SQQQ,SOXL,SOXS,TMF,KORU,UVXY,INTW,MVLL,SKUU,SKDD,SNXX,AGPU,DRAM,AVGO,EWY`). This sacrifices breadth for temporal resolution because the Dec10 race was concentrated in the first twenty seconds. The recorder is now part of the supervisor restart path. This is exactly the type of forward evidence needed before treating snapshot latency as a tradable mechanism.

## Iteration 338 — Recorder flaw found and fixed before the forward race tests

The first high-frequency capture attempt was only producing depth every ~5s because the outer loop slept at the slower quote cadence. That would have missed the first-second race mechanics. The spot recorder on [PR #32](https://github.com/rexonce/marketzero/pull/32) is now corrected so quote, depth and trade cadences are decoupled, with configurable worker parallelism. After restart, leveraged bStock depth rows are arriving roughly every 1.0–1.3s per symbol instead of every 5s. This is a small infrastructure fix but materially changes the scientific quality of the upcoming snapshot/activation tests.

## Iteration 339 — Snapshot-race evaluation is now codified

[PR #32](https://github.com/rexonce/marketzero/pull/32) now includes a forward analyzer that measures post-snapshot stale-price races from depth tape rather than relying on narrative candle reconstruction. It computes pre-snapshot reference price, post-equilibrium price, exact adjustment size, visible bid premium at +1/+2/+5/+10/+20/+30/+60 seconds, fixed-notional executable sale VWAP, visible bid capacity, and traded volume over the first 20/120 seconds. It fails closed when pre or equilibrium depth is missing and explicitly treats displayed liquidity as evidence rather than proof of queue-position fills. This turns the newly discovered race hypothesis into a repeatable forward measurement.

## Iteration 340 — One-second race capture is now verified in the live tape

After connection reuse was fixed on [PR #32](https://github.com/rexonce/marketzero/pull/32), the high-frequency recorder is achieving the intended cadence: all 17 leveraged/event symbols are present and MUU depth is arriving at about a 1.0s median interval. The same session-reuse change reduced the ordinary spot recorder CPU usage by roughly an order of magnitude. This is now adequate forward infrastructure for measuring first-second stale-bid capacity rather than inferring it from stale candle closes.

## Iteration 341 — September MUU activation did not cause a visible second price drop

Minute archives around the exact September MUU activation (`2026-09-22T01:30Z`, multiplier `1.003951968`) show no discrete spot/perp repricing at the activation minute: MUUB stayed around `35.71` while the perp stayed around `35.77–35.82`, within ordinary tick/liquidity noise. This is important causal evidence for the mechanism: multiplier credit is not normally offset by a second activation-time price drop. The caveat is that the September adjustment was only about `39.5bp`, near the noise floor, and spot liquidity was thin. Still, it supports the core MUU thesis that if post-record raw units are honored tonight, the profit comes from additional UI units rather than from predicting another price fall.

## Iteration 342 — Snapshot-race policy frozen before the December events

The race hypothesis is now a pre-registered paper policy (`bstock_snapshot_race_policy_v1`, hash `8935a10e...`), not an ex-post story. The frozen design evaluates separate fixed exit arms at +1/+2/+5/+10/+20/+30/+60 seconds, reports zero-credit and full-credit accounting separately, and fails closed on missing/incomplete depth or capture gaps. This is important anti-overfitting discipline: the system cannot select the best-looking exit second after seeing the tape. The first real test universe is the December leveraged-distribution calendar, with continuous one-second depth capture already running.

## Iteration 343 — Dividend microstructure literature gives the race a theoretical mechanism

External research supports the plausibility of the post-snapshot race. Studies of ex-dividend limit-order markets find more aggressive order placement before the eligibility deadline, reduced aggressiveness afterward, and wider ex-day spreads; venue fragmentation research also finds that where dividend-motivated traders route orders affects ex-date price efficiency. The bStock design is an extreme version of this setting: eligibility is fixed at a exact UTC snapshot while trading continues continuously in one thin fragmented venue. Cum-snapshot liquidity demand can therefore leave elevated/stale displayed bids immediately after the deadline precisely when aggressive liquidity providers withdraw. This does not prove net profit, but it means the race is not an ad hoc data-mined artifact; it is a market-design prediction now being tested forward.

## Iteration 344 — Spot-flow evidence shows demand-driven minting before announcement, inventory absorption after it

Aggregate MUUB spot-flow reconstruction adds an important causal layer. Before the public Binance notice, net taker buying was strongly positive: about `+212k` units on Dec10 after the record, `+31k` on Dec11, and roughly `+242k` cumulatively before the Dec14 05:00Z announcement. After the announcement, flow flipped violently: about `-189k` on Dec14 and `-82k` on Dec15, or roughly `-268k` post-announcement. Yet raw supply kept rising and the hotwallet inventory grew. This suggests a two-regime mechanism: early post-record minting plausibly satisfied genuine buy demand, while later minting/inventory growth increasingly reflected market-maker or operator absorption of post-announcement selling. That supports the segmentation hypothesis and makes operator inventory adjustment/burn tonight more likely than broad public exploitation. It also means the exact final supply/burn evidence is essential; raw supply growth alone cannot distinguish user ownership from internal inventory.

## Iteration 345 — External monetization gates were closing before the public seam was obvious

External-venue research materially changes the monetization map. KCEX had already announced closure of MUUB deposits on Dec7 and withdrawals by Dec19 while trading continues. LBank suspended MUUB deposits at `2026-12-14T02:45Z`, shortly before Binance's public corporate-action notice. Hotcoin still shows active trading, but deposit/withdrawal state is not yet evidenced. This is exactly the partial-state-transition constraint from the tokenized-market literature: even if self-custody multiplier credit exists mechanically, the exploit is economically trapped if external venues refuse Delivery-in. The timing of LBank's suspension is also evidence of operator/venue coordination or at least rapid corporate-action risk control. The monetization gate is therefore not a secondary detail; it is central to whether the seam is executable.

## Iteration 346 — Exact Hotcoin status closes the last visible major external monetization route

Hotcoin's own public status endpoint reports MUUB trading `Active` but deposits `Offline` and withdrawals `Offline` at the latest evidence timestamp. Combined with KCEX's announced deposit/withdrawal closure and LBank's exact `2026-12-14T02:45Z` deposit suspension, every major external venue we can see is effectively trade-only for new on-chain MUUB inventory. This is a decisive operational fact for tonight: even if a post-record self-custody position receives cosmetic/economic multiplier credit, there is currently no evidenced major external Delivery-in route to monetize it. The remaining paths are tiny on-chain liquidity or Binance's own suspended-then-reopened custody flow. This makes operator-controlled entitlement treatment the dominant variable, not market price.

## Iteration 347 — Operational venue gates are now part of the live seam tape

The external-venue recorder on [PR #25](https://github.com/rexonce/marketzero/pull/25) now captures Hotcoin's official deposit/withdrawal/trading status beside quotes and depth every 30 seconds. Live output confirms the exact gate state (`trading=Active`, `deposits=Offline`, `withdrawals=Offline`) instead of relying on a one-off web search. This upgrades the seam detector from price observation to partial state-transition monitoring: future events can be rejected automatically when monetization channels are closed even if quotes look attractive.

## Iteration 348 — Estimated MUU snapshot-race pool was roughly `$1.2k` in two minutes

Using post-adjustment `13.13` as the reference, the observed MUUB stale-price premium above equilibrium was about `$597` in the first five seconds, `$340` in seconds 5–10, `$252` in seconds 10–20, and only about `$45` over seconds 20–120. Total observed premium was roughly `$1,234` on `$114k` of two-minute volume. This is a capacity bound, not executable PnL, because we do not know queue position or which side was aggressive. Still, it gives the frozen race policy a realistic scale: the first few seconds dominate, the opportunity decays within ~20 seconds, and gross pool size is small enough that capacity/queue position matters more than directional prediction.

## Iteration 349 — Official Binance FAQ makes the cohort boundary explicit

Binance's own bStocks FAQ states that buying before the ex-date puts a holder on the distribution list while buying on or after the ex-date does not; it also confirms that raw balances stay fixed while UI-displayed balances increase through the multiplier. This validates the cohort logic behind both hypotheses: post-record internal buyers should not receive credit, while a pre-record seller after the snapshot should retain eligibility. It also reinforces that the delayed-activation question is about whether the on-chain/UI layer accidentally honors post-record raw units, not whether they are legally entitled.

## Iteration 350 — Maximum post-record windfall is measurable and currently about `$25k`, not unlimited

At the latest raw supply `188,101.62`, post-record growth is about `49,661.15` raw units. If the operator applies a full gross multiplier, the post-record cohort would receive roughly `1,775` raw-equivalent extra units, about `$25.5k` at current prices. If the global increment is diluted by `S0/S1`, the post-record cohort's share of the total dividend pool is about `1,307` raw units. An entitlement adjustment visible on-chain would therefore likely be a targeted burn/transfer near `1.3–1.8k` units, not a burn of the whole post-record supply. This clarifies both capacity and falsification: the mechanism could be real but economically small tonight; a huge clean signal would matter more as a repeatable scanner result than as a one-off profit opportunity.

## Iteration 351 — Ourbit also has MUUB deposits and withdrawals disabled

The remaining plausible external venue, Ourbit, exposes an exact public status API. Its MUUB row reports `depositState=2`, `withdrawState=2`, with BSC `enableDeposit=false` and `enableWithdraw=false`. Therefore every identified external MUUB venue is now operationally closed to new on-chain transfer: KCEX, LBank, Hotcoin, Ourbit, and Hibt. This is a strong falsification of broad on-chain exploit capacity tonight. The seam can still matter scientifically, but any economically meaningful result would have to come through Binance's own post-processing custody path or a venue reopening later—not through an already-open external market.

## Iteration 352 — Both reachable external status APIs are now in the recurring tape

[PR #25](https://github.com/rexonce/marketzero/pull/25) now records Hotcoin and Ourbit operational transfer gates every 30 seconds alongside price/depth. Current live tape confirms both are closed to new MUUB chain transfers: Hotcoin has deposits/withdrawals offline while trading remains active, and Ourbit has both BSC deposit and withdrawal disabled. This makes future seam scans much more reliable because monetization feasibility is now a measured time series, not a static assumption.

## Iteration 353 — External tokenization research predicted tonight’s reconciliation architecture problem

A 2026 SSRN paper on institutional tokenization explicitly identifies the corporate-actions reconciliation gap (record date, ex-date, stock-split problems in 24/7 tokenized equity trading) and says market design must choose among trading halts, blockchain-as-authoritative records, or dual-record synchronization. MUU tonight is a live instantiation of exactly that design choice. Binance spot trading remains open, on-chain transfer gates close, and internal eligibility is snapshot-based while ERC-8056 display scaling is global. The observed venue behavior is therefore not random friction; it is an instance of a known unresolved market-design problem. This is important for generalization: the scanner should explicitly classify each event into halt, chain-authoritative, or dual-record synchronization architecture, because the exploitable seam differs by architecture.

## Iteration 354 — Forward race capture now covers the next real corporate-action snapshots

The high-frequency recorder was expanded from 17 to 19 symbols and now captures CRM and SPY depth/trades in addition to the leveraged universe. This matters because CRMB has a real eligibility snapshot at `2026-12-17T01:00Z` and SPYB at `2026-12-18T01:00Z`, giving the frozen snapshot-race policy immediate forward tests rather than only retrospective MUU analysis. Fresh rows are already arriving subsecond for CRM/SPY/MUU.

## Iteration 355 — Historical CRMB tape shows literal sub-second post-snapshot selling

The September CRMB record snapshot was `2026-09-17T00:00Z`. There were no trades in the five minutes before the boundary in the downloaded tape, but the first post-snapshot prints occurred at `00:00:00.574–00:00:00.575`, with seller-taker sign (`buyer_maker=true`). Quantities were tiny (~0.8 units in the first minute), so this is not evidence of meaningful capacity; it is direct evidence that at least some participants mechanistically trade the exact eligibility boundary. This strengthens the causal plausibility of the race hypothesis while reinforcing that queue position and capacity dominate. CRM tomorrow is therefore a real forward test, not merely a constructed hypothesis.

## Iteration 356 — CRM forward test is scientifically clean but economically tiny

CRM/SPY/META dynamic RWA rows are now in the recurring tape. CRM's current raw reference price is about `$158.94`, circulating supply only about `2,503` units, market cap about `$398k`, `bn_holder=4`, and last cash dividend `$0.44` per share. This is an excellent forward experiment because the exact boundary is known and depth is being recorded, but capacity is intrinsically small. That is the correct superintelligence tradeoff: measure mechanism first, then scale only if repeatable capacity appears.

## Iteration 357 — SPY is the economically meaningful race test; CRM is the clean small control

SPYB is much larger than CRMB: market cap about `$25.6m`, `8,785` Binance holders, last cash amount `$1.888834` versus reference price about `$694.23`, implying a gross dividend pool near `$69.6k` before withholding/fees. CRM's pool is only about `$110` gross. This gives tomorrow's CRM test a control role and the Dec18 SPY test real economic significance. If the post-snapshot race mechanism is repeatable, SPY is the first forward event where capacity may be large enough to matter after costs.

## Iteration 358 — CRM gives a near-exact confirmation of the withholding/conversion formula

External dividend data says CRM paid `$0.44` on both the September and December record dates. The exact September CRMB multiplier increment was `12.295bp`. Using the contemporaneous CRMB price around `$251.3`, `0.44 × 70% / 251.3` predicts `12.255bp`, within about `0.04bp` of the on-chain increment. This strongly validates the rule `net cash dividend after 30% withholding ÷ contemporaneous reference/conversion price`. Because CRM's current bStock reference is much lower (~`$158.94`), the same `$0.44` dividend now predicts a much larger multiplier around `19.38bp` net (versus `27.68bp` gross). This is a rare cross-event quantitative validation of the mechanism rather than a narrative fit.

## Iteration 359 — CRM/SPY cash-dividend multiplier forecasts are now immutable forward predictions

Using the CRM-validated formula `net cash × 70% ÷ reference price`, immutable forecasts are frozen before the events. CRM: gross `27.68bp`, net forecast `19.38bp`, net pool about `$772`. SPY: gross `27.21bp`, net forecast `19.05bp`, net pool about `$48.8k`. Freeze hashes: CRM `4412064c…`, SPY `b4887867…`. These forecasts do not assume a trade; they create exact falsifiable expectations for multiplier activation, price adjustment timing, and race capacity.

## Iteration 360 — SPY September independently validates both the formula and the race mechanism

SPY's official September disclosure reports multiplier `1.001729` after adjustment. The contemporaneous SPYB price was about `$762.5`; using the cash dividend `$1.888834`, `1.888834 × 70% ÷ 762.5` predicts about `17.34bp`, nearly exactly the disclosed `17.29bp`. This is a second independent cross-symbol validation of the 30%-withholding/conversion formula. The same tape shows no pre-midnight trades for several minutes, then the first post-snapshot trade at `00:00:00.586`. SPYB then traded roughly `$26.8k` in the first minute, with seller-taker flow about `$20.6k`. Against the later approximate `760.74` equilibrium, seller-taker stale-price premium was about `$20` in five seconds, `$30` in ten seconds, and `$43` in one minute. This is direct evidence that the race exists and that most edge decays within seconds, although dollar capacity is modest.

## Iteration 361 — Correction to the SPY forward amount forecast

The SPY forward freeze is a trailing-dividend proxy, not a confirmed issuer amount. The `$1.888834` amount is confirmed for September, while the December dividend amount was not yet confirmed in the located public sources. Therefore the frozen SPY `19.05bp` forecast should be treated as low confidence for amount but useful as a scale forecast. CRM's `$0.44` amount is officially confirmed and therefore high confidence. This distinction is now explicit so the system does not confuse a valid mechanism model with a confirmed forward input.

## Iteration 362 — Snapshot-race discovery is now automated rather than hand-built

[PR #32](https://github.com/rexonce/marketzero/pull/32) now includes a public-archive scanner that downloads spot aggTrades around any corporate-action snapshot, computes pre/post reference prices, first post-snapshot delay, seller-taker flow, stale-price premium dollars, and fixed offset windows. Its first independent replication matches the manual SPY result almost exactly: adjustment about `-23.1bp`, first post-snapshot delay `586ms`, seller-taker premium `$19.6` in five seconds and `$43.0` in one minute. CRM reproduces the contrasting small/noisy control with no measurable stale seller premium. This turns a one-off insight into a repeatable corporate-action scanning machine.

## Iteration 363 — Cross-sectional scan finds a strong SOXS race and clean negative controls

Automated archive scanning now shows a strong repeated pattern rather than a one-off SPY artifact. At the September SOXS snapshot, the first post-snapshot trade occurred after only `161ms`; the one-hour adjusted price was about `-255bp`, and seller-taker stale premium was about `$22` in one second, `$109` in five seconds, and `$204` in one minute. MUU's much smaller distribution showed no measurable stale seller premium, consistent with the effect scaling with dividend size. TQQQ/SQQQ had too little archive coverage for a valid equilibrium estimate, which the scanner correctly marks as insufficient rather than inventing a result. This is exactly the desired falsification-first discovery loop: positive cases, negative controls, and coverage failures are separated explicitly.

## Iteration 364 — The recent iShares batch confirms large-distribution races are real, not archive artifacts

External issuer evidence confirms EWY, EWT, and ARTY had unusually large December distributions: EWY `$16.081677` per share (income plus short-term capital gains), EWT `$7.451998`, and ARTY `$7.477190`. Exact on-chain multipliers were also large: EWY `+10.19%`, EWT `+8.69%`, ARTY `+14.37%`. The archive scanner therefore is not hallucinating the large price transitions. It finds first post-snapshot delays of `799ms`, `2.98s`, and `215ms`; EWY seller-taker stale premium was about `$582` in five seconds and `$1,697` in one minute, while ARTY was about `$129` in one minute. This is the strongest structural race evidence so far. It is still not yet executable alpha proof because trade tape does not identify seller eligibility, queue position, hedge cost, or whether Binance internally credited UI-adjusted saleable quantities immediately; the forward CRM/SPY tests are needed for that. But the cross-sectional mechanism is now strong: larger distributions create larger measurable races.

## Iteration 365 — Tax research upgrades the multiplier model: capital-gain components are generally withholding-exempt

IRS Publication 515 and Rev. Rul. 2005-31 confirm that qualifying RIC short-term capital-gain dividends paid to nonresident aliens are generally exempt from U.S. withholding; tax counsel summaries likewise treat RIC long-term capital-gain distributions as outside ordinary dividend withholding. Therefore the correct structural tax model is not `70% × total distribution`. It is closer to `ordinary income × 70% + short-term capital gains + long-term capital gains`, before fees and conversion execution. This strengthens the no-withholding prior for MUU because its distribution was explicitly classified as short-term capital gain. It also explains why EWY/ARTY multipliers can be very large: most of their distributions were capital gains, not ordinary income.

## Iteration 366 — Income-only withholding fits the large iShares multipliers closely

Applying `net = income × 70% + STCG + LTCG` gives implied conversion prices very close to observed market references: EWY implied `$140.21` versus pre-window bStock VWAP `$139.88`; EWT implied `$80.03` versus a potentially stale `$81.63` last pre-trade; ARTY implied `$51.82` versus post equilibrium `$51.22`. Simple total-distribution withholding would be materially wrong. The remaining differences are plausibly execution/conversion-price and stale-liquidity effects. This is now a mechanistic model with tax components, conversion price, and timing—not just a regression. For MUU, whose distribution is short-term capital gain, the model strongly favors the no-withholding branch.

## Iteration 367 — CRM/SPY are now true forward paper experiments, not just post-event scans

The system now captures CRMUSDT and SPYUSDT futures mark/book/depth streams alongside CRMB/SPYB spot depth. Immutable pre-snapshot entry freezes are scheduled at `2026-12-16T22:55Z` for CRM and `2026-12-17T22:55Z` for SPY. The freezes must use visible executable quotes or fail closed; they may not invent hedge execution from mark prices. This closes the main methodological gap in the race test: entry, hedge, quantity, cost, and exits will be fixed before the snapshot rather than reconstructed afterward.

## Iteration 368 — Market-microstructure literature says the race edge should be real but capacity-constrained

Two external research results tightly constrain interpretation. Ex-dividend limit-order-book research finds order placement becomes more aggressive before eligibility deadlines, spreads fall cum-day then rise ex-day, and depth concentrates near the deadline; this supports the eligibility-race mechanism. Separately, QJE latency-arbitrage research shows canonical equity races last microseconds, are concentrated among a few fastest firms, and individually have small stakes despite large aggregate cost. The bStock race is unusual because observed post-snapshot delays are hundreds of milliseconds to seconds, but the same economic logic implies queue position and speed—not directional prediction—will dominate PnL. Therefore the correct forward metric is executable capacity after queue/slippage, not just seller premium in the tape.

## Iteration 369 — Futures tape reveals the cross-market latency structure of the large iShares race

Public futures aggTrade archives show EWYUSDT, EWTUSDT, and ARTYUSDT reacted almost immediately at the 2026-12-15 `01:00Z` boundary: EWY futures traded within `4ms` and fell from about `$139.78` pre-snapshot to `$128.79` VWAP in the first minute; ARTY fell from about `$59.96` to `$54.82`; EWT fell from about `$80.69` to `$75.97`. The corresponding bStock spot books lagged: EWYB still printed near `$139.17` at `799ms`, EWTB near `$81.72` for more than twenty seconds, and ARTYB near `$59.23` at `215ms`. This is direct evidence that futures/underlying reference prices lead stale tokenized spot books around activation. It also clarifies tonight's MUU experiment: because MUU activation is delayed seven days after eligibility snapshot, it is a cleaner test of the activation race itself rather than a combined snapshot+activation event.

## Iteration 370 — MUU activation-race measurements are frozen before the event

An immutable activation-race hypothesis freeze (`b0386ac110139143eeeffff05d66800bab77c8d842d0af836141f3d3dc8a396d`) now fixes tonight's measurements before `01:00Z`: first spot/futures reaction delay, spot-perp basis path, aggressive buyer/seller notional, depth capacity, seller premium versus both later equilibrium and multiplier-implied fair price, and whether operator entitlement adjustment occurs before or after activation. The corresponding wealth-neutral spot-price adjustment is `-345bp` without dilution or `-256bp` with global dilution under no withholding; this prevents post-hoc confusion between the multiplier increase and the smaller expected inverse price adjustment.

## Iteration 371 — Spot race capture upgraded from one-second REST polling to websocket event tape

A new research-only recorder on [PR #32](https://github.com/rexonce/marketzero/pull/32) now captures bStock spot `aggTrade`, `bookTicker`, and `depth5@100ms` websocket streams for MUU, CRM, SPY, and the leveraged-distribution candidates. Initial live validation shows trades arriving with median local lag around `50ms`, versus the prior one-second REST depth loop that also consumed roughly `204%` CPU. This is a major measurement upgrade for tonight's MUU activation race and the CRM/SPY forward tests: the system can now sequence trades, top-of-book changes, and partial-depth updates at event time rather than inferring them from sparse snapshots.

## Iteration 372 — Full December batch scan separates strong, weak, and no-coverage races

The corrected scanner processed the whole December bStock batch. Latest first-minute seller-taker stale-premium estimates: EWY `$1,697`, ARTY `$129`, EWJ `$24`, META `$3.66`, SOXX `$2.89`, EWZ `$1.12`, EWZS `$0.05`, EWT `$0` because early prints were buyer-taker rather than seller-taker; IWM/IGV remain insufficient-coverage rather than negative evidence. This heterogeneity is scientifically valuable: the mechanism is real but not uniform. Size of distribution, liquidity, pre-existing bids, and whether aggressive sellers reach the book first all matter. The scanner now also treats unavailable current-day archives as explicit warnings instead of scan failure.

## Iteration 373 — Measured futures lead time is seconds, not microseconds, in large bStock adjustments

A rough archive lead-lag estimate using time to 50% of the one-hour adjustment shows EWY futures reached halfway in about `1.31s` while EWYB spot took about `10.73s` (`~9.4s` lead); ARTY futures reached halfway in about `1.46s` while ARTYB spot took about `27.71s` (`~26.3s` lead). This is very different from canonical equity latency races measured in microseconds: tokenized bStock books can remain materially stale for seconds because liquidity and reference-price propagation are weaker. That raises economic capacity but does not remove queue/adverse-selection risk. The result also validates using futures depth/trade as the causal leading reference in forward paper tests.

## Iteration 374 — Forward race analyzer now consumes websocket tapes directly

The snapshot-race analyzer on [PR #32](https://github.com/rexonce/marketzero/pull/32) now accepts websocket `bookTicker`, partial-depth, and raw aggTrade rows in addition to the older REST tape. It can therefore measure tonight's activation using the high-frequency stream rather than sparse one-second polling. This closes the measurement pipeline end-to-end: immutable hypothesis → websocket capture → fixed-offset analysis → forward verdict.

## Iteration 375 — Pre-activation market state is informative but not yet a win

At `2026-12-16T13:41Z`, the frozen MUU shadow had not been validated, but the causal market state had moved in the predicted direction: entry spot/perp mid basis was about `-21.4bp` at the immutable freeze, while the live synchronized basis was approximately `0bp` with both spot and perp near `$14.335`. Because the shadow is long spot and short perp, this relative move is favorable; however the dominant test remains the exact activation multiplier, entitlement/operator treatment, and post-event exit cost. Absolute price movement alone is irrelevant because the hedge offsets it.

## Iteration 376 — CRM capacity already fails the pre-registered $1000 entry size

A new causal freezer on [PR #32](https://github.com/rexonce/marketzero/pull/32) now builds immutable race-paper entries from visible spot/perp depth or fails closed. Live validation at `2026-12-16T13:45Z` correctly failed CRM closed: visible CRMB ask depth within the top five websocket levels was only about `$450`, so the pre-registered `$1000` spot leg could not even be formed without unknown deeper-book/queue risk. This is an important capacity result before the event rather than a post-hoc excuse. CRM can still be a mechanism observation, but unless depth improves it cannot be a valid `$1000` execution test. SPY is the economically meaningful forward test.

## Iteration 377 — SPY passes the initial executable-depth gate with very small visible entry cost

The same causal freezer validation for SPY successfully formed a `$1000` research-only shadow entry: SPYB spot buy VWAP `$693.17`, SPYUSDT short VWAP `$693.55`, visible cost only about `0.07bp` per leg versus mid, and spot/perp mid basis about `-5.62bp`. This is not a frozen trading decision because the official pre-snapshot freeze is scheduled at `2026-12-17T22:55Z`; it is a tooling validation. The key contrast is sharp: SPY has enough visible depth for the pre-registered size, while CRM currently fails closed.

## Iteration 378 — Important correction: pre-event basis near zero is not by itself evidence of mispricing

Historical pre-event basis checks for the large iShares events show only small spot/perp deviations despite large multipliers: EWY roughly `+10bp` in the final minute, ARTY roughly `+52bp`, versus multipliers above `1000bp`. This does **not** mean the market forgot the dividend. In an ordinary eligible-holder event, the multiplier compensates for the ex-distribution price drop; it is not automatically incremental wealth. The exploitable component is only (a) stale-price race/latency, (b) incorrect eligibility or cohort treatment, or (c) delayed activation applying a global multiplier to economically ineligible holders. MUU is important precisely because it tests (c); CRM/SPY primarily test (a). This distinction prevents the loop from overclaiming ordinary dividend compensation as alpha.

## Iteration 379 — Futures-reference race quantification shows large but directionally asymmetric latency

The archive scanner on [PR #32](https://github.com/rexonce/marketzero/pull/32) now downloads futures reference tapes and measures 10/50/90% adjustment times for both markets. For the large `2026-12-15T01:00Z` iShares events, futures reached 50% adjustment in about `1.1–1.5s`, while bStock spot took `10.7s` for EWYB, `69.0s` for EWTB, and `27.7s` for ARTYB. This confirms a real cross-market latency seam. But the race is directional: EWTB had zero seller-taker stale premium in the first minute despite slow adjustment, meaning resting bids likely vanished and high-priced prints were buyer-initiated. EWYB (`$1,697`) and ARTYB (`$129`) did have seller-taker premium. The executable question is therefore not just “is spot slow?” but “did stale bids remain long enough to be hit?” This distinction is now central to forward CRM/SPY evaluation.

## Iteration 380 — Forward race evaluation now has a pre-registered execution accounting machine

[PR #32](https://github.com/rexonce/marketzero/pull/32) now includes a forward evaluator for frozen race entries. For each fixed exit arm (`+1` through `+120s`), it requires contemporaneous spot and perpetual depth, sells/buys back only visible quantity, fails closed when depth is incomplete, subtracts the pre-registered round-trip fee schedule, and reports zero-credit versus full-credit accounting separately. This closes the main loophole where a favorable race outcome could be confused with ordinary dividend compensation or where missing depth could be interpreted optimistically.

## Iteration 381 — External market-infrastructure research validates the exact seam taxonomy

External research now directly supports the system’s structural model. SIFMA/PwC’s security-token corporate-action analysis says that when a broker-dealer holds many customers in one wallet/omnibus structure, distributions delivered to that wallet must be reallocated across customer accounts, with processes needed for owners of record who transferred before payable date. That is exactly the custody/entitlement layer the MUU experiment tests. The IMF’s 2026 tokenized-FMI paper adds two key constraints: legal certainty, governance and discretion remain institutional rather than purely on-chain, and true atomicity weakens across multiple ledgers or off-chain trading. This gives a general research rule: tokenized-security inefficiencies should appear where (1) legal record ownership, (2) omnibus customer entitlement, (3) mechanical token state, and (4) venue trading state are updated non-atomically. The bStock snapshot race and delayed activation seam are empirical instances of that framework, not isolated curiosities.

## Iteration 382 — Basis correction falsifies most naive raw race premiums, but confirms a sparse strong subset

The scanner on [PR #32](https://github.com/rexonce/marketzero/pull/32) now computes seller excess against the contemporaneous futures reference rather than only against a later spot equilibrium. This is a major falsification step: SOXS September’s apparent `$204` first-minute seller premium collapses to only about `$3.77` after basis correction; TSM’s apparent `$640` premium becomes negative; NVDA/GOOGL/GS/QCOM/META are also zero or negative. SKHY retains only about `$116` on huge volume (~`2bp`), below costs. The strong positive subset is sparse but real: EWY retains about `$725` in the first minute (~`415bp` of seller notional), ARTY about `$47` (~`304bp`), and EWJ about `$35` (~`31bp`). This is exactly the kind of cross-sectional discrimination needed: the race exists, but only in certain large/heterogeneous corporate-action transitions, not as a universal dividend-capture rule.

## Iteration 383 — Official futures dividend methodology explains the leveraged anomaly and changes CRM/SPY accounting

Binance’s official equity-perp dividend methodology says regular equity perps use a one-time special funding settlement in which shorts pay longs to neutralize the ex-dividend price gap. Therefore, for CRM/SPY, a hedged long-bStock/short-perp position must not count spot dividend credit without also counting the short’s dividend funding cost; ordinary dividend compensation is not alpha, and withholding can even make the hedged carry negative. Crucially, the same official methodology says leveraged ETFs are excluded from that special dividend funding process. This creates a real structural asymmetry for leveraged bStocks: the short perp has no special dividend funding adjustment while the bStock can receive a multiplier adjustment. That is the strongest documented mechanism behind the leveraged-distribution anomaly, and it is fundamentally different from the ordinary CRM/SPY race tests.

## Iteration 384 — Pre-event leveraged basis strengthens the asymmetric-credit hypothesis

September pre-event basis reconstruction shows leveraged bStocks were generally not bid up to their forecast dividend credit before the snapshot: final-minute basis was about `-11bp` for SOXS, `-8bp` for MUU, `-11bp` for SOXL, and `-6bp` for TQQQ, while SQQQ coverage was sparse. If leveraged perps truly have no special dividend funding while bStocks receive multiplier credit, an efficient market should pressure the pre-event spot/perp basis positive toward the expected credit. It did not. This separates three distinct mechanisms now under forward test: (1) leveraged asymmetric distribution credit, (2) snapshot latency race, and (3) delayed activation/cohort-eligibility seams. They are related but must not be conflated.

## Iteration 385 — Live leveraged basis is still near zero or negative one week before the first forward batch

Live websocket depth at `2026-12-16T14Z` shows no evidence that the forecast leveraged distribution credits are already capitalized into spot/perp basis: SQQQ `-5bp`, SOXL `0bp`, MUU `-3bp`, TMF `-5bp`, KORU `-14bp`, MVLL `-12bp`, SKUU `-20bp`, with only SOXS `+4bp` and SKDD `+4bp` mildly positive. Against frozen net credit forecasts of roughly `111bp` for SQQQ, `72bp` for SOXS/TMF/SKDD, and `177bp` for MVLL, this is a strong forward setup. It is not yet proof of alpha: amounts may fail, depth may be too thin, operator/custody adjustments may intervene, and adverse selection may dominate. But the market currently is not obviously pricing the documented asymmetric-credit mechanism.

## Iteration 386 — Institutional tokenization research validates both the seam theory and the monitoring architecture

The December 2025 SEC/DTC tokenization no-action record is directly relevant. DTC’s design makes LedgerScan’s near-real-time blockchain scan the official record of tokenized entitlements, keeps registered ownership at Cede & Co., prevents double-spend through a Digital Omnibus Account, requires distribution control/transaction reversibility, and explicitly says de-tokenization or force conversion may be necessary to receive a distribution or replacement security. This confirms three core system hypotheses: (1) chain state can be economically authoritative only when the legal architecture says so; (2) corporate actions remain an operational boundary where token state and legal entitlement can diverge; and (3) transfer gates, force conversion, and administrator controls are first-class alpha-risk variables, not implementation details. The academic literature adds a cost warning: broad ex-dividend anomalies exist statistically, but round-trip frictions normally make them non-exploitable. Therefore the correct target is not ordinary dividend capture; it is the narrower non-atomic synchronization seam that bStock snapshot/activation races expose.

## Iteration 387 — Broad cross-sectional scan falsifies ordinary-dividend race premiums

The automated extractor found 41 exact snapshot events from Binance surveillance; 39 are historical. Spot-only scans show many large raw seller premiums, but selective futures-reference correction falsifies nearly all ordinary-equity examples: DELL `+$220 raw` becomes `-$50` corrected, AMAT `+$75` becomes `-$18`, NVDA `+$148` becomes `-$15`, TSM `+$640` becomes `-$161`, while GOOGL/META/MSFT/GS are near zero or negative. Only tiny WEN/WDC remain positive (~$3 in the first minute), far below cost and capacity significance. This sharply narrows the mechanism: ordinary small dividends do not create exploitable stale-price races once contemporaneous futures movement is removed. The surviving economically meaningful subset is large ETF distributions (EWY/ARTY/EWJ) and the structurally distinct leveraged-ETF asymmetric-credit channel. This is exactly the kind of broad falsification the loop needs before event-week capital allocation.

## Iteration 388 — Expected leveraged-credit pools are economically meaningful but unevenly distributed

Joining the live Binance RWA public API with frozen ensemble forecasts gives the first capacity-aware event map. Approximate net 70% credit pools are: SOXL `$87k` on `$46m` token market cap, KORU `$53k` on `$8.4m`, INTW `$34k` on `$3.1m`, MVLL `$19k` on `$1.1m`, SOXS `$16k` on `$2.2m`, MUU `$16k` on `$2.8m`, SQQQ `$14k` on `$1.2m`, and TQQQ `$26k` on `$16m` despite a low bp yield. TMF/SKDD/SKUU pools are only about `$1–3k`, making them mechanism tests rather than capacity candidates. This is materially better evidence than yield alone: the highest bp forecasts are not necessarily the best dollar opportunities, and some candidates have almost zero observed token volume. The forward policy must therefore rank by expected dollar credit, executable depth, and adverse selection jointly rather than forecast bp alone.

## Iteration 389 — Audited GraniteShares statements falsify the collateral-income-only model for INTW/MVLL

The official GraniteShares annual report for the fiscal year ended `2026-06-30` is a major negative control: INTW had net investment **loss** `-$563,881`, realized loss `-$57.77m`, and no shareholder distributions; MVLL had net investment **loss** `-$503,182`, realized loss `-$157.53m`, and no shareholder distributions. This directly falsifies using cash/T-bill collateral yield minus expenses as a central distributable-income estimate for these single-stock leveraged ETFs. The frozen ensemble correctly labels them `very_low`, but even the discounted positive values are structurally misleading because realized gains/losses and swap financing dominate taxable distributions. They may still distribute if post-June realized gains are large, but the current structural model does not measure that mechanism. Policy implication before issuer amounts: INTW/MVLL/SKDD/SKUU must not be treated as validated positive-credit candidates from collateral yield alone; they require an audited-tax-adjusted model or a point-in-time issuer amount.

## Iteration 390 — Granite negative control is now causally applied to forward decisions

A new immutable audited-tax override layer is frozen before issuer amounts: INTW and MVLL central ensemble forecasts for `2026-12-29` are now zero for decision-making, explicitly as a fail-closed model-validity control rather than a prediction that the issuer will announce zero. The evidence rows preserve audited net investment losses, realized losses, zero fiscal-year distributions, source document, and the caveat that post-June realized gains remain unmeasured. The forward policy also recognizes `negative_control` as zero-weight evidence. This prevents the collateral-income-only model from allocating research capital to a mechanism it does not measure. Implementation is on [PR #25](https://github.com/rexonce/marketzero/pull/25).

## Iteration 391 — The bStock legal architecture explicitly makes the seam an operational reconciliation risk

The approved ADGM prospectus and conversion terms sharpen tonight’s MUU test. Binance NCCL’s off-chain **CSD Master Ledger** is the definitive title record even for certificates held on-chain; the chain is reconciled intraday against it, with blacklisting/freezing/pausing available. Conversion is closed-loop and 1:1, conversion orders can be rejected or cancelled for any reason, and mint/burn/recording can be suspended. The prospectus says dividend benefit is delivered solely through the multiplier and generally uses net amounts after 30% withholding, while also saying proportional adjustment maintains each holder’s economic entitlement. That is structurally inconsistent for post-record certificates if a global multiplier is applied without cohort adjustment — exactly the trilemma already identified. Therefore tonight is not merely a tax test: it is a direct observation of how the operator resolves a documented reconciliation/entitlement inconsistency. The legal documents also explain why external-venue transfer gates matter: certificates delivered out can be frozen at non-compliant addresses and Delivery-in is conditional.

## Iteration 392 — Issuer-history yields validate the carry hypothesis unevenly, and confirm it is not a single stable factor

Official Direxion distribution history plus contemporaneous Nasdaq closes show large cross-sectional dispersion. TMF income distributions are relatively persistent: recent quarterly gross yields roughly `62–120bp` (median about `102bp`). SQQQ is also economically meaningful but volatile: recent gross yields roughly `81–224bp` (September 2026 about `140bp`, close to the frozen `159bp` ensemble). TQQQ is much smaller and variable (`10–29bp`; September about `19bp`). MUU/KORU are dominated by large, unstable realized-gain/tax events rather than repeatable collateral income: MUU historical income yields range from tens of bp to several hundred bp, and a 2025 capital-gain event exceeded `80%` of then-price. This supports the leveraged-distribution mechanism but rejects any naive constant-yield model. The strongest repeatable income cases appear to be inverse/bond-collateral funds (SQQQ/TMF); single-stock leveraged funds are event-driven tails requiring issuer amounts and tax classification. A separate operational invariant also emerged: ordinary Micron `MUUSDT` (6 characters) and leveraged MUU `MUUUSDT` (7 characters) coexist, so exact symbol identity is mandatory; current capture includes both and the leveraged decision loader uses the exact 7-character contract.

## Iteration 393 — Exact iShares multipliers reverse-engineer the tax character of the conversion process

The December iShares events provide the strongest evidence yet that the multiplier process is not a blanket 70% haircut. Using final issuer components and the prior US close, the observed multiplier increments match a tax-character-aware formula closely for EWY/EWT: ordinary income appears reduced by roughly 30%, while short/long capital-gain components appear mostly exempt. EWY observed `1019bp` versus about `1024bp` predicted by that tax-aware formula; EWT observed `869bp` versus about `863bp`. ARTY is different: the same pre-close denominator predicts only `1283bp` versus observed `1437bp`, implying that the operator used a lower post-ex/reinvestment price rather than the prior close. This is a major mechanism discovery: conversion price selection is part of the edge, not a detail. It also raises tonight’s MUU prior toward the no/low-withholding branch because MUU is explicitly a short-term capital-gain distribution, but does not prove it — operational withholding can differ by fund, custodian classification, and whether the denominator is pre-ex or post-ex. The exact discriminant must therefore jointly use multiplier increment, activation supply, and reference-price evidence.

## Iteration 394 — Academic dividend-token design literature validates the seam as a market-design flaw, not a one-off bug

A direct research precedent (Zhitomirskiy, Schmid and Walther, *Digital Finance* 2023) designs dividend-bearing tokens specifically to avoid the compensation-payment discontinuity created when the entire dividend accrues to the holder at one payout/snapshot time. Their alternative distributes entitlement by holding time precisely because conventional ownership-at-payment designs produce increasing pre-dividend prices and a sharp post-payout adjustment. bStock uses the opposite architecture: legal entitlement remains snapshot/custody based, while the on-chain multiplier is a global mechanical state update. The seam we are forward-testing is therefore a predictable consequence of market design: non-atomic synchronization between legal entitlement, custody allocation, token state and secondary-market price. This strengthens the research hypothesis but not yet the trading claim — profitability still depends on queue position, operator reconciliation, conversion gates, withdrawal/monetization access, and whether the operator discriminates cohorts off-chain.

## Iteration 395 — MUU operator reconciliation is real, recurring, and large enough to dominate dilution forecasts

Binplorer's complete token history closes the missing-burn gap in direct chain scans. Since the Dec10 record snapshot, MUU shows `321,797` raw units minted and `274,829` burned. Crucially, burns recur through the same redemption wallet around `23:26–23:28 UTC`: `14,994` on Dec10, `11,193+478` on Dec12, `126` on Dec13, `169,166` on Dec14, and `78,873` on Dec15. This is not random user behavior; it is operational inventory reconciliation. It means any supply-dilution forecast made before the nightly burn is unstable by design. The huge Dec14 burn removed most of the post-record inventory inflation, and the Dec15 burn again reduced supply from about `262k` to `183k`. Therefore tonight's discriminant must use post-burn activation supply, not current supply. It also shifts the structural prior: the operator is actively managing the trilemma rather than passively allowing naive post-record multiplier exploitation. The seam is still testable, but the most likely branch is now stronger operator intervention/cohort control, not a simple mechanical windfall.

## Iteration 396 — Ownership decomposition shows the MUU inflation is operator inventory, not a public exploit crowd

Net transfer decomposition since the Dec10 record is even more important than the burn discovery itself. Almost all minted MUU flows into the main operational hot wallet, and almost all burns come out of the same wallet through the redemption wallet. External/user-address net changes are tiny (mostly single units or less; one operational/custody address moved `477`). Thus the post-record supply inflation is not evidence of a public exploit crowd. It is inventory creation and reconciliation inside the operator/custody complex. Consequently, total raw supply is the wrong discriminant by itself. The correct entitlement question is cohort allocation inside the CSD/off-chain ledger: internal Binance users are not directly represented by distinct chain balances, so the operator can mechanically apply a global multiplier on-chain while still adjusting customer entitlement off-chain. The only holders who mechanically must receive the chain-level multiplier are true external self-custody holders — but that float is tiny and transfer gates are closed. This is a major refinement of the seam model: chain state proves what is mechanically possible, while monetizable edge depends on the reconciliation layer we cannot directly observe.

## Iteration397 — Reconciliation is a generalized operator control plane, not a MUU accident
The reusable reconciliation scanner now generalizes the MUU discovery across tokens. CRM also shows repeated nighttime redemption/burn batches tightly clustered around `23:25 UTC` (for example `87.59` raw on Dec14 and `113.48` raw on Dec15), while SPY paging is too dense for a complete half-month free-indexer scan and must not be interpreted as evidence of absence. This converts a one-off observation into infrastructure: mint/burn reconciliation is a recurring operator control plane that must be modeled before treating any mechanical token credit as monetizable alpha.

## Iteration398 — Legal discretion is part of the alpha equation
Official conversion terms confirm conversion is a closed-loop, principal-to-principal service and orders can be rejected or processing suspended. Therefore the correct executable-state model is not `credit exists => alpha exists`; it is `credit exists AND transfer/custody/conversion/sale gates are open AND depth/cost clear the hurdle`. This formalizes why MUU's mechanical seam can be real yet still non-monetizable: external transfer gates are closed and inventory is operationally reconciled before activation.

## Iteration399 — Corrected reconciliation reconstruction is exact, validating the scanner and the review loop
The page-boundary bug found in review was economically material, not cosmetic. After fixing inclusive same-second pagination, reconstructed post-record MUU net supply is `56,030.86549364019` raw units; adding the exact record supply `138,440.47121687` predicts `194,471.3367105102`, matching live chain totalSupply `194,471.33671051` exactly to displayed precision. This is a strong infrastructure validation: the free indexer, scanner, contract units, and supply checkpoints now reconcile exactly. It also demonstrates why the closed loop matters — a small implementation bug initially understated mints and would have contaminated activation-supply forecasts. Corrected totals since record are `330,859.89` minted and `274,829.03` burned.

## Iteration400 — Tonight's burn now has a frozen quantitative discriminant
Using exact archive balances at the record block, MUU's record-time decomposition is now known: hot wallet `73,325.38`, cold28 `49,856`, deposit wallet `8,570.41`, custody proxy `3,360.29`, Binance138 `1,575.15`, unlabeled `1,753.24`. Current supply is `194,471.34`, so the exact post-record net inflation is `56,030.87` raw units. A pre-event immutable freeze (`a305b5bc…`) defines tonight's test: if the operator is actively closing the seam, the recurring `23:26–23:28 UTC` burn should be large relative to that `56,030.87` proxy and pre-activation supply should converge toward record supply; if the process is passive/mechanical, little burn should occur and post-record inventory remains exposed to the global multiplier. Intermediate outcomes imply partial reconciliation or cohort allocation. This is a sharper forward test than a binary multiplier prediction because it observes the operator's control plane before the state transition.

## Iteration401 — External tax research supports the no-withholding MUU branch, but with a designation caveat
IRS Publication 515 and tax-practice references indicate that properly designated **short-term capital gain dividends** paid by a RIC to foreign investors can be exempt from chapter-3 withholding when valid W-8 documentation applies; this treatment was made permanent under the PATH Act. This supports the no/low-withholding branch for MUU because the issuer explicitly classified the distribution as short-term capital gain. The caveat is operational: the exemption depends on proper RIC designation/reporting and custodian implementation, so tonight's multiplier still needs to distinguish clean gross credit from a conservatively withheld credit. This is exactly the kind of legal-mechanical uncertainty the forward experiment can resolve without assuming the answer.

## Iteration402 — Structural income model is directionally biased, so the forward ensemble is corrected pre-decision
N-PORT evidence shows why the collateral-only structural model is biased: inverse funds can receive financing on short swap exposure, while long leveraged funds pay financing on long swap exposure. The raw filings also reveal a measurement hazard: ProShares reports financing spreads around `0.8–1.35` while Direxion reports values around `8–10`, implying inconsistent percent-vs-basis-point conventions across filers; therefore those legs are useful diagnostics but unsafe as a uniform central model. Empirically, structural v1 overestimated low-yield long equity funds (SOXL/MUU) and underestimated inverse funds. Before any Dec23/29 decision, ensemble v2 was frozen with 75% weight on realized trailing distributions and 25% on structural evidence where both exist. Consequences: MUU net70 falls from `55.7bp` to `41.7bp`, SOXL from `18.9bp` to `11.8bp`; high-quality inverse/bond candidates remain strong (SQQQ `110.0bp`, SOXS `76.2bp`, TMF `72.0bp`, KORU `64.8bp`). This is a controlled pre-decision model update, not ex-post tuning.

## Iteration403 — Official API docs reveal a much larger seam surface: tokenization is the default settlement path
Binance's official Stocks Trading API documentation shows that equity orders have a `tokenize` parameter defaulting to **true** on tokenization-enabled symbols, and mint/redeem conversion is asynchronous with explicit `P/S/F` statuses. This materially enlarges the MUU seam surface: post-record buyers do not need a separate manual conversion step; ordinary equity purchases can automatically mint tokenized assets. It also explains why post-record minting can reflect real customer order flow even when chain balances remain inside omnibus operational wallets. But the same documentation weakens the naive exploit thesis: minting is asynchronous and operator-controlled, so a submitted conversion/order is not a completed entitlement state transition. If the operator batches or delays minting across activation, legal entitlement and chain-state timing can diverge. The correct model is now a queueing/cohort state machine, not a simple instant conversion oracle. This is a major structural insight for future scanners: snapshot seams must track asynchronous mint/redeem queues as first-class state.

## Iteration404 — Tonight's reconciliation test is now executable infrastructure, not manual interpretation
A new artifact analyzer on [PR #25](https://github.com/rexonce/marketzero/pull/25) evaluates the frozen MUU burn forecast directly from live transfer-watch burns and pinned supply-breakdown snapshots. It computes burn total, burn ratio versus the frozen `56,030.87` raw-unit proxy, pre/post-burn supply, pre-activation supply ratio versus record supply, and final post-record inflation. This removes ex-post narrative freedom: tonight's evidence will be reduced to pre-defined continuous measurements before any multiplier interpretation.

## Iteration405 — Industry research confirms the seam is a generic dual-record reconciliation problem
A 2026 DTCC-participant readiness whitepaper describes tokenized securities as "two records, one position": traditional book-entry entitlements update through batch processes while tokenized entitlements update near real time, with possible divergence through ordinary market events and even operator root-wallet corrections. An SEC examiner-oriented reconciliation pack independently recommends pre-event snapshots, event execution logs, post-event snapshots, holder-level verification, and omnibus sub-allocation reconciliation. This is direct external validation of the loop's core model. It also cuts both ways for alpha: the seam is real and structural, but sophisticated operators explicitly reconcile it. Therefore expected edge should concentrate in timing/latency and incomplete automation, not in naive assumptions that legal entitlement errors persist.

## Iteration406 — MUU forward evidence now sharply favors operator warehousing over public exploitation
Six hours before activation, MUU raw supply has risen further to `199,047.085`, but the ownership decomposition is even more decisive: the main operational hot wallet alone holds `134,410.878` raw units, cold/storage custody holds `49,856`, and unlabeled external float remains only about `1,721` raw units. Binance's public RWA API reports just `38` bStock holders. Thus the post-record minting wave is still overwhelmingly inside operator/custody inventory, not a broad public race. Meanwhile executable spot/perp basis remains near zero (`MUUB` about `14.68/14.69` versus perp about `14.67/14.68`) even though the frozen paper experiment's possible credit range is roughly `186–358bp`. The market therefore is not capitalizing a public windfall. This is exactly the forward signature predicted by the dual-record model: either the operator will reconcile/adjust entitlements, or the seam is inaccessible to ordinary users despite being mechanically visible on-chain.

## Iteration407 — Futures correction falsifies the leveraged September raw race premium
The September leveraged scan illustrates why raw stale-price premiums cannot be trusted. SOXSB initially appeared to have a huge seller-race premium (~`218bp` over 120 seconds), but after contemporaneous futures-reference correction the economically meaningful excess is only about `3.6–6.5bp`, far below the frozen `28bp` round-trip fee hurdle. In contrast, large-distribution iShares events retained hundreds of bp of corrected premium. This separates the channels cleanly: leveraged-ETF profitability must come primarily from asymmetric distribution credit/basis mispricing, not from a few-second snapshot race; ordinary snapshot races are only viable in unusually large distributions. This prevents a false positive and focuses tonight/event-week evaluation on credit realization, basis, depth, and operator reconciliation rather than headline raw race premiums.

## Iteration408 — MUU evaluation is now pre-registered executable infrastructure
Before activation, an immutable evaluation policy (`27439e65…`) fixed six exit arms at `+1m/+5m/+30m/+2h/+6h/+24h`, banned best-exit selection, and required causal spot/perp depth plus point-in-time multiplier evidence. A new evaluator on [PR #25](https://github.com/rexonce/marketzero/pull/25) implements the treatment/control experiment mechanically: control sells only the original internal quantity (officially ineligible post-record), while treatment sells raw units scaled by the exact observed multiplier. It embeds entry/exit visible-depth impact, the frozen `28bp` round-trip fee model, and causal funding observations. This is a major closed-loop upgrade: tonight's result will be a pre-registered measurement of the mechanical seam, not an ex-post narrative. The treatment still is not proof of customer entitlement or withdrawal monetization; that distinction remains explicit.

## Iteration409 — Capacity-aware cost curve narrows the leveraged candidates before decisions
A live visible-depth sweep during regular trading shows one-way combined spot+perp impact for a `$1k` leg is roughly: SOXS `5.1bp`, TQQQ `3.5bp`, SOXL `4.5bp`, SQQQ `8.7bp`, TMF `8.3bp`, KORU `9.7bp`, MUU `6.9bp`. Because impact is paid on both entry and exit, the fixed `28bp` fee model implies round-trip hurdles of roughly `38bp` for SOXS, `45bp` for SQQQ/TMF, `47bp` for KORU, and `42bp` for MUU. Against frozen net70 forecasts, SQQQ (`~110bp`), SOXS (`~76bp`), TMF (`~72bp`) and KORU (`~65bp`) remain plausible research candidates; MUU/SOXL/TQQQ ordinary income do not clear their hurdles. Visible books within about `10bp` support roughly `$25k` pair notional for SQQQ/SOXS but only about `$5–7k` for MUU/TMF. Even if forward validation succeeds, expected dollar capture per event is hundreds of dollars, not unconstrained scale. The path to stronger intelligence is therefore a portfolio of many validated structural seams plus execution/capacity prediction, not one oversized trade.

## Iteration410 — External literature supports both the anomaly and the skepticism
Classic ex-dividend microstructure research is directly aligned with the loop's current conclusion: statistically significant ex-day returns often exist, but round-trip transaction costs are usually larger, so ordinary dividend capture is not economically exploitable. Koski's microstructure analysis similarly finds that tax-neutral short-term traders cannot profit at observed bid/ask prices. A 1993 hedged dividend-capture study did find positive returns after costs, but that evidence is old and does not transfer automatically to tokenized 24/7 markets. For leveraged ETFs, new research on synthetic leverage shows financing costs are large and time-varying (average excess financing cost around `6.2%` annualized in single-stock leveraged ETFs), validating the need for filing-level structural models rather than a simple collateral-yield story. The research takeaway is disciplined: the edge cannot be generic dividend capture; it must come from a documented synchronization asymmetry that incumbent arbitrageurs cannot or do not trade at capacity.

## Iteration411 — First bStock order-flow ML validation is predictive but not yet economically meaningful
The existing causal walk-forward order-flow validator was run on one hour of synchronized leveraged-equity perpetual depth/trade tape. A ridge model achieved mean pooled rank IC about `0.054` across three chronological folds, positive in all three. But within-symbol results were unstable, sample counts after horizon thinning were small, and an MLP was materially worse (`mean IC ~0.006`, one negative fold). This is not validated deep-learning alpha. It is useful evidence that stationary multi-level depth/aggressor features contain short-horizon information in bStock perps, but spread, queueing, latency and cross-sectional regime effects may explain the signal. The correct role for ML at this stage is execution/capacity prediction inside structural events, not independent directional trading. Multi-hour validation is running before any stronger interpretation.

## Iteration412 — Historical sensitivity supports inverse leveraged credit, not broad leveraged capture
A synchronized hourly sensitivity replay across three pre-registered entry branches (`announcement+1h`, `reference-2h`, `reference-1h`) and four exits (`+2h/+6h/+24h/+48h`) shows a clean cross-sectional result. SOXS stayed positive after the fixed `28bp` fee in every branch (about `+45 to +56bp`), and SQQQ stayed positive in every branch but with wide dispersion (`+4 to +54bp`). MUU was positive but marginal (mostly `+10 to +35bp`), while SOXL and TQQQ generally failed the fee hurdle. Aggregating all five symbols dilutes the result (`mean ~10–15bp`), but that aggregation is economically misleading: the mechanism is strongly concentrated in inverse/bond-collateral funds with large distributions. The key risk is also visible: SQQQ price/basis movement consumed `32–66bp` in some branches, so the credit is real but hedge/basis noise is large. This strengthens the case for forward-testing only high-credit inverse/bond candidates with strict execution depth, rather than treating all leveraged distributions as one uniform alpha.

## Iteration413 — Order-flow ML survives statistically but fails executably
Multi-hour ridge validation on bStock perpetuals is more stable than the single-hour test: mean pooled 30-second rank IC is about `+0.070` (12:00 hour), `+0.062` (13:00), `+0.082` (14:00), and `+0.054` (15:00), with positive mean within-symbol IC and 61–67% positive symbols. The partial 16:00 hour is negative but covers only a small incomplete sample, so it is a warning rather than a clean refutation. The decisive test is economic: in the 14:00 hour, even the top 5% strongest predictions average only `+6.3bp` of correctly signed 30-second mid movement while mean entry spread in that bucket is `6.8bp`; after exit spread and taker fees, all tested prediction cutoffs are negative (roughly `-10 to -16bp` mean). Thus deep order-flow prediction is real enough to study for execution timing, but it is not standalone tradable alpha. This is exactly why the loop must not confuse rank IC with paper-trading edge.

## Iteration414 — MUU supply is still expanding inside the operator wallet hours before activation
At `2026-12-16T16:26Z`, MUU raw supply reached `200,888.72`, up another `1,841.64` in about 26 minutes. Nearly all of the increase went to the main operational hot wallet (`136,252.51` raw), while unlabeled external float remains almost unchanged at `1,720.60`. This is stronger evidence for the asynchronous tokenization-queue model: ordinary equity purchases with `tokenize=true` can create raw units without appearing as public MUUB spot order-book demand, while custody/omnibus allocation remains off-chain. Consequently, tonight's burn test is even more important. The frozen proxy of `56,030.87` post-record net inflation is already stale as a current quantity — it remains valid as an immutable forecast branch, but the final discriminant must use the last pre-burn/pre-suspension supply. If the operator burns roughly `62k` raw units, it can fully neutralize the post-record inventory inflation before activation.

## Iteration415 — Exact September sensitivity is the strongest historical evidence so far, but still not executable proof
A new exact minute-close sensitivity artifact (`leveraged_distribution_exact_sensitivity.jsonl`) evaluates all three causal entry branches and four exits for the five September leveraged events, using exact on-chain multiplier ratios and observed funding. Results after the fixed `28bp` round-trip fee but **before visible spread/depth impact**: SOXS is positive in `12/12` branches (mean `+50.4bp`, minimum `+40.9bp`); MUU is positive in `12/12` (mean `+21.4bp`, minimum `+10.9bp`); SQQQ is positive in `11/12` (mean `+19.1bp`, minimum `-1.6bp`); SOXL is negative in `12/12`; TQQQ is negative in `11/12`. This is strong cross-sectional confirmation of the asymmetric-credit hypothesis. It is still not validated executable alpha: each symbol is one historical event, minute closes ignore queueing/adverse selection, and realistic visible impact can consume most of MUU/SQQQ's margin. SOXS is the only September case with a large enough cushion to remain interesting after plausible impact; forward depth-based decisions remain decisive.

## Iteration416 — RIC tax mechanics explain why the December leveraged-distribution seam is repeatable
External tax/ETF documentation confirms the structural recurrence of year-end distributions: RICs generally must distribute at least `90%` of investment-company taxable income to preserve RIC status and roughly `98%` of ordinary income / `98.2%` of net capital gains to avoid a 4% excise tax. This explains why inverse/bond-collateral leveraged funds can have large December income distributions even when capital gains are absent: cash collateral and financing receipts accumulate taxable income that cannot simply be retained. It also means the phenomenon is not a one-off September accident. The repeatable research object is a calendar-driven structural class: forecast fund-level taxable income, verify issuer amount, measure whether token/perp basis prices it, then test execution forward. This is materially stronger than a purely statistical pattern because the legal accounting mechanism explains why the credit must exist; the remaining question is market/operator synchronization, not whether the distribution is real.

## Iteration417 — The operator is already adapting the seam, so the system must model countermeasures
External reporting on Binance's December schedule confirms a concrete operational evolution: the earlier corporate-action rounds paused token transfers two hours before snapshot, while the current META/CRM/SPY/iShares round pauses transfers only one hour before snapshot. This is exactly the kind of adaptive control-plane response the loop must expect. The trading seam is not a static free lunch; venue rules, conversion queues, transfer cutoffs, liquidity provision and reconciliation are moving defenses. The correct research object is therefore a repeated game: measure how each control changes, freeze hypotheses before the event, then update the mechanism only on causal evidence. This is also why exact precommitment watching matters — the chain may reveal the operator's action minutes before activation even when public market documentation is ambiguous.

## Iteration418 — Official funding mechanics sharpen the CRM/SPY control and the leveraged asymmetry
Binance's official equity-perp dividend methodology confirms the exact experiment design. For regular US equity perps, the contract switches to one-hour funding at `15:30 ET` on `ex_date-1`, enters reduce-only at `19:30 ET`, executes special dividend funding immediately after the `20:00 ET` standard funding timestamp, and exits reduce-only around `20:01 ET`. Since `20:00 ET` is exactly `01:00 UTC` during the current schedule, CRM/SPY snapshot-race exits at `+1` to `+60` seconds occur inside the reduce-only microstructure. Closing a short is allowed, but book shape can be materially distorted; the forward evaluator correctly uses observed depth rather than assuming normal liquidity. Most importantly, the same official methodology explicitly excludes leveraged ETFs such as MUU, SOXL, SOXS, TMF, TQQQ, SQQQ, KORU, INTW and BITO from the special settlement. Thus regular equities are a strict control: their apparent spot-race/credit profit is mostly offset by mandatory special funding. Leveraged ETFs are the structural treatment because the token receives the distribution credit while the hedge does not symmetrically pay it away.

## Iteration419 — First GPU temporal deep model is decisively falsified relative to the simple baseline
A causal GRU sequence model was trained on the T4 GPU using fixed-length ten-step order-flow sequences across four hours and 25 leveraged-equity perpetuals, with expanding walk-forward folds and horizon purging. It failed: pooled fold ICs were `-0.024`, `-0.012`, and `+0.004`, while the simple ridge baseline using only the current feature vector achieved `+0.062`, `+0.064`, and `+0.042` on the same folds. Economically, even the GRU's strongest 5% signals averaged only `+1.6bp` correctly signed mid movement before costs and about `-14.8bp` after a naive taker round trip; ridge's top bucket was better but still negative at about `-16.5bp` after costs. This is an important negative result: adding nonlinear temporal depth did not create alpha; it amplified overfitting/regime noise. Deep learning should therefore be redirected away from naive directional prediction and toward structural-event execution, liquidity/cost forecasting, or representation learning inside a causally gated strategy.

## Iteration420 — On-chain supply growth is a promising but unproven cross-domain signal
Exploratory causal joining of MUU supply breakdowns with synchronized spot/perp quotes gives a weak but interesting result: 15-minute hotwallet/supply growth has rank correlation around `+0.126` with the next 15 minutes of spot-relative-to-perp performance (`n≈259` overlapping intraday observations). The sign is unstable across horizons — the 30-minute into 30-minute specification flips to about `-0.152` — and the sample is one event-driven day, so this is not alpha. The economically important point is the ambiguity: omnibus supply growth can represent either customer buying demand (positive pressure) or operator inventory waiting to be sold (negative pressure). This is exactly the type of signal where a model can help only after the structural state machine separates cohorts. The correct next step is forward shadow collection, not retrospective optimization.

## Iteration421 — Audited fund accounting sharply improves the structural income model
The causal Direxion semi-annual financial highlights filed `2026-07-08` provide a much better income prior than raw N-PORT collateral mechanics. Annualized net-investment-income ratios for the six months ended `2026-04-30` were: SOXS `3.62%`, TMF `3.54%`, MUU `2.02%`, KORU `0.84%`, and SOXL only `0.03%`. Dividing by four gives mechanical quarterly income priors of roughly `90bp`, `89bp`, `51bp`, `21bp`, and `1bp` gross. These match the broad ordering of the current ensemble but expose two important forecast risks: KORU's `92bp` gross ensemble is probably too high if 2026 income remains weak, and SOXL's small positive forecast may still be too generous. Conversely, SOXS and TMF remain the strongest economically coherent candidates. This is exactly the type of external evidence the loop needs: financing costs, collateral income, expenses and swap economics are already netted in audited fund accounting instead of being guessed from inconsistent N-PORT spread units.

## Iteration422 — Audited financing evidence resolves the swap-income question and reprices the December candidates
The structural financing question is now answered much more directly. ProShares' audited annual financial statements show that inverse leveraged funds really do receive financing income while long leveraged funds pay financing drag. For the year ended `2026-05-31`, SQQQ had `$155.574m` net investment income; inferring average net assets from the contractual `0.75%` advisory fee gives an annual income yield of `5.644%`, or about `141.1bp` per quarter. TQQQ had `$190.789m` net investment income but on much larger inferred average assets, only `0.669%` annualized or `16.7bp` per quarter. This validates the asymmetric inverse/long distribution channel and proves that crude collateral-only structural forecasts were directionally incomplete.

A corrected v3 ensemble is now frozen before issuer announcements: gross/net70 forecasts are SQQQ `148.43/103.90bp`, SOXS `102.83/71.98bp`, TMF `95.54/66.88bp`, KORU `58.03/40.62bp`, MUU `45.00/31.50bp`, TQQQ `18.01/12.61bp`, and SOXL only `3.65/2.56bp`. The model now blends realized trailing seasonal evidence with audited current-income run-rate; crude N-PORT collateral yield remains diagnostic rather than central. KORU and SOXL were materially repriced downward. A bp-unit error in the first mechanical Direxion extraction was caught and corrected before use; the corrected rows are explicitly marked and invalid rows fail closed in code. Still research-only: these are better forecasts, not yet validated executable alpha.

## Iteration423 — Causal audited-income validation is strong, but the mechanism must be stated precisely
A crucial correction to Iteration422: audited GAAP net investment income should not be described as direct proof that swap financing legs are inside distributable income. ProShares' own swap note says financing-rate accruals are included in swap unrealized appreciation/depreciation, so the audited NII line primarily captures collateral/security income minus expenses; financing cashflows may affect realized/unrealized swap gains and tax character separately. The asymmetry is still real, but the cleaner mechanism is that inverse funds hold much larger income-producing collateral pools relative to NAV, while long funds hold less collateral and bear financing drag in total-return economics.

The causal validation is nevertheless unusually strong. The July-filed 2026 Direxion semiannual ratios and August-filed ProShares annual figures were public before the September distributions. Compared with realized September gross yields: SQQQ audited run-rate `141.1bp` vs actual `140.2bp`; TQQQ `16.7bp` vs `19.3bp`; MUU `50.5bp` vs `57.0bp`; SOXL `0.75bp` vs `6.6bp`; SOXS `90.5bp` vs `123.5bp`; TMF `88.5bp` vs `116.0bp`. KORU had no September 2026 distribution in the corrected official history, consistent with its weak `21bp` run-rate and inconsistent with a naive `95bp` trailing-December extrapolation. This is the strongest external-evidence validation yet that fund accounting improves distribution forecasts. It does not prove executable alpha, but it materially improves the causal input to the forward test.

## Iteration424 — One-quarter causal model comparison supports the 50/50 blend
The September 2026 trailing model was regenerated causally as of `2026-09-01`, before the ex-dates, and compared with audited-income run-rates. Across seven symbols, mean absolute errors were: trailing-only `15.07bp`, audited-income-only `13.90bp`, and the 50/50 blend `13.66bp`. The blend was not universally best — pure audited income was dramatically better for SQQQ (`0.9bp` error) and MUU (`6.5bp`), while trailing helped SOXS/TMF — but it was the best simple aggregate without symbol-specific overfitting. This is only one quarter and seven symbols, so it is not enough to refit weights; it is sufficient to keep the pre-frozen 50/50 v3 design rather than improvised symbol-specific weights.

## Iteration425 — GPU DeepLOB-style order-book model is again falsified relative to a simple linear baseline
A first CNN-LSTM/DeepLOB-style experiment was run on causal spot top-five book sequences from the live race stream: 20 snapshots of context, 1-second spacing, 5-second forward mid-return target, chronological train/validation/test purging, GPU training on the T4. The experiment was intentionally strict but limited to roughly three hours and high-update symbols. The linear terminal-book ridge baseline achieved pooled test Spearman IC `0.082` and top/bottom decile separation `4.35bp` per 5 seconds; the CNN-LSTM achieved only `0.014` IC and negative decile separation despite improving validation IC during training. This is another important falsification: the deep temporal model learned regime noise rather than transferable executable structure. Even the linear signal is not alpha because the top-decile mean move of about `2.2bp` is below visible spot spread/execution cost. Deep learning is therefore still not the source of a validated strategy; structural/seam evidence remains far stronger than naive price prediction.

## Iteration426 — exact precommitment surveillance generalized to all 128 bStocks
The corporate-action seam scanner has been upgraded from three event symbols to every tokenized stock exposed by Binance's public RWA interface. A persistent scanner now batch-polls all 128 contracts for exact `UIMultiplierUpdated` precommitments once per minute, deduplicates events, records public lead time before effectiveness, and can catch up after VM sleep by rescanning missed block ranges in RPC-sized chunks. This is a repeatable discovery machine rather than a one-off MUU analysis: any future delayed dividend/capital-gain multiplier that becomes publicly visible before activation will be captured causally. Initial live scan covered all 128 contracts with zero RPC errors and zero current precommitments. Implementation is in [PR #25](https://github.com/rexonce/marketzero/pull/25).

## Iteration427 — pre-event MUU ownership decomposition sharpens the operator-control prediction
Current exact supply decomposition strengthens the central seam prediction. Total MUU raw supply is now about `203.4k` versus exact record supply `138.44k`, leaving roughly `65k` post-record inflation. Almost all of that inflation sits in Binance/operator-labeled wallets; the unidentified external float remains constant at only about `1,720.6` raw units. Therefore, if tonight's global multiplier credited all raw balances mechanically without reconciliation, the windfall would accrue mostly to the operator's own inventory rather than public exploiters. This gives the operator a direct incentive to burn or otherwise neutralize excess inventory before activation. Tonight's discriminant is therefore sharper than a generic dividend test: a large burn near `23:26–23:28 UTC` plus no user-accessible credit supports controlled reconciliation; no burn plus mechanical credit would imply a genuine operator-costly seam. This remains research-only and not executable alpha.

## Iteration428 — a larger causal GPU order-book experiment shows nonlinear signal but still no executable alpha
A stricter DeepLOB-style experiment used eight hours of 20-level perpetual depth snapshots, causal sequence windows, purged chronological train/validation/test splits, symbol identity channels, momentum/volatility features, and GPU training. The nonlinear sequence model did extract more structure than the simple baseline: test Spearman IC was `0.084` for DeepLOB versus `0.074` for GRU and `0.064` for ridge, and DeepLOB top/bottom decile separation was about `1.93bp` per 10 seconds. However mean visible spread was `4.62bp`, so even before queue position, adverse selection, latency and funding, top-decile taker execution was net negative (`-3.66bp`). Some leveraged symbols had high local IC (for example MUUUSDT `0.34`) but few observations and wide spreads. This is the best deep-learning result so far, yet it strengthens the same economic conclusion: deep order-flow prediction is real measurement signal, not validated executable alpha. The persistent edge hunt must remain centered on structural corporate-action/venue seams plus execution-aware validation.

## Iteration429 — DeepLOB tooling is now reproducible, and session segmentation is the next required test
The DeepLOB-style sequence experiment has been moved from a temporary script into [PR #29](https://github.com/rexonce/marketzero/pull/29) as a configurable causal validation tool with tests and an integration run. The integration run exposed an important regime effect: ordinary tokenized-stock perps around `00:00 UTC` had mean visible spread near `0.13bp`, while the broader eight-hour leveraged/universe sample averaged `4.62bp`. Therefore execution cost is not a single constant; it is strongly session- and symbol-dependent. This creates a sharper hypothesis: short-horizon order-book prediction may only be economically viable during tight-spread sessions, whereas corporate-action seams may persist because they are structural rather than spread-competitive. No alpha is validated yet; the next deep-learning test must segment by session/symbol instead of pooling all hours.

## Iteration430 — correction: the first DeepLOB run had a real feature bug; corrected nonlinear signal is stronger but still not executable
A regression audit found a genuine bug in the first sequence experiment: best bid/ask variables were carried over from the last parsed row instead of recomputed for every sorted row, so spread/microprice features were wrong. The bug is fixed and regression-tested in [PR #29](https://github.com/rexonce/marketzero/pull/29). Corrected eight-hour results are materially stronger than first reported: test IC `0.109` for DeepLOB, `0.103` for GRU and `0.067` for ridge; DeepLOB also has the best MSE and `2.37bp` top/bottom decile separation per 10 seconds. This is the first evidence that nonlinear sequence models add predictive power beyond a linear terminal-book baseline. Nevertheless it is still not validated alpha: mean visible spread alone is `2.35bp`, top-decile taker net before commission is `-3.76bp`, and queueing/adverse selection/fees are not yet included. A tight-spread ordinary Micron subset shows small positive spread-only net in a ridge diagnostic, but that is far below realistic commission and not yet statistically or operationally validated. The correct conclusion is now narrower: deep order-flow prediction is real, but execution economics remain the barrier.

## Iteration 431 — Label-purged DeepLOB validation confirms nonlinear signal but not execution alpha

The full eight-hour experiment was rerun after Review hardening: cache trust/ownership checks, stable capture metadata, explicit worker configuration, exact label-end timestamps for split purging, and nonempty validation enforcement. Results remain directionally consistent but slightly weaker than the first corrected run: ridge IC `0.06744`, GRU IC `0.09015`, and DeepLOB IC `0.10286`. DeepLOB also has the best MSE (`29.074` vs ridge `29.598`) and largest long/short spread (`2.356bp` vs ridge `1.732bp`). This supports a real nonlinear sequence component beyond the terminal-book linear baseline.

Execution remains decisive. The mean visible spread is `2.346bp`; even before commissions, top-decile taker net is negative for all models (DeepLOB `-4.275bp`, GRU `-3.085bp`, ridge `-3.695bp`). Therefore the next honest question is not whether the model can rank future mid-price moves—it can—but whether it can choose **when passive execution is likely to fill without adverse selection**. External execution research (Maglaras/Moallemi/Wang 2022) independently says the correct object is the conditional distribution of time-to-fill/fill probability, not direction alone. The loop now moves from price prediction to queue-aware execution prediction.


## Iteration 432 — Exact precommitment timing is repeatable but highly heterogeneous

The exact-event archive now provides ten clean multiplier precommitments across ordinary and leveraged bStocks. Lead time from public chain visibility to effectiveness ranges from `42s` to `1309s` (mean `777s`): CRM `554s`, AVGO `1129s`, SOXS `1309s`, MUU `1129s`, SOXL `830s`, TQQQ `530s`, SQQQ `42s`, EWY `1009s`, EWT `769s`, ARTY `469s`. The December iShares events show sequential operator batches every few minutes before a common `01:00` activation; September leveraged events show the same pattern around `01:30`, except SQQQ activated at `00:01` with only a 42-second lead.

This is a critical execution fact: the exact precommitment scanner is not merely observational. In many events it can provide 8–22 minutes of warning, but in at least one major inverse-leveraged event it provided less than one minute. Therefore any forward policy must treat scanner visibility as a stochastic execution advantage, not a guaranteed risk-free signal. The broad all-contract scanner remains more important than manual symbol-specific analysis.


## Iteration 433 — External tax research sharpens tonight's MUU discriminant

Official IRS materials confirm the key legal distinction: a properly designated RIC **short-term capital gain dividend** received by a nonresident alien is generally exempt from US withholding under IRC §871(k)(2), unlike ordinary dividends. This is not merely a secondary-source inference; IRS Chief Counsel guidance and Revenue Ruling 2005-31 both state the exemption directly. The OCC memo classifies MUU's `$0.49981` distribution as short-term capital gain, so the legally precise gross credit path remains plausible.

The tension is operational rather than legal: bStock prospectus/FAQ language often simplistically describes dividends as reinvested net of 30% withholding. Therefore tonight's exact multiplier is a real discriminant between (a) correct tax-character-aware crediting near the gross path, (b) blunt operational 30% withholding, and (c) entitlement/dilution adjustment. This is exactly the kind of structural fact deep learning cannot infer from price tape alone but the closed-loop research system can test directly.


## Iteration 434 — Official MUU notice confirms the exact segmentation window

The primary Binance announcement confirms the crucial asymmetry in one place: Binance-account eligibility is fixed by the `2026-12-10 01:00 UTC` snapshot, while **on-chain holders** receive the distribution through a multiplier adjustment at `2026-12-17 01:00 UTC`. MUUB spot trading and the 1:1 MUU/MUUB conversion service are explicitly “not affected”; deposits and withdrawals are suspended only from `2026-12-17 00:00 UTC` until completion.

This makes the seam operationally precise rather than hypothetical: there is a seven-day gap between internal eligibility and external mechanical treatment, plus a one-hour withdrawal cutoff before activation. It also explains why mint/conversion flow and inventory ownership must be measured before `00:00`, not only immediately before `01:00`. The experiment remains research-only; the key uncertainty is whether operator reconciliation neutralizes post-record external inventory before activation.


## Iteration 435 — Prospectus text sharpens the backing trilemma

The approved ADGM prospectus adds three decisive legal-mechanical facts. First, every Certificate is meant to be backed at all times by one Underlying share, “subject to adjustment through the Multiplier mechanism.” Second, dividend reinvestment is supposed to adjust balances so each holder’s economic entitlement relative to the Underlying is maintained; the Issuer may even advance the adjustment before receiving the dividend and reimburse itself later. Third, the prospectus explicitly warns that timing delays and operational constraints can prevent precise economic equivalence.

This makes the post-record minting problem sharper, not weaker. Shares bought to back post-record certificates did not themselves receive the record-date dividend. Therefore a uniform global multiplier either (a) dilutes the dividend across the larger activation-time supply, (b) gives post-record certificates a windfall not backed by the dividend pool, or (c) must be paired with off-chain cohort accounting/operator burns. The legal text does not resolve which branch occurs; tonight’s exact multiplier is therefore a direct measurement of the implementation, not merely a market prediction.


## Iteration 436 — Exact precommitments are decision inputs only indirectly, by design

Audit of the leveraged-distribution decision path shows that it does not need to read the exact event-log artifact directly: the all-contract multiplier recorder already queries the live pending-multiplier struct every minute, and `pending_multiplier_net_bp` consumes that causal snapshot. The exact event watcher remains important as high-precision evidence of *when* the pending value first became public and for post-event reconciliation. The residual limitation is intentional but important: fixed decisions occur hours before activation, while precommitments historically appear only minutes before activation, so exact chain visibility cannot be the primary entry signal. It is a validation/execution-warning layer, not the alpha trigger.


## Iteration 437 — Execution literature changes the queue-model research agenda

New external research review (Fabre/Ragel 2024, *Interpretable ML for High-Frequency Execution*; convolutional-Transformer survival analysis literature) adds three constraints that our first queue validator does not yet fully satisfy:

1. **Censoring must be modeled explicitly.** The paper uses inverse-probability-of-censoring weighting rather than discarding censored orders. Our capture outages are different from trader cancellation, so complete-case censoring is acceptable for now; but if we model early cancellation or partial execution, IPCW/survival hazard modeling becomes mandatory.
2. **Hypothetical first-passage fills are optimistic.** Real order insertion changes imbalance and can evoke market response. Our end-of-visible-queue simulation is intentionally conservative, but it is still not proof of executable queue priority.
3. **Non-execution is not automatically zero cost.** For a must-execute target, timeout creates a clean-up cost because the later aggressive exit can be adversely priced. Our current `0` timeout value is correct only for optional alpha entry, not for execution of a required parent order. Future validation must report optional-entry and must-execute accounting separately.

This is directly useful external research: the next deep model should predict a time-to-fill distribution or hazard, not merely binary fill/no-fill, and the economic objective should include adverse markout conditional on both fill and non-execution.


## Iteration 438 — Pre-suspension monitor is now automated; no public migration yet

A dedicated MUU segmentation check now appends immutable operational summaries to `artifacts/muu_presuspension_segmentation_checks.jsonl`. The first four-hour snapshot shows `+12,931.60` raw units minted, zero burns, and **zero measured inflow or outflow involving unlabeled wallets**. Unlabeled float remains about `1,720.60` raw units versus total supply `205,839.63`.

This is strong evidence that the public self-custody seam is not being exploited yet: newly minted inventory remains inside labeled operational/custody wallets. It does not prove the seam is closed, because withdrawals remain possible until `00:00 UTC` and a late migration could still occur; the `23:00 UTC` pre-suspension check is therefore the decisive observation.


## Iteration 439 — Official trading rules reveal a second structural seam: stale off-hours price bands

The admission notice for US bStocks confirms that trading continues through the MTF outside ADGM hours, but price-control bands are calibrated to the underlying Regulated Exchange price with approximately ±20% tolerance. During underlying market hours the reference is the live underlying price; **outside underlying market hours it is the last available underlying price**.

This means tonight’s MUU activation happens while the reference input is stale: US markets close around `21:00 UTC`, while the multiplier activates at `01:00 UTC`. The perpetual can continue incorporating overnight information, but the tokenized spot remains banded around the last cash close. This is a second repeatable seam independent of dividend mechanics: stale-reference tokenized spot versus continuously trading perpetuals. It also means activation-night basis moves must not be interpreted purely as dividend pricing; part may be ordinary off-hours reference segmentation.


## Iteration 440 — Current external float is entirely pre-record inventory

Cohort reconstruction of all current unlabeled MUU holders shows something sharper than “float is small”: **zero measured net post-record acquisition exists in the external float**. Essentially all `~1,720` raw units in unlabeled wallets appear to be pre-record inventory. The one small post-record DEX interaction was net negative, not a new accumulated position.

This changes tonight’s interpretation materially. The self-custody exploit does not currently exist in size: unless new withdrawals occur before the `00:00 UTC` cutoff, there is no meaningful post-record external cohort to receive a windfall. The remaining seam is operational/inventory-side: post-record mints inside labeled custody/operator wallets would still be scaled mechanically by a global multiplier unless burns or off-chain entitlement accounting neutralize them. That is why tonight’s pre-suspension cohort decomposition and post-burn supply are decisive.


## Iteration 441 — Full eight-hour queue validation: strong fill prediction, negative optional-entry economics

The corrected full eight-hour passive-execution validation completed on `34,930` episodes (`20,862/6,878/7,014` train/validation/test). Logistic fill prediction is real (`AUC 0.658`, fill IC `0.247`), while the small MLP fails to generalize (`AUC 0.532`). Selecting the logistic top decile raises fill rate from `71.8%` to `88.2%`, but economic value worsens from `-1.14bp` to `-1.44bp` per episode before commissions: exactly the adverse-selection signature predicted by microstructure theory.

The best validation-frozen policy is expected-value selection at `-0.664bp` per episode before commissions, still negative for optional alpha entry. This falsifies passive queue entry as standalone alpha on the current tape. It does **not** yet falsify passive execution as cost reduction for a must-execute order, because timeout clean-up cost and the immediate-taker benchmark are not yet modeled. That is the next required experiment, directly following Iteration 437.

Artifact: `artifacts/binance_queue_fill_prediction_validation.json`.


## Iteration 442 — Post-record cohort reconstruction is now repeatable machinery

The manual MUU cohort analysis has been generalized into a repeatable scanner on [PR #25](https://github.com/rexonce/marketzero/pull/25). It reconstructs lower/upper bounds for post-record inventory held by unlabeled public wallets, explicitly acknowledging that fungible cost basis is not publicly observable.

Current MUU result: unlabeled float is `~1,720.55` raw units, but post-record retained inventory is bounded at `0–2.619` raw units. More importantly, labeled-to-unlabeled migration is exactly `0`: there is still no public exchange-to-self-custody migration after the record. The only possible post-record external exposure is dust-sized DEX/unlabeled flow, economically irrelevant at roughly `$37` gross before costs. This sharpens tonight's test: any large credit anomaly must be operational/inventory-side, not a public self-custody race.

Artifact: `artifacts/bstock_postrecord_cohort_analyses.jsonl`.


## Iteration 443 — ERC-8056 standard confirms the mechanical seam rather than resolving it

The official ERC-8056 specification and Robinhood stock-token documentation add important external confirmation. Raw `balanceOf` and `totalSupply` never change; the UI/effective underlying-share amount is `rawAmount × uiMultiplier / 1e18`. Robinhood explicitly describes this as the number of underlying shares represented and says price feeds already include the corporate-action multiplier. The standard also requires pending-multiplier visibility (`newUIMultiplier`, `effectiveAt`) but leaves update logic and cancellation/supersession implementation-specific.

This validates the core architecture of the seam. ERC-8056 is designed for efficient global corporate-action scaling and has no concept of record-date cohorts, omnibus entitlement, or post-record mint adjustments. It assumes the issuer chooses the correct global multiplier. Therefore the standard itself cannot resolve tonight's trilemma; it makes the empirical question sharper: whether BTech/Binance chooses dilution, over-credit/off-chain correction, or operational reconciliation. The exact pending multiplier remains a legitimate precommitment signal, but lead time is stochastic rather than guaranteed.


## Iteration 444 — Binance's own wording separates internal eligibility from mechanical on-chain credit

The exact MUU announcement is sharper than the earlier interpretation. It says users with MUUB **in their Binance accounts** at the `2026-12-10 01:00 UTC` snapshot are eligible, and separately: “For on-chain holders of MUUB, the distribution will be applied through a multiplier adjustment at `2026-12-17 01:00 UTC`.” It does not say on-chain holders must have held at the snapshot.

This is direct documentary evidence for the segmented architecture: Binance-internal entitlement is record-date/account based, while on-chain delivery is a global mechanical multiplier. Therefore post-record units that reach self-custody before suspension should mechanically scale unless the operator cancels/supersedes the update or otherwise intervenes off-chain. The absence of public migration remains the key empirical fact, but the seam is no longer just inference from ERC-8056 mechanics; it is visible in Binance's own eligibility wording.


## Iteration 445 — Must-execute benchmark changes the execution conclusion, but not enough yet

The corrected eight-hour benchmark now separates optional-entry alpha from implementation shortfall. Optional passive entry remains negative (`-1.14bp` all episodes; best expected-value policy `-0.66bp` before commissions). But for a must-execute order, all passive episodes are only `-0.47bp` worse than immediate taker on average, and the validation-frozen ridge execution-savings top decile is `+0.97bp` better than immediate taker before commissions (`569` test episodes, `76.6%` fill rate). Logistic fill selection is also positive but weaker (`+0.11bp`).

This is the first economically meaningful execution result: passive execution may be useful as cost reduction even though it is not alpha. It is not yet validated because overlapping episodes are autocorrelated, hidden queue/insertion impact/latency are still conservatively or incompletely modeled, and no block-bootstrap uncertainty interval exists. The next step is episode-level persistence plus dependent-bootstrap significance testing; until then this is a promising execution measurement, not a deployable edge.

Artifact: `artifacts/binance_queue_fill_prediction_execution_validation.json`.


## Iteration 446 — dependent-bootstrap evidence for execution-cost reduction (2026-12-16 19:58 UTC)

The full eight-hour passive-execution validation was rerun with immutable test-episode persistence, then evaluated with a moving-time-block bootstrap that preserves simultaneous buy/sell probe dependence and splits capture outages. The validation-frozen ridge execution-savings top decile selected 569 test episodes (8.1% coverage), filled 76.63%, and saved a mean **+0.9719bp** versus immediate taker execution before commissions/fee asymmetry. The dependent 95% block-bootstrap interval was **[+0.4838, +1.6092]bp**, with all 1000 usable bootstrap means positive. This is the first statistically meaningful evidence that passive queue timing may be a repeatable execution-cost reducer rather than standalone alpha. It is still not a validated trading edge: the simulator is conservative but omits hidden queue, exact insertion latency, cancellation behavior, real order priority, fees/rebates, and the alpha being executed may itself be negative. Artifact: `/home/ubuntu/repos/marketzero/artifacts/binance_queue_execution_bootstrap.json`.

## Iteration 447 — cross-event multiplier conversion formula validated (2026-12-16 20:10 UTC)

A corpus test across 38 ADGM corporate-action disclosures compared each implied reinvestment price with the contemporaneous Binance spot/perpetual price at the disclosed adjustment minute. For ordinary cash dividends, the formula `multiplier increment = 70% × dividend ÷ contemporaneous market price` had median spot ratio **1.00118**; **28/38** events were within 2%, with most outliers explainable by rounded ADGM dividend amounts or symbol/data issues. This is strong cross-event confirmation that ordinary dividends are mechanically reinvested net of 30% withholding near contemporaneous market prices. It sharply strengthens tonight's discriminant: MUU is explicitly a short-term capital-gain distribution, which IRS Publication 515 says can be exempt from chapter-3 withholding for foreign holders, so gross credit is legally plausible whereas ordinary dividends are not. Artifact: `/home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_conversion_corpus_20261216.jsonl`.

## Iteration 448 — causal dynamic MUU multiplier forecast frozen (2026-12-16 20:07 UTC)

Because the conversion corpus shows reinvestment occurs near contemporaneous market prices, the fixed 357bp reference was supplemented with a dynamic causal forecast series. At the first freeze, RWA reference price was about `$15.28` and raw supply `206,428.84`; predicted activation increments were **327.10bp gross/no-dilution**, **228.97bp withheld30/no-dilution**, **219.37bp gross/global-dilution**, and **153.56bp withheld30/global-dilution**. This is now an immutable time-series input for tonight's exact event, not an ex-post explanation. Literature review also reinforces the next execution research direction: queue-position valuation (Moallemi) and adverse-selection-aware passive execution are the correct frame; the current end-of-queue simulator is conservative but still incomplete because it cannot observe hidden queue, cancellations, or insertion latency. Artifact: `/home/ubuntu/repos/marketzero/artifacts/muu_dynamic_multiplier_forecasts.jsonl`.

## Iteration 449 — exact activation timing strengthens conversion validation (2026-12-16 20:25 UTC)

The first conversion corpus was refined using exact on-chain activation timestamps rather than later ADGM publication timestamps. At exact activation, the net-70% implied conversion price matched the contemporaneous perpetual price almost exactly: AVGO ratio **1.000003**, MUU **0.9904** using the rounded `$0.20` ADGM amount (about **1.0037** using the exact `$0.20279` issuer amount), SQQQ **1.0049**, SOXS **0.9776**, SOXL **0.9800**, and TQQQ **0.9638**. Remaining leveraged-ETF deviations are plausibly rounding in the two-decimal ADGM dividend field. This strongly validates `increment = net dividend ÷ near-activation market price`; it also validates using a dynamic near-activation price forecast for tonight rather than a fixed prior price. Artifact: `/home/ubuntu/repos/marketzero/artifacts/bstock_exact_activation_conversion_checks.jsonl`.

## Iteration 450 — exact issuer amounts close the conversion residuals (2026-12-16 20:30 UTC)

Using exact issuer/distribution amounts rather than ADGM's two-decimal rounded values further tightens the exact-activation conversion test: implied net-70% conversion price divided by contemporaneous perpetual price is **1.0042 MUU**, **0.9922 SOXS**, **1.0116 SOXL**, **1.0024 TQQQ**, and **1.0122 SQQQ**. This is near proof that the operational conversion rule is contemporaneous market reinvestment of the dividend net of 30% for ordinary income, with only small execution/fees/timing residuals. The correct research conclusion is not merely statistical: the mechanism is now sufficiently validated to use exact multiplier increments as sharp evidence about tax classification and entitlement handling for tonight's short-term-capital-gain event.

## Iteration 451 — capital-gain withholding hypothesis strongly supported by EWY/EWT/ARTY (2026-12-16 20:40 UTC)

The December 15 iShares capital-gain events provide a direct pre-test of tonight's tax branch. Using issuer composition data: EWY paid `$16.081677` (`$5.981802` income + `$10.099875` short-term gains) and its multiplier implies almost exactly `income×70% + gains×100%` divided by the pre-ex price (~140.2 implied vs 139.47 close); EWT paid `$7.451998` (`$1.670209` income + `$5.781789` total capital gains) and the same mixed formula implies almost exactly its ~80.0–80.6 pre-ex price. ARTY was almost entirely capital gains and its **14.3725%** multiplier is far above the flat-30%-withholding scenario, consistent with capital gains passing gross. Flat 30% withholding on the whole distribution is decisively rejected in all three. Therefore tonight's pure short-term-capital-gain MUU distribution is much more likely to credit **gross**, leaving the main discriminant as gross/no-dilution versus gross/dilution rather than gross versus withheld30. This is external cross-event evidence, not a post-hoc reading of tonight's result.

## Iteration 452 — passive execution survives feature-persistence and spread-only ablation (2026-12-16 20:23 UTC)

The full eight-hour validation with persisted causal features finished: `34,930` episodes, split `20,862/6,878/7,014`; logistic fill AUC `0.6583`, MLP fill AUC `0.5321`, and ridge execution-savings IC `0.0354`. The key new falsification is the spread-only ablation: selecting the widest initial spread gives mean execution savings `-0.0924bp` with dependent bootstrap CI `[-0.5651,+0.4082]`, while the ridge execution policy gives `+0.9719bp` with CI `[+0.4838,+1.6092]` and MLP execution gives `+0.5328bp` with CI `[+0.0713,+1.0859]`. Therefore the execution benefit is not merely an artifact of wide spreads. This is still only implementation-cost reduction before commissions/hidden-queue/latency risk, not standalone alpha; nonlinear deep models remain weaker than simple ridge for this target.

## Iteration 453 — sixteen-hour GPU DeepLOB validation shows real prediction but not executable taker alpha (2026-12-16 20:28 UTC)

A sixteen-hour causal sequence validation trained on `186,059` depth sequences (`111,610/37,184/37,212` train/validation/test) completed on the T4. DeepLOB achieved test rank IC `0.0378`, slightly above GRU `0.0333` and ridge `0.0348`; its top-bottom decile gross spread was `+2.822bp`, but taker-net returns remained negative (`top -3.624bp`, bottom -3.691bp after cost). Per-symbol IC was strongest for SPYUSDT `0.1139` and MUUUSDT `0.0998`, but MUUUSDT's mean spread was `6.77bp` versus SPYUSDT only `0.146bp`. This is the clearest evidence so far that deep order-flow models can learn real short-horizon structure, especially in liquid equity perps; it is still not validated executable alpha because the naive taker implementation loses to spread/fees. The correct next step is to combine deep directional scores with the passive execution model rather than market-order trading.

## Iteration 454 — dependence-aware significance confirms SPY order-flow prediction (2026-12-16 20:31 UTC)

Persisted DeepLOB test predictions were re-scored with a ten-minute moving-block bootstrap because sequence labels overlap. SPYUSDT rank IC `0.1132` remained significant with CI `[0.0871,0.1511]`; its within-symbol top-bottom decile mean was about `+1.04bp` with CI `[+0.71,+1.45]` before all execution costs. MUUUSDT rank IC `0.0998` also remained significant (`[0.0650,0.1391]`) but its spread is prohibitively wide. This is genuine predictive signal, not yet executable alpha. The economically correct next validation is therefore not more taker evaluation; it is joining these causal DeepLOB scores to passive queue execution in the same time window and measuring post-fill adverse selection.

## Iteration 455 — external literature validates the next loop design (2026-12-16 20:32 UTC)

External research agrees with the system's empirical falsification. DeepLOB-style mid-price prediction is a measurement task, not a tradable signal by itself: no order transacts at mid, and simple trading simulations can lose despite strong directional accuracy because spread cost exceeds gross edge. Recent market-making work combining Avellaneda–Stoikov/queue models with machine-learning alpha reaches the same conclusion: predictive signals should gate or skew passive quotes under explicit inventory and adverse-selection controls, not trigger market orders. This independently validates the current loop direction — causal DeepLOB score → passive queue execution simulator → implementation-shortfall bootstrap — rather than more naive taker backtests.

## Iteration 456 — conversion validation survives strict no-lookahead correction (2026-12-16 20:38 UTC)

A methodological audit found that the first exact-activation comparison could include the minute bar that was still forming at activation — a one-minute lookahead. Correcting to strictly completed minute bars and exact issuer amounts still validates the ordinary-dividend conversion rule across all six exact events: net-70% implied conversion price ratios were MUU `1.0028`, SQQQ `1.0125`, SOXS `0.9928`, SOXL `1.0117`, TQQQ `0.9990`, AVGO `0.9995`; median `1.0012`, all within `1.25%`. The initial result was therefore not dependent on the leakage, but the stricter test is now the correct standard. This strengthens tonight's use of contemporaneous market price in the dynamic MUU forecast.

## Iteration 457 — positive MUU basis is normal noise, not credit pricing (2026-12-16 20:44 UTC)

A baseline audit before the close shows MUU perp minus spot mid basis was already positive all afternoon: hourly means about `+4.8` to `+8.2bp` from 14:00–20:00 UTC, with current values around `+6.5bp`. Therefore the small positive pre-event basis cannot be interpreted as the market pricing tonight's potential `~325bp` capital-gain credit. Only a change in basis around the close/activation, relative to this baseline, is evidence. This prevents a false-positive seam reading.

## Iteration 458 — first joined DeepLOB→passive-execution test falsifies naive transfer (2026-12-16 20:48 UTC)

The first causal join between DeepLOB sequence predictions and passive queue episodes covered `192` test episodes with 100% prediction join coverage. Directional alignment did **not** improve execution: alignment/execution-savings IC was `-0.013` overall, positive-alignment episodes averaged `-0.731bp` execution savings versus `-1.075bp` for negative alignment, and both remained negative. SPY alone showed a small positive alignment/execution IC `+0.067`, but mean execution savings were still `-0.610bp`. An out-of-time threshold probe selected only 3 episodes and was economically meaningless. This is exactly the literature's warning: mid-price prediction does not transfer naively through passive execution because queue fill timing and adverse selection dominate. The next iteration must train directly on execution outcomes or use the alpha only to skew inventory-aware quotes, not as a standalone entry filter.

## Iteration 459 — external market-making literature explains the failed naive transfer (2026-12-16 20:55 UTC)

Current peer-reviewed/ICAIF market-making research reinforces the negative join result. Chung et al. (ICAIF 2022) identify three distinct risks: inventory, adverse selection, and non-execution, and argue that queue position/order stacking is essential in competitive markets. Guo and Lin (2023) cite market-maker cost decomposition in which adverse information costs are about 45%, order-processing costs 45%, and inventory costs only 10%. This means a directional mid-price model must not simply filter passive entries; it must enter a state representation that jointly controls queue placement, inventory, cancellation, and adverse selection. The next model iteration should therefore train on execution outcomes and markouts, not treat DeepLOB mid-price direction as a standalone executable signal.

## Iteration 460 — broader joined sample strengthens the falsification and isolates non-execution risk (2026-12-16 20:56 UTC)

A larger causal overlap across the 12 DeepLOB symbols produced `1,150` joined passive episodes. Directional DeepLOB alignment still had essentially zero execution value: execution-savings IC `-0.012`, fill IC `+0.0003`, passive-value IC `-0.016`. Positive-alignment episodes were only slightly less bad (`-0.926bp` versus `-1.094bp` for negative alignment), while unconditional passive execution averaged `-1.010bp` versus taker. The exploratory threshold policy revealed the key mechanism: selected episodes had positive post-fill passive value (`+3.35bp`) but much worse execution savings (`-4.13bp`) because fill rate fell to 82%. This is direct evidence for the literature's triad: even when direction helps after fills, queue non-execution/adverse timing can dominate. The next iteration must optimize the joint fill-or-timeout execution outcome, not directional accuracy or post-fill markout alone.

## Iteration 461 — MUU off-hours close test: continuity, not credit pricing (2026-12-16 21:10 UTC)

The causal close-transition artifact (`muu_offhours_seam_checks.jsonl`) shows Binance spot and perp both continued trading into postmarket; the public RWA status changed to `postmarket` but `openState` remained true. The mean perp-spot basis moved only from `+8.76bp` pre-close to `+11.33bp` during the transition and `+13.33bp` early post-close. This is a small `~4.6bp` baseline-relative shift, not evidence that the market is pricing a `~300bp` multiplier credit. Absolute prices were very volatile (`-152bp` spot into the close then `+99bp` rebound), consistent with end-of-day leveraged-ETF/rebalancing and pre-earnings positioning confounds rather than a clean seam signal. External venues were still quoting near Binance, but transfer gates remained closed, so cross-venue monetization remains operationally blocked.

## Iteration 462 — direct execution-outcome training is now testable, but DeepLOB adds no validated increment (2026-12-16 21:14 UTC)

The queue validator can now export split-aware train/validation/test/purge-gap episodes, and the bootstrap analyzer was fixed to use only holdout rows. Using `5,066` joined episodes, a causal ridge model trained directly on implementation shortfall showed the right policy shape but weak evidence: baseline queue-only top-decile selection averaged `+1.156bp` versus `-1.153bp` unconditional, while adding aligned DeepLOB/GRU/sequence-ridge features changed this only to `+1.187bp`. Rank IC remained negative in both cases (`-0.145` versus `-0.141`), MSE slightly worsened, and the moving-block bootstrap CI for the enhanced selected policy still crossed zero (`[-1.69,+1.99]bp`, only three informative time blocks). Therefore the correct modeling frame is now established — optimize fill-or-timeout execution outcome, not mid-price direction — but DeepLOB has **no validated incremental execution edge yet**. More non-overlapping forward capture is required before treating this as alpha.

## Iteration 463 — external literature identifies a second structural hypothesis: leveraged close rebalancing (2026-12-16 21:17 UTC)

The close-transition price action is consistent with a literature-backed mechanism rather than a clean dividend seam. Shum and coauthors (Review of Finance, 2016) show leveraged-ETF rebalancing is concentrated near the close because daily leverage resets are defined close-to-close; end-of-day volatility correlates with potential rebalancing flow relative to volume, especially on volatile days, and the predictability creates predatory-trading incentives. This means MUU/SOXL/SQQQ close moves cannot be interpreted as corporate-action evidence without controlling for leverage-reset flow. It also defines a separate forward hypothesis for the research loop: estimate direction and magnitude of leveraged-ETF rebalance demand from intraday underlying returns and test whether tokenized bStock/perp prices anticipate or lag that demand near 21:00 UTC. This is a structural research candidate, not validated alpha.

## Iteration 464 — MUU close move is dominated by leverage-reset mechanics, not dividend credit (2026-12-16 21:24 UTC)

Using the public tape, Micron tokenized perp (`MUUSDT`) rose about `+2.65%` from 14:30 to 20:55 UTC while MUU perp rose `+5.14%`, almost exactly the expected 2x daily leverage relation. External fund data put MUU AUM around `$1.57B`. The standard leveraged-ETF rebalancing formula `L(L−1)·AUM·r` implies roughly `$83M` of same-direction close rebalance demand for `L=2` and `r=2.65%` (before exact benchmark-window corrections). This is large enough to dominate microstructure evidence around the close. Therefore today's MUU close/activation experiment must control for leverage-reset flow, and DeepLOB performance measured today is partly a high-volatility momentum/regime measurement rather than evidence of general execution alpha.

## Iteration 465 — extended DeepLOB validation is robust across time blocks but still non-executable (2026-12-16 21:20 UTC)

Extending causal validation to 21 hours produced `276,601` sequences and a test window of `55,321` sequences from 17:48–21:00 UTC. DeepLOB test IC was `0.0807` overall versus ridge `0.0729`; every one of 20 non-overlapping 10-minute test blocks had positive cross-sectional IC (mean `0.0803`, median `0.0874`). This is stronger evidence of genuine short-horizon order-flow structure, not merely the close: pre-20:00 IC was `0.0832` versus post-20:00 `0.0763`. SPY IC rose to `0.195` with mean spread only `0.144bp`; MUU IC was `0.211` but spread `6.60bp`. Nevertheless top-decile taker execution remained negative (`-3.36bp` long leg and `-3.10bp` short leg after one round-trip spread). Thus predictive signal is real and stable in-sample-forward, but execution remains the bottleneck; passive/direct execution validation is the decisive test.

## Iteration 466 — frozen hypothesis: horizon mismatch explains the execution-transfer failure (2026-12-16 21:20 UTC)

Pre-registered before the next model result: the first DeepLOB used a horizon of 20 depth events, roughly 10 seconds at the 500ms capture cadence, while passive queue outcomes are measured over 60 seconds plus cleanup. Therefore directional alignment should not be expected to transfer reliably to implementation shortfall even if 10-second prediction is real. The next experiment uses 40-step context and 120-step horizon (roughly 60 seconds) with 8-step stride. Falsifiable expectation: raw mid-price IC should fall because the prediction problem is harder, but execution-outcome transfer should improve if horizon mismatch was the main failure. If neither improves, the order-flow signal is probably not economically useful for passive execution; if both improve suspiciously, inspect for leakage or regime artifacts before believing it.

## Iteration 467 — official issuer holdings tape captured; net-asset parsing bug caught immediately (2026-12-16 21:23 UTC)

A persistent recorder now captures official Direxion daily holdings CSVs every 10 minutes for MUU/MUD, SOXL/SOXS, TMF/TMV, KORU, TSLL, NVDU/NVDD and AVL. The first parser incorrectly treated the sum of cash plus direct holdings as net assets; that is wrong for swap-funded leveraged funds because collateral assets can exceed NAV. The corrected parser infers NAV from each row's `MarketValue / HoldingsPercent`, and the repair is strongly validated internally: inferred signed total exposures now come out almost exactly at the funds' advertised targets (`MUU 2.000x`, `SOXL 3.000x`, `SOXS -3.000x`, `TMF 3.000x`, `KORU 3.000x`, `MUD -1.000x`). Current official estimates include MUU `$1.538B`, SOXL `$12.162B`, TMF `$1.821B`, SOXS `$1.263B`, KORU `$0.676B`; MUU is consistent with external `$1.57B` AUM. The first v1 row is retained as an immutable artifact but must not be used. This creates the input needed to estimate daily leverage-reset flow `L(L−1)·AUM·r` causally.

## Iteration 468 — passive execution cost reduction replicated in a larger independent sample (2026-12-16 21:27 UTC)

A 16:00–21:00 UTC validation across the 12 DeepLOB symbols produced `13,344` causal queue episodes (`2,688` test). The validation-frozen top-decile ridge implementation-shortfall policy selected `281` test episodes and mean execution savings versus immediate taker was `+1.064bp`, with moving-block bootstrap CI95 `[+0.679,+1.331]` and bootstrap probability positive `1.0`. The initial-spread-only ablation was negative (`-1.373bp`, probability positive `0.0`), so the effect is not merely wide-spread capture. This replicates the earlier independent `+0.972bp` result. Important limitation: only three informative 20-minute time blocks are present in the selected test sample, so uncertainty is still regime-limited; and this is execution-cost reduction, not standalone directional alpha. Nevertheless this is now the first twice-replicated validated ML component: a causal model can choose when passive execution is likely to beat immediate taker execution.

## Iteration 469 — frozen horizon-mismatch hypothesis tested: DeepLOB still adds no execution value (2026-12-16 21:28 UTC)

The horizon-matched experiment was completed exactly as pre-registered. At 60-second horizon, raw DeepLOB IC fell sharply to `0.0228` (versus `0.0807` at 10 seconds), confirming that the longer problem is harder. More importantly, adding either 10-second or 60-second DeepLOB predictions to queue features did not improve direct execution-outcome models. In the 10-second joined sample (`6,896` rows), queue-only test IC was `0.206` versus queue+DeepLOB `0.209`, but selected mean fell from `+1.388bp` to `+1.143bp`. In the 60-second joined sample (`4,972` rows), queue-only IC was `0.198` versus queue+DeepLOB `0.172`, and the selected queue-only policy remained tight (`+1.234bp`, CI95 `[+1.046,+1.412]`) while the DeepLOB-enhanced policy became uncertain. Conclusion: horizon mismatch was real but not the main bottleneck; current DeepLOB directional order-flow predictions are not useful incremental features for passive execution selection. The validated execution component stands on queue state, not DeepLOB.

## Iteration 470 — correction: today's MUU leverage-reset flow was much larger than first estimated (2026-12-16 21:31 UTC)

The first rebalance estimate incorrectly used only the 14:30–20:55 intraday move. The correct causal reset window starts at the prior US close. Tokenized Micron was about `$745.105` at 21:00 UTC on Dec15 and `$810.625` at 20:55 UTC on Dec16, a `+8.793%` reset-window return. With official corrected MUU net assets of `$1.538B` and `L(L−1)=2`, the mechanical rebalance-demand estimate was roughly `$270M` of same-direction buying pressure near the close. This is large enough to be a dominant market event. The last five minutes then reversed about `-1.1%` in the underlying, consistent with either flow completion, predatory positioning unwinding, or ordinary profit-taking. Any MUU dividend/activation interpretation must first control for this enormous leverage-reset event. This is exactly the kind of structural, externally validated mechanism the loop should prioritize over weak generic ML.

## Iteration 471 — first leverage-reset diagnostic falsifies naive continuation (2026-12-16 21:36 UTC)

Using corrected official holdings, the 20:30 UTC same-day reset-pressure estimates were all buy-side: MU `$257M`, GOOGL `$25M`, NVDA `$19M`, AMD `$13M`, TSLA `$12M`, MRVL `$7M` (Direxion-only lower bound). Yet tokenized underlyings mostly fell from 20:30 to the 21:00 close: MU `-45bp`, AMD `-77bp`, NVDA `-40bp`, MRVL `-82bp`, GOOGL `-16bp`, TSLA `-93bp`. MU/AMD/NVDA/MRVL rose slightly into 20:55 then dropped sharply in the final five minutes. Therefore the naive “large positive rebalance demand means buy into the close” hypothesis is falsified in the first diagnostic. A more plausible mechanism is earlier front-running followed by liquidation/unwind near the close, or a broader market close-sale confound. The forward experiment must therefore test timing and reversal structure, not just sign-directed continuation.

## Iteration 472 — external literature discipline: rebalance flow is real, front-running is usually not alpha (2026-12-16 21:40 UTC)

External research strongly supports the mechanism but not the naive trade. Brøgger's leveraged-VIX study finds predictable daily rebalancing has economically significant late-day price impact, partly reversing over the next trading day and imposing roughly `2.4%` annual implicit cost on leveraged-product investors; however, larger/more predictable flows have smaller per-unit impact and trading ahead of the flow is **not profitable after transaction costs**. A 2024 survey similarly concludes there is no documented evidence that predictable leveraged-ETF rebalancing yields significant abnormal front-running returns. Therefore the correct hypothesis is not “copy the flow”; it is either (a) liquidity provision/opposite-side execution with strict adverse-selection controls, or (b) use reset flow as a confound/risk filter for other structural signals. This literature sharply weakens the naive alpha case while making the mechanism more important as a causal control.

## Iteration 473 — leverage-reset forward measurement is now pre-registered and automated (2026-12-16 21:45 UTC)

Starting next trading day, reset-pressure estimates will be frozen causally at `20:30`, `20:45`, and `20:55` UTC using only issuer holdings snapshots captured before each evaluation time. This is deliberately a measurement experiment, not a front-running trading policy: external literature says the flow is real but naive front-running is generally not profitable after costs. The forward data will test three precise mechanisms: same-direction late-close continuation, opposite-side liquidity-compensation/reversal, and use of reset pressure as a confound control for other signals. Because issuer holdings are captured every 10 minutes and the estimator appends immutable hashed rows, tomorrow's results cannot be retrofitted.

## Iteration 474 — official ProShares holdings tape captured; TQQQ/SQQQ reset and income inputs improve (2026-12-16 21:49 UTC)

A second issuer tape now captures official ProShares daily holdings for TQQQ, SQQQ and UVXY every 10 minutes. The parser is internally validated by exact leverage reconstruction: signed exposure divided by target leverage is `+3.000x` for TQQQ, `-3.000x` for SQQQ and `+1.500x` for UVXY. Current inferred net assets are TQQQ `$21.217B`, SQQQ `$1.695B`, UVXY `$0.206B`. This is a major upgrade over stale annual/N-PORT asset estimates and means distribution-income and leverage-reset models can use current fund scale, cash/collateral composition, direct equity, futures and swap exposure. For reset pressure, coefficients are large: TQQQ `L(L−1)=6` implies about `$1.27B` same-direction flow per `1%` Nasdaq move, and SQQQ `L(L−1)=12` adds about `$203M` per `1%`, before other issuers. This is structurally important even if naive front-running is not alpha.

## Iteration 475 — official exclusion list expands the leveraged-distribution universe (2026-12-16 21:53 UTC)

The official dividend-adjustment methodology confirms leveraged ETFs are excluded from Special Dividend Funding and gives the exact excluded perpetual list: MUU, TSLL, SOXL, KORU, TMF, TQQQ, SOXS, TZA, SQQQ, TBT, NVDU, NVDL, UVXY, MSTU, SNXX, MVLL, ANUU, ANDD, INTW, DAMD, AMDL, SKDD, SKUU, RAMU and two CSOP Korea leveraged contracts. This is the central asymmetry: the tokenized share can receive a distribution multiplier while the short leveraged-ETP hedge does not symmetrically pay special dividend funding. Capture has now expanded beyond the original leveraged symbols to include NVDU/NVDL, MSTU, ANUU/ANDD, DAMD/AMDL, RAMU, TZA and TBT in a separate raw stream. This enlarges the forward corporate-action universe, but does not yet validate the edge.

## Iteration 476 — correction: the replicated execution effect is not validated for liquid symbols (2026-12-16 21:58 UTC)

A necessary cross-sectional audit weakens iteration 468 materially. The `+1.064bp` selected mean was concentrated in illiquid/wide symbols: SNXX averaged `+3.571bp` over 58 episodes and MUU `+4.006bp` over 13, while SOXL averaged `-0.417bp` over 66 and SPY `-0.189bp` over 41. Excluding SNXX drops the mean to `+0.412bp`; excluding SNXX and MUU drops it to `+0.189bp`; in the liquid/high-quality subset the selected policy is negative (`-0.252bp`, CI95 `[-0.373,-0.185]`). Therefore the execution model is **not yet a validated general execution-cost-reduction component**. It may still have value in wide/illiquid instruments, but capacity and hidden-queue risk are precisely worst there. This is a major falsification and overrides the earlier positive interpretation.

## Iteration 477 — capacity weighting falsifies the execution effect economically (2026-12-16 22:02 UTC)

A second necessary correction goes beyond symbol composition. Equal-episode bp means are not economic PnL because a bp in a `$100` queue is not worth the same as a bp in a `$100,000` queue. Weighting selected episodes by visible `queue_ahead_notional` flips the mean from `+1.064bp` equal-weighted to `-0.325bp` capacity-weighted. The negative result is concentrated in the largest queues: the top quartile of visible queue capacity (median about `$88k`) averaged `-0.512bp`, while smaller queues looked better. In the liquid subset, capacity-weighted mean was `-0.720bp`. This is exactly the adverse-selection/queue-position tradeoff predicted by market-making literature: deep queues are easier to monetize in notional but more toxic. Therefore passive execution ML is currently falsified as a scalable economic edge, not merely unproven. Future work must optimize dollar-capacity-weighted implementation shortfall, not equal-episode bp.

## Iteration 478 — correction: ProShares net assets and exposure were understated by excluding direct equity (2026-12-16 22:07 UTC)

Devin Review correctly exposed a material accounting error in the new official holdings recorder. ProShares direct index constituents report market value but leave the derivative exposure column blank, so the first parser omitted them from exposure. Worse, inferring net assets as `signed exposure / target leverage` was circular and therefore appeared to validate target leverage by construction. The corrected parser separately computes net assets as the sum of the issuer's market-value column (including the negative `Net Other Assets` balancing row), counts direct constituent equities as benchmark exposure, and excludes ProShares Genius money-market collateral from exposure/equity. Live validation now reconstructs target leverage non-circularly: TQQQ net assets are about `$26.826b` with signed exposure ratio `3.0000`; SQQQ about `$1.695b` at `-3.0000`; UVXY about `$0.171b` at `1.5002`. This materially changes reset-flow estimates — TQQQ was roughly 26% understated before — and all future recorder rows use the corrected schema. Review findings are fixed in [PR #25](https://github.com/rexonce/marketzero/pull/25) commits `aa1c9d1` and `5575c62`; full tests exit 0.

## Iteration 479 — capacity-aware execution hypothesis frozen before the hour-21 forward test (2026-12-16 21:54 UTC)

The execution failure was converted into a sharper hypothesis rather than abandoned. Diagnostics show a structural tradeoff: passive execution is negative in tight-spread/deep-queue conditions, but potentially positive in wide-spread/low-queue conditions. A pre-registered capacity-aware ridge was frozen before hour 21 closes: train only on hours 16–19, raw visible queue-notional sample weights, alpha `10`, validation top-decile threshold `1.0251767`, no use of hour 21. Development diagnostics were positive in validation (`+1.439bp` capacity-weighted) and hour 20 (`+1.607bp`), but hour 20 is only one development block and remains insufficient evidence. The frozen forward test is hour 21 (`21:00–22:00 UTC`); primary acceptance requires positive capacity-weighted savings with a moving-block CI excluding zero, plus concentration checks. Freeze hash `3c0f5a6f3fe70d691eb62dcc3777633c9394eb0bfdc89351c21bb2788f283641`. This is exactly the correct loop: falsify, reformulate the economic objective, freeze, then test forward.

## Iteration 480 — external execution literature explains the failure mode and defines the next model class (2026-12-16 21:58 UTC)

External microstructure research now directly constrains the execution redesign. Moallemi and Yuan's queue-position model shows that adverse-selection cost increases with queue position and that order value has both a static spread/adverse-selection component and a dynamic optionality component. Kwan and Philip's 2025 machine-learning limit-order study finds that orders are more valuable near the front of the queue with a large queue behind them, and that the cancel/replace option contributes about 19% of total expected order value. Deep reinforcement-learning crypto execution work likewise finds queue imbalance and liquidity-cost features central, but optimizes implementation shortfall dynamically rather than predicting a fixed passive fill. This explains why our static end-of-visible-queue probe is structurally handicapped: it measures the most adverse-selected queue position and denies the cancel option. The correct next model is therefore not a bigger fill classifier; it is a causal dynamic execution policy with cancel/reprice actions, capacity-weighted implementation-shortfall rewards, and forward-only evaluation. The frozen hour-21 test remains useful as a static-policy benchmark, not as proof of tradable alpha.

## Iteration 481 — correction and upgrade: reset pressure must use the real underlying, not tokenized leveraged-ETF quotes (2026-12-16 ~21:56 UTC)

A conceptual audit invalidated the first reset estimator's inputs even when some numerical outputs looked plausible. `MUUSDT` is the tokenized leveraged ETF/bStock instrument, not Micron common stock; Direxion MUU rebalances according to the actual underlying `MU`. The same representation error applied to AMD, MRVL, GOOGL, TSLA, NVDA, MSFT, and AVGO funds. A corrected estimator now uses actual Yahoo minute closes for the underlying equities. At the 2026-12-16 regular close, covered reset-pressure estimates were approximately: MU `+$246.0m` buy after a `+780bp` underlying move, TSLA `-$41.7m` sell after `-73bp`, GOOGL `+$23.0m` buy, NVDA `+$17.7m` buy, AVGO `+$14.3m` buy, AMD `+$11.7m` buy, MRVL `+$6.0m` buy, and MSFT approximately flat. Relative to the final 30 minutes of dollar volume, however, even the largest MU estimate is only about `7.6%` of volume; most others are below `1%`. This does **not** validate front-running. It is a confound-control/liquidity measurement upgrade and corrects a category error before it could contaminate causal inference.

## Iteration 482 — corrected close diagnostic again falsifies naive leverage-reset continuation (2026-12-16 ~21:57 UTC)

Using actual underlying prices, the diagnostic is now much sharper. MU's estimated covered buy pressure rose from about `$257m` at 20:30 to `$276m` at 20:55 because the underlying kept rising; nevertheless MU fell about `86bp` from 20:55 to the 21:00 close. AMD, MRVL, and AVGO likewise fell roughly `77–87bp` in those final five minutes despite positive estimated buy pressure, while NVDA fell about `76bp`. Broad end-of-day reversal dominated the mechanical sign. This independently reproduces the earlier falsification with correct inputs: predictable leveraged-reset direction is not sufficient for profitable continuation, consistent with the external literature. The correct role of this estimator is confound control, liquidity provision research, or fixed-point impact modeling — not directional copying.

## Iteration 483 — market-session calendar is a structural defense around the 01:00 UTC events (2026-12-16 ~22:03 UTC)

The live Binance RWA market-status tape reveals a critical operational fact missed by the first race design: the tokenized-stock market is not continuously tradable around 01:00 UTC. It transitions from postmarket `openState=true` to a paused break at `00:59`, reopening only at `01:05`. This is not unique to MUU; it is the venue-wide RWA session calendar. Earlier session transitions show the same pattern (`regular` paused `20:59–21:01`, premarket/overnight breaks). Therefore both the CRM snapshot at `01:00` and the MUU multiplier activation at `01:00` occur inside a no-trading window. This is a structural anti-race defense: even if entitlement or price discontinuities exist, the first executable spot reaction is delayed until about `01:05`. The frozen CRM/MUU tests remain valuable because they will measure exactly this constraint, but future snapshot-race scanners must join corporate-action timestamps to venue session calendars before treating millisecond race evidence as executable.

## Iteration 484 — forward test falsifies the capacity-aware static execution model (2026-12-16 ~22:05 UTC)

The pre-registered hour-21 forward test failed cleanly. Across 4,850 forward episodes, the frozen capacity-weighted ridge selected 493 (coverage `10.16%`). Selected performance was `-0.300bp` equal-weighted and `-1.281bp` capacity-weighted, with capacity-proxy savings `-$721`; the 10-minute moving-block CI was `[-4.486,+0.463]` and bootstrap probability positive only `0.094`. Concentration remained important: SNXX was positive (`+2.194bp` capacity-weighted on about `$247k` visible queue), but SOXL dominated capacity and was negative (`-1.547bp` on about `$3.45m`), while UVXY/KORU/MRVL/AMD were worse. This is a real forward falsification, not a backtest caveat. Static passive execution ML is therefore rejected as an alpha component. The next execution model must be dynamic cancel/reprice implementation-shortfall control, as indicated by the literature, and must be validated forward hour-by-hour before any use.

## Iteration 485 — reopen-race measurement frozen before the 01:00 events (2026-12-16 ~22:06 UTC)

Because the venue pause makes the original millisecond arms untradable, a separate measurement-only experiment is now frozen before the event: compare CRM (snapshot event), MUU (multiplier activation), and SPY (control) from the `00:59` pre-close reference through fixed offsets after the `01:05` reopening. Metrics include first post-reopen trade delay, spot/perp mid changes, basis, depth imbalance, `$1000` visible exit completeness, and race execution return before credit. Freeze hash `427f42417ad33547730652463bc242bd19abb692204491fc282e1939b9b93374`. This does not alter any frozen entry; it upgrades the experiment from a technically impossible millisecond race to the executable question: does the race reappear when the market reopens?

## Iteration 486 — official MUU notice distinguishes three different “conversion” gates (2026-12-16 ~22:08 UTC)

The full official Binance announcement sharpens the operational map. Three things are different: (1) MUUB/USDT spot trading remains available; (2) the 1:1 token conversion service between MUU and MUUB is explicitly **not affected**; (3) Binance Convert instant conversion of MUUB and associated pairs pauses at `2026-12-17 00:00 UTC`, alongside on-chain deposits/withdrawals. This means the seam cannot be reduced to “all conversion closes.” The key open variable is whether the unaffected MUU/MUUB 1:1 service creates user-transferable post-record MUUB inventory or only routes through issuer/Binance operational custody. Chain evidence so far still shows no meaningful post-record migration to unlabeled self-custody wallets: unlabeled float remains about `1,720.598` raw units while hotwallet inventory is `142,182.387` and total supply `206,818.594`. Thus the mechanical channel is theoretically open but operationally unused or inaccessible so far.

## Iteration 487 — tax-law research strengthens the no-withholding prior for MUU (2026-12-16 ~22:09 UTC)

External primary-source tax research confirms the earlier legal inference. IRC §871(k)(2) exempts properly reported short-term capital gain dividends of a regulated investment company from chapter-3 tax for nonresident aliens, except when the alien is taxable on effectively connected income. IRS Publication 515 and Revenue Ruling 2005-31 describe the same reporting framework. Because the issuer's MUU notice classifies the entire `$0.49981` distribution as short-term capital gain and reports zero ordinary income, the base-case legal expectation is no 30% withholding for foreign holders, absent entity-specific facts or operator deductions. Thus the main empirical discriminator tonight is no-withholding/no-dilution around `314–327bp` versus no-withholding/global-dilution around `214bp`; the withholding scenarios around `150–229bp` are less legally plausible but remain necessary because Binance says “if any” and may deduct fees/costs.

## Iteration 488 — official CRM/SPY notice confirms the ordinary-equity seam is deliberately closed harder than MUU (2026-12-16 ~22:10 UTC)

The full official batch announcement establishes an important cross-event asymmetry. For CRM, both the CRM/CRMB 1:1 token conversion service and on-chain deposits/withdrawals suspend at `2026-12-17 00:00 UTC`; the same happens for SPY one day later. For the earlier ordinary equity/ETF batch, conversion likewise closed one hour before snapshot. By contrast, the MUU notice explicitly says the MUU/MUUB 1:1 token conversion service is **not affected**, even though deposits/withdrawals and Binance Convert pause. This strengthens the leveraged-distribution hypothesis as a unique operational seam rather than a generic corporate-action effect. It also means CRM/SPY are controls for ordinary cash-dividend treatment under a tightly closed conversion gate, while MUU is the sharper test of what happens when that gate remains open after the record date.


## Iteration 489 — correction: several iteration timestamps were corrected (2026-12-16 22:11 UTC)

A timestamp audit found that iterations 481–488 had manually written clock times ahead of the actual VM clock because event target times were mentally confused with current time. The content and causal ordering are unchanged, but the headings have been corrected to approximate UTC times. This is a process error; future report entries should read the clock immediately before writing rather than using anticipated event times.

## Iteration 490 — CRM visible depth is extremely asymmetric and economically unfavorable before the freeze (2026-12-16 22:13 UTC)

Pre-freeze CRM order-book analysis shows a severe liquidity asymmetry. Top-five visible ask depth repeatedly reached `$5k–10k`, while bid depth often stayed below `$300`; at 22:12 the spread alone was about `12.7bp`. Thus a `$1000` spot purchase can sometimes be visible-fillable, but the same size cannot be visibly sold without walking far beyond the captured book. Combined with the pre-registered roundtrip fee burden (~`28bp`) and a forecast net dividend increment of only ~`19.4bp`, the CRM race is economically negative before any exit slippage. The frozen entry is still useful as measurement because the policy deliberately separates execution race PnL from credit, but it is not a positive-expected-value trading candidate. This is another capacity/liquidity falsification layer: snapshot premium evidence does not imply implementable alpha.

## Iteration 491 — official equity-perp dividend procedure adds a second anti-race gate (2026-12-16 22:15 UTC)

Binance's official Equity Perpetual Futures dividend methodology shows why ordinary snapshot races are tightly constrained. For US equities, the funding interval changes at 15:30 ET on `ex_date - 1`, the contract enters reduce-only mode at 19:30 ET (`00:30 UTC` in winter), and Special Dividend Funding executes at 20:00 ET (`01:00 UTC`) immediately after standard funding. Shorts pay longs based on position value at that exact time. Thus a CRM/SPY hedge entered at 22:55 UTC is already exposed to special funding, cannot be newly opened after `00:30 UTC`, and the spot market is paused `00:59–01:05`. This is a coordinated state-transition defense across funding, reduce-only mode, and spot session timing. It further invalidates naive ordinary-dividend capture. The leveraged-ETF exclusion from Special Dividend Funding remains the central asymmetry, but that exclusion is economically justified only if leveraged distributions are not treated as ordinary cash dividends in the perp index methodology.

## Iteration 492 — first causal dynamic cancel/execute simulator: optionality truncates tails but simple rules do not yet create edge (2026-12-16 22:23 UTC)

A new research prototype replays passive must-execute episodes with one-depth-row decision latency and allows cancellation into the visible aggressive quote. Static replay consistency is close to the prior validated simulator, so the framework is usable for controlled iteration. Across SOXL hours 16–21 (`1390` overlapping probe-side episodes), the no-cancel mean was `-0.347bp` with standard deviation `11.54bp`. Simple hand-crafted cancellation rules did not validate economically: the best overall rule (`take2`) averaged only `-0.071bp`, while `stop2` averaged `-0.223bp` but reduced dispersion to `4.06bp`. The hour-21 ranking (`imbstop10` best) was inconsistent with prior hours, a classic regime/overfit warning. The correct interpretation is narrow but important: cancel optionality mainly truncates rare adverse tails; it is not automatically positive alpha. The next iteration must use counterfactual decision rows and fitted stopping/execution control rather than hand-selected thresholds.

## Iteration 493 — leveraged-reset measurement is economically large but must be causally frozen from prior holdings (2026-12-16 22:33 UTC)

The corrected actual-underlying estimator shows economically large concentrated reset demand in today's semiconductor rally: at 20:55 UTC estimated same-direction buy demand was about `$12.8m` for AMD, `$18.5m` for AVGO, `$24.2m` for GOOGL, and `$6.8m` for MRVL across covered single-stock leveraged/inverse funds. This is much larger than typical tokenized-market capacity and therefore important as an external underlying-market liquidity/confound signal. However, the first reconstructed rows are explicitly marked `retrospective_or_same_day_holdings_approximation=True` because they used holdings captured at 21:49 UTC for earlier intraday estimates. That is acceptable for diagnostics but not for a trading signal. The next iteration must freeze the latest available official holdings before the estimation window and never use same-day post-close updates retrospectively. External literature remains skeptical: leveraged-ETF rebalancing is statistically associated with late-day returns/volatility, but broad evidence does not support reliably exploitable price impact after costs. The plausible use is therefore liquidity/confound control first, not naive front-running.

## Iteration 494 — counterfactual execution control has high oracle upside but no validated causal stopping edge yet (2026-12-16 22:35 UTC)

Counterfactual decision rows now measure what would have happened if the passive order were canceled into the next visible aggressive quote, while conservatively letting a passive fill win if it occurs before cancellation becomes effective. Across SOXL hours 16–21, the perfect-information oracle could improve never-cancel execution by about `3.04bp` per episode, but that improvement is concentrated in only ~`13.7%` of episodes and is an upper bound, not attainable alpha. A causal ridge stopping model using queue distance, depth imbalance, spread, elapsed time, and causal trade-aggression context showed weak real-time predictability (validation correlation ~`0.11`). In expanding-hour tests at a prechosen exploratory 2bp margin, mean improvement was `-0.41bp` in hour 19, `+0.16bp` in hour 20, and `+0.23bp` in hour 21; pooled mean was approximately zero (`-0.01bp`, block CI about `[-0.42,+0.40]`). Simple order-distance stop-loss rules generally hurt because they lock in losses after the adverse move has already occurred. This is an important negative result: execution cancellation is a difficult optimal-stopping problem, not a trivial stop-loss enhancement. A small forward experiment can still be frozen, but only as measurement, not as validated edge.

## Iteration 495 — dynamic execution policy frozen forward despite weak evidence, explicitly as measurement (2026-12-16 22:36 UTC)

Before the 23:00 UTC forward hour, a simple standardized-ridge stopping policy was immutably frozen for SOXL perpetual execution replay. Hash: `b6518a62e01661a93fb5abd3edd17105899fb7995379c883b19c8e2a7ad98a70`. It uses 43 causal features (queue distance, spread/depth imbalance, order-book state, signed mid returns, and receive-time-causal trade aggression) and cancels into the next visible aggressive quote only when predicted continuation advantage is below `-2bp`. The freeze is not a validation claim: expanding-window evidence was approximately zero on average. Its purpose is to create a clean prospective dataset comparing dynamic cancellation with the never-cancel control using predeclared paired implementation-shortfall metrics. Evaluation is scheduled after the forward hour and remains research-only.

## Iteration 496 — pre-event basis still does not price the corporate-action credit (2026-12-16 22:38 UTC)

At approximately 22:37 UTC, spot-minus-perp basis remained small relative to the event credits: MUUB/MUU about `-6.4bp` versus possible multiplier credit around `150–320bp`; CRMB/CRM about `-8.3bp` versus forecast net ordinary dividend increment ~`19.4bp`; SPYB/SPY about `-1.4bp` versus trailing proxy ~`19.0bp`. Visible CRM depth improved compared with the earlier check (roughly `$5.6k` bid versus `$9.3k` ask top-five notional), confirming that the earlier liquidity snapshot was time-varying rather than a fixed capacity bound. The small MUU basis is important forward evidence: either the market does not believe post-record units will receive unadjusted global credit, or the seam remains unrecognized/operationally inaccessible. Tonight's chain multiplier and Delivery-in behavior will discriminate those hypotheses.

## Iteration 497 — the next major structural test is the December 29 leveraged-ETF income distribution, not CRM/SPY (2026-12-16 22:43 UTC)

Official Direxion distribution information confirms the current capital-gain cycle (`ex/record 2026-12-10`, `pay 2026-12-17`, including MUU `$0.49981` short-term capital gain) and a separate income-distribution cycle with `ex/record 2026-12-29`, payment `2027-01-06`; exact amounts will be published after US market close on December 28. That timing is important: the exact issuer amount should be public before the pre-snapshot Binance decision window, allowing a fully causal exact-amount forward policy rather than relying only on structural forecasts. CRM/SPY are mechanism controls because ordinary equity-perp shorts pay Special Dividend Funding and costs exceed the small expected credit. The leveraged-ETF income events are economically more important because leveraged ETF perpetuals are officially excluded from Special Dividend Funding; whether that creates executable alpha depends on conversion gates, multiplier mechanics, depth, and operator adjustment, all of which must be measured rather than assumed.

## Iteration 498 — ProShares creates an even earlier high-value test on December 23 (2026-12-16 22:45 UTC)

Official ProShares scheduling shows fourth-quarter distributions with `ex/record 2026-12-23`, payable `2026-12-30`; final income amounts are expected after US market close on December 22, several hours before Binance's `01:00 UTC` December 23 snapshot/funding boundary. ProShares' published year-end capital-gain estimates do **not** include TQQQ/SQQQ/UVXY, so their relevant forward test is primarily income/financing yield rather than capital gains. This is earlier than the Direxion December 29 cohort and economically important because SQQQ historically has high inverse-leveraged financing/collateral income. The causal pipeline must therefore capture the exact issuer announcement on December 22, freeze basis/depth before the decision boundary, and separately verify conversion gates, multiplier activation, perp funding exclusion, and exit liquidity. This is a concrete forward research calendar, not a claim of alpha.

## Iteration 499 — tax treatment must become component-aware, but tonight decides the operator rule (2026-12-16 22:48 UTC)

Tax research now supports a sharper distinction: ordinary RIC income dividends are generally subject to 30% foreign withholding, while properly reported short-term capital-gain dividends are exempt under IRC §871(k), and long-term capital-gain dividends are generally not FDAP withholding income either. Thus the correct structural model is not `70% × total distribution` universally; it is closer to `70% × ordinary income + potentially 100% × capital-gain components`, subject to operator behavior. The current policy conservatively applies 70% to everything, which is appropriate until evidence decides otherwise but likely underestimates capital-gain events. Tonight's MUU adjustment is a direct operator-rule test because MUU is explicitly `100%` short-term capital gain: roughly `150bp` implies withholding plus current-supply dilution, `214bp` gross with dilution, `224bp` withheld without dilution, and `320bp` gross without dilution using the 22:36 causal input. After tonight, future ProShares/Direxion policies should become component-aware rather than using one blunt tax scalar.

## Iteration 500 — official September notice confirms the leveraged snapshot seam is structurally open even with conversion closed (2026-12-16 22:50 UTC)

Binance's official SOXL September distribution notice states that eligibility was fixed at the `2026-09-22 00:00 UTC` snapshot, while SOXLB deposits, withdrawals, and 1:1 conversion were suspended from `2026-09-21 23:30 UTC`; trading itself was not affected. This is crucial: conversion closure does **not** eliminate the snapshot race, because a user can already hold or buy the bStock before the snapshot, have eligibility locked in at `00:00`, and then sell immediately afterward. The venue-wide `00:59–01:05` pause does not cover a `00:00` leveraged snapshot. Together with the official exclusion of leveraged ETF perpetuals from Special Dividend Funding, this creates a coherent structural hypothesis: long bStock / short leveraged perp before the snapshot may receive multiplier credit without paying the ordinary equity-perp dividend funding offset. This is still not validated alpha because execution queue capacity, adverse selection, exact net amount, operator adjustments, and exit liquidity remain binding. But it is now the clearest repeatable mechanism candidate the system has found, and the December 23 ProShares plus December 29 Direxion events are the correct forward tests.

## Iteration 501 — current forward economics make SQQQ/SOXS the first credible positive structural candidates, still unproven (2026-12-16 22:52 UTC)

A quick causal visible-quote screen using current top-of-book spreads, frozen ensemble net70 forecasts, the pre-registered `28bp` roundtrip fee assumption, `10bp` safety margin, and no credit for positive basis gives approximate simple expected edges of `+46.9bp` for SQQQ and `+22.3bp` for SOXS. TMF is roughly breakeven (`+1.9bp`), while KORU/MUU/TQQQ/SOXL are negative under current forecasts and visible spreads. This is **not yet validated alpha**: it excludes market movement, queue/adverse selection, depth impact, operator adjustment, exact amount uncertainty, and exit liquidity. But unlike prior ML signals, the positive result survives a conservative fixed-cost decomposition because it is driven by a structural legal/venue asymmetry rather than prediction. The correct next step is the already instrumented exact-amount forward freeze for the December 23/29 events.

## Iteration 502 — CRM forward race entry frozen exactly, and its economics are deliberately unfavorable (2026-12-16 22:56 UTC)

The CRM snapshot-race entry was frozen at `2026-12-16T22:55:00Z` with sha256 `09cdb351d7a293229f7b8407f080eafefd5bb59072cfb01c7cc38340f95fb9cc`. A `$1000` marketable spot buy would have swept five levels to VWAP `157.3718` versus mid `157.075` (`18.89bp` entry impact), while the matching `$997.57` perpetual short swept eight bid levels for `6.77bp` impact. Thus visible entry cost alone was about `25.66bp`, already above the frozen forecast net increment of `19.38bp` before fees, exit impact, and ordinary-equity special dividend funding. This confirms CRM is a mechanism/control measurement rather than an economically attractive trade. The pre-registered exits remain fixed at `+1,+2,+5,+10,+20,+30,+60,+120` seconds after `2026-12-17T01:00Z`; no ex-post best-exit selection is allowed.

## Iteration 503 — CRM/SPY are structurally impaired controls because their snapshot occurs inside the trading pause (2026-12-16 22:59 UTC)

The Binance notice confirms CRMB/SPYB eligibility snapshots at `01:00 UTC`, with transfer pauses beginning at `00:00 UTC` and spot trading otherwise continuing. However Binance's RWA session calendar has a regular postmarket close/reopen gap around `00:59–01:05 UTC`. Therefore CRM and SPY do **not** provide a clean immediate snapshot-race test: the fixed `+1` through `+120` second exits all occur inside the no-trading pause. Their main value is measuring reopen pricing and queue behavior after `01:05`, not millisecond race execution. This further strengthens the importance of leveraged ETF distributions whose snapshots occur at `00:00 UTC`, before the pause, where September evidence shows live sub-second trading. The structural candidates are therefore not merely higher-yielding; they occupy a more favorable venue-state position.

## Iteration 504 — full visible-depth screen still leaves SQQQ/SOXS positive, unlike most prior signals (2026-12-16 23:01 UTC)

Adding visible `$1000` depth impact on both spot and perpetual legs to the quick screen changes the approximate conservative cost to `55.5bp` for SQQQ and `49.6bp` for SOXS. Under frozen ensemble net70 forecasts, simple expected edges remain positive at about `+48.4bp` for SQQQ and `+22.4bp` for SOXS. TMF turns negative (`-11.8bp`) once spot depth is included; KORU/MUU/TQQQ/SOXL remain clearly negative. This is the strongest pre-cost structural candidate set so far, but it is still only a forward hypothesis: exact issuer amounts may differ, visible depth can vanish, race/adverse selection can dominate, and operator treatment is untested for the next cohort. No live-trading authorization or validated edge is implied.

## Iteration 505 — 23:00 pre-suspension evidence rejects fungible arbitrage recognition and supports segmentation/operational interference (2026-12-16 23:02 UTC)

At `2026-12-16T23:00Z`, MUUB spot mid was about `15.645` and MUU perpetual mid `15.655`, so basis was only `+6.39bp` (perp over spot), far from the pre-registered `<-100bp` fungible-arbitrage signature and inside the `±25bp` segmentation band despite a possible `>200bp` multiplier credit. Visible spot depth deteriorated sharply: total displayed ask20 was only about `$8.4k` versus `$108k` in the frozen morning capacity evidence, while bid20 was about `$19.0k`; a `$1000` spot sweep implied roughly `10.4bp` buy impact and `8.6bp` sell impact versus mid before fees. This was not evidence of informed spot demand: 22:00–23:00 UTC spot volume was only about `$14.7k` with net aggressive **selling** of `$5.7k`, while perpetual volume was about `$922k` with net aggressive buying of `$42.2k`. On-chain, total raw supply rose to `206,818.594` from `205,839.626` four hours earlier (`+978.968` minted, no burn yet in the 23:20–23:55 window), but unlabeled external supply stayed essentially fixed at `1,720.598`; unlabeled inflows and outflows were both zero. Post-record cohort refresh found zero labeled-to-unlabeled migration and at most `2.619` raw units of post-record inventory retained in unlabeled wallets. Contract state remained unpaused with mint/burn enabled and no pending multiplier (`multiplier_effective_at=0`). External venue prices were broadly aligned around `$15.65–15.71`, but deposits/withdrawals were offline at the monitored venues. Falsification-first conclusion: the evidence does **not** support fungible arbitrage pricing; it supports market segmentation/no recognition, with additional operational-interference risk from issuer-controlled inventory and evaporating displayed liquidity. The activation outcome still must distinguish operator adjustment, dilution, and tax treatment.

## Iteration 506 — reopen-race measurement bug fixed before first use (2026-12-16 23:08 UTC)

Audit of the untested reopen-race analyzer found that its tape filters searched compact JSON (`"symbol":"CRM"`) while the recorder writes standard spaced JSON (`"symbol": "CRM"`), so the analyzer would have silently produced empty measurements after the 01:05 UTC reopening. The filter was corrected and the script syntax-checked before event data arrived. This is tooling hardening only; it does not alter any freeze or create alpha evidence.

## Iteration 507 — frozen operator-reconciliation prediction was validated, but post-freeze minting leaves a residual seam (2026-12-16 23:38 UTC)

At `23:21:04Z`, `56,844.70764061` MUUB raw units moved from the hotwallet to the redemption wallet and at `23:27:35Z` exactly the same amount was burned. This almost perfectly matched the immutable pre-burn forecast: actual/frozen neutralizing proxy ratio `1.0145`. Operator-labeled balances fell by exactly the burned amount and unlabeled external supply was unchanged, so this was inventory reconciliation rather than user withdrawal. Final pre-activation supply at `23:36Z` was `149,973.88675`, still `1.08331×` the record-date supply (`138,440.47122`), leaving residual post-record inflation of `11,533.41553` raw units. That residual approximately equals supply minted after the 15:31 freeze: the operator reconciled the freeze-time excess but not later inventory. The final discriminant scenarios are now sharper: gross/no-dilution `320.85bp`, withheld30/no-dilution `224.60bp`, gross/final-supply dilution `296.18bp`, withheld30/final-supply dilution `207.33bp` using the 23:36 market reference. Interpretation: strong evidence for active operator reconciliation, but not complete neutralization. The exact multiplier must now decide whether residual post-record inventory is excluded off-chain, over-credited mechanically, or diluted through the global calculation.

## Iteration 508 — targeted entitlement burn hypothesis is falsified; broad operator reconciliation is confirmed (2026-12-16 23:39 UTC)

The focused reconciliation check distinguishes two hypotheses cleanly. No targeted burn near `1,664` raw units occurred. Instead, a broad operational burn of `56,844.70764061` units occurred at `23:27:35Z`. Final supply `149,973.88674971` is `+11,533.41553284` (`+8.33%`) versus record supply `138,440.47121687`, but `-36,679.35359377` (`-19.65%`) versus the reference supply `186,653.24034348`. The hotwallet fell by exactly the burn amount (`142,182.38659469 → 85,337.67895408`); unlabeled external supply stayed fixed near `1,720.598`. Thus the operator actively removes inventory, but small targeted entitlement correction is not the mechanism. For the dilution discriminant, the relevant final denominator is `149,973.88674971` unless another pre-activation burn/mint occurs; residual post-record inflation remains economically material.

## Iteration 509 — leveraged multiplier conversion formula is quantitatively confirmed against pre-snapshot prices (2026-12-16 23:44 UTC)

Reconstructing September archive trades shows that implied conversion prices from `70% × dividend ÷ exact multiplier increment` closely match the last pre-snapshot bStock prices: SQQQ `33.674` implied versus `33.67` observed; TQQQ `81.038` versus `81.00`; SOXS `33.844` versus `34.67`; SOXL `147.147` versus `144.63`; MUU `35.920` versus `35.63`. The small positive differences are consistent with fees/deductions or reference-price timing. This validates the ordinary-income conversion model used by the forward policy: exact issuer amount, 30% withholding haircut, and near-snapshot market price are the right causal inputs for income distributions. It does not yet validate execution capacity or alpha, but it materially strengthens the December 23/29 forward design.

## Iteration 510 — trailing-amount sensitivity isolates SOXS as the robust candidate and SQQQ as amount-sensitive (2026-12-16 23:46 UTC)

Using only last-quarter exact amounts as a conservative sensitivity, current prices, and the full visible-cost estimates from Iteration 504, approximate edges are: SOXS `+21.6bp`, SQQQ `+14.5bp`, TQQQ `-23.7bp`, SOXL `-26.2bp`. Thus SOXS remains positive even without any forecast upgrade, whereas SQQQ depends partly on the ensemble expectation that income/financing yield increased. Exact issuer amounts remain the decisive input and must override these sensitivities causally before the decision freeze. This is a risk-control refinement, not a new trade signal.

## Iteration 511 — exact archive tape adds a second discriminant: conversion-price timestamp, not just withholding/dilution (2026-12-16 23:52 UTC)

The archived MUUB tape around the December 10 snapshot is now materialized. Last pre-snapshot price was `$13.62`; first post-snapshot trade was `$13.54` at `+1.038s`; one-minute later it was near `$13.14`. Therefore the exact multiplier tonight can distinguish conversion reference timing as well as tax/dilution. If the operator uses the pre-snapshot price, undiluted expectations are approximately `366.97bp` gross or `256.88bp` after 30% withholding. If it uses the current pre-activation reference near `$15.58`, expectations fall to `320.80bp` gross or `224.56bp` net. Using post-snapshot depressed prices would imply even larger multipliers (`~380bp` gross at the one-minute price). This means the exact chain multiplier is a multidimensional forensic measurement: tax treatment, dilution denominator, and conversion-price clock. The frozen entry credit expectation `~356.7bp` is closest to a no-withholding, pre-snapshot conversion model, not the current-price model.

## Iteration 512 — last-cutoff check: no public self-custody migration before withdrawal suspension (2026-12-16 23:56 UTC)

At `23:55:46Z`, final pre-suspension supply remained `149,973.88674971` raw units, hotwallet balance `85,337.67895408`, and unlabeled external supply `1,720.59835960`; no pending multiplier was visible and the token was not paused. Since 23:00Z there were zero hotwallet-to-unlabeled withdrawals and zero labeled-to-unlabeled migrations. The only external movement was a small complex chain/aggregator path totaling repeated hops around a `0.0584` unit transfer plus a `0.0118` unit funding leg, economically negligible. The large operator inventory transfer/burn (`56,844.70764061`) remained the only material flow. With KCEX/LBank/Hotcoin transfer paths already offline, there is no evidence of a public last-minute race to self-custody. Implication: if post-record inventory receives credit tonight, it is concentrated inside operator/custody-controlled balances rather than broadly monetizable public float; if the credit is adjusted away, that is consistent with observed operational control. The activation multiplier remains decisive.

## Iteration 513 — pre-event evaluator falsification caught an amendment-selection bug before first use (2026-12-17 00:02 UTC)

Audit before the CRM event found that the forward evaluator read the last JSONL row as the entry. Because the immutable cost-policy amendment was appended after the actual freeze, the evaluator would have evaluated the amendment rather than the frozen entry and failed closed for the wrong reason. The evaluator now explicitly selects the latest row with `status=frozen_entry`, attaches matching amendments as metadata, and has a regression test. This is exactly the desired closed-loop behavior: measurement infrastructure itself is falsified before it can corrupt the event result. Fix pushed on PR #32.

## Iteration 514 — September basis reconstruction supports the leveraged-exclusion hypothesis but shows noisy execution measurement (2026-12-17 early pre-activation UTC; clock label corrected)

Minute-paired archive reconstruction around the September leveraged distributions shows no evidence that the bStock spot/perp basis fully priced the upcoming multiplier credit. SOXS credit was `90.26bp`, while median basis was near `0bp` before the snapshot and only about `+5.9bp` in the 15–120 minutes after activation. SQQQ credit was `98.41bp`, while sparse pre-activation basis was only about `+12–15bp` and post-activation windows were noisy/negative. MUU credit was `39.52bp` with basis persistently around `-5` to `-10bp`. Interpretation: the market did not capitalize the credit into spot-perp basis, so the official leveraged-perp funding exclusion may create real structural carry. However spot prints are sparse, minute pairing is noisy, and visible-depth/adverse-selection costs remain decisive. This is retrospective mechanism support, not yet forward validation.

## Iteration 515 — retrospective hedged reconstruction shows positive carry exactly where the forward screen selected it (2026-12-17 early pre-activation UTC; clock label corrected)

Using minute-median spot and futures archive prices, a matched-quantity long-bStock/short-perp position entered in the final hour before the September snapshot and exited within two hours after multiplier activation produces the following medians after the fixed `28bp` round-trip fee assumption: SOXS `+68.0bp` (100% positive across reconstructed minute pairs), SQQQ `+70.1bp` (100% positive), MUU `+11.5bp` (96.8% positive), TQQQ `-15.1bp`, SOXL `-26.6bp`. This aligns exactly with the forward screen's ranking: inverse/high-distribution funds positive, long/low-distribution funds negative. It strongly supports the leveraged-funding-exclusion mechanism. Caveats remain substantial: these are trade-print reconstructions, not executable order-book fills; liquidity impact, sparse-print staleness, queue position, capacity, funding/basis drift, and operator changes are not yet included. Therefore this is not validated alpha, but it is the strongest structural evidence so far and sharply justifies the December 23/29 forward paper tests.

## Iteration 516 — external issuer research sharply constrains when exact December amounts become knowable (2026-12-17 early pre-activation UTC; clock label corrected)

Official issuer evidence changes the causal design for the next structural test. ProShares states that fourth-quarter income distributions will be announced after the close on December 22 for the December 23 ex-date; its separate capital-gain estimate page does not list SQQQ/TQQQ/UVXY and says remaining funds are not expected to pay year-end capital-gain distributions. Direxion states that December income amounts will be available on December 28 after market close for the December 29 ex-date. Therefore exact amounts are not yet publicly knowable and may appear only hours before the Binance snapshot/decision window. The current zero-row ProShares/Direxion recorder output is expected rather than a scraper failure. This makes the ensemble forecast legitimately causal, but exact-amount capture must be low-latency after publication; it also supports treating the December distributions as ordinary income with the historical 70% net conversion prior unless final tax breakdown says otherwise.

## Iteration 517 — CRM exact multiplier precommitment validates the forecast and conversion model before activation (2026-12-17 00:10 UTC)

At `00:08:10Z`, the CRM multiplier transaction was publicly precommitted on-chain, `51m50s` before its `01:00Z` effective time. The exact increment is `19.5804196572bp`, only `+0.2020bp` from the frozen forecast `19.3783817793bp`. Moreover, `0.44 × 70% ÷ 157.30` reproduces the exact increment almost exactly, implying a conversion reference price of `$157.30`. This is a sharp causal validation of both the cash-dividend conversion formula and the public precommitmentwatchtower. It also demonstrates a repeatable information seam: exact corporate-action coefficients can be visible on-chain tens of minutes before activation. The seam does not by itself create entry eligibility for CRM because the snapshot/effective boundary is simultaneous, but it is directly relevant to delayed activation events such as MUU tonight.

## Iteration 518 — early MUU checkpoint: no midnight activation or public precommitment yet (2026-12-17 00:14 UTC)

A manual broad chain scan covering approximately the last five hours (`20:00Z` through `00:14Z`, block range `139769059–139775059`) found zero MUU `UIMultiplierUpdated` events. The 15-second priority contract reader still shows multiplier `1.0039519680686277`, no pending multiplier, no effective timestamp, and unchanged supply `149,973.88674971`. Thus there was no surprise midnight activation. The CRM precommitment was appended immutably to the exact-event artifact for preservation. MUU remains pending into the activation window; if its transaction follows September Direxion behavior, public precommitment may appear only roughly 10–20 minutes before `01:00Z`.

## Iteration 519 — pre-event evaluator correction: venue-closed activation arms cannot be scored as executable exits (2026-12-17 early pre-activation UTC; clock label corrected)

Audit before activation caught a second measurement bug: the MUU evaluation had fixed arms at `+60s` and `+300s`, but Binance RWA spot trading is officially paused from approximately `00:59Z` to `01:05Z`. Sweeping a fresh-looking book during that pause would falsely treat non-executable liquidity as a valid exit. The evaluator now reads the live RWA `open_state/reason_code` in the causal snapshot and marks closed arms as `venue_closed_non_executable` instead of scoring them; later arms remain unchanged. Regression coverage passes and the correction is on PR #25. This preserves the immutable offsets while preventing false execution evidence.

## Iteration 520 — first forward dynamic-cancellation measurement is negative; ridge stopping is falsified as edge (2026-12-17 00:19 UTC)

The frozen dynamic execution policy was evaluated on forward hour 23 using `232` episodes and `6,644` causal decision rows. Static passive execution averaged `+0.163bp`; the frozen dynamic stopping policy averaged only `+0.046bp`, a paired deterioration of `-0.117bp` with block-bootstrap interval approximately `[-0.386,+0.248]` and queue-weighted deterioration `-0.241bp`. It cancelled in `23.7%` of episodes. This is exactly why the policy was frozen as measurement-only: forward evidence does not validate dynamic cancellation as an execution edge. The evaluator initially missed the `hour` key in decision rows; that bug was fixed before scoring. A duplicate later scheduler run was disabled after the successful evaluation.

## Iteration 521 — dynamic-cancellation failure mode is timing, not lack of theoretical optionality (2026-12-17 pre-activation UTC)

Forward diagnostics decompose the negative result cleanly. Uncancelled episodes kept their static mean `+1.265bp`; cancelled episodes had static mean `-3.382bp` and dynamic mean `-3.876bp`, so the policy correctly identified toxic episodes but acted too late or at the wrong decision time, losing another `-0.494bp` on average. Oracle cancellation in those same cancelled episodes had mean potential improvement `+5.152bp`, proving large theoretical optionality remains. The failure is asymmetric: buy-side cancellation was roughly neutral/positive (`+0.137bp` first half-hour, `+0.002bp` second), while sell-side cancellation in the second half-hour caused `-0.713bp`. Next research direction is therefore not more generic stopping; it is fill-probability-aware, side/regime-conditional cancellation that predicts toxic queue consumption before it occurs. This remains research-only and currently negative.

## Iteration 522 — official Binance FAQ confirms the legal entitlement boundary and net-reinvestment design (2026-12-17 pre-activation UTC)

The official bStocks FAQ states directly: buy before the ex-date and you receive the dividend; buy on or after the ex-date and you do not. It also states that dividends are reinvested through the multiplier only after applicable withholding taxes, fees, costs, and deductions, with no cash distribution. This supports the control assumption in tonight's MUU experiment: ordinary post-record internal buyers are officially ineligible. The unresolved seam remains implementation-level: the ERC-8056 multiplier is a single global scalar over raw balances, while legal entitlement is cohort-specific. Therefore any post-record credit observed mechanically on-chain is not proof of customer entitlement unless the operator fails to perform the necessary off-chain allocation/adjustment. This is precisely the structural contradiction tonight's activation measures.

## Iteration 523 — US statutory research strengthens the no-withholding branch for MUU's short-term capital gain (2026-12-17 pre-activation UTC)

The controlling statute is stronger than the earlier individual-only interpretation: `26 USC §881(e)(2)` states that no tax is imposed on a short-term capital gain dividend, as defined by `§871(k)(2)`, received from a regulated investment company by a foreign corporation. Since the bStock issuer/custody chain is foreign rather than a US person, properly reported RIC short-term capital-gain dividends should generally be exempt from the 30% FDAP withholding even at the foreign-corporation level. Thus the legally clean expectation for tonight is gross reinvestment, not 70%. If the exact multiplier nevertheless follows the 70% branch, that is evidence of conservative operational withholding, misclassification, fees/deductions, or use of a different conversion price—not the straightforward statutory outcome. This makes tonight's exact coefficient a sharper operator-behavior test.

## Iteration 524 — a second small pre-activation burn shows continuing operator inventory adjustment (2026-12-17 pre-activation UTC)

After the large reconciliation burn, a further `188.46519157` raw units moved from the hotwallet to the redemption wallet at `00:15:30Z` and were burned at `00:20:11Z`. Total supply fell from `149,973.88674971` to `149,785.42155814`; hotwallet inventory is now `85,149.21376251`, while unlabeled external supply remains essentially unchanged near `1,720.598`. Residual post-record inflation is therefore `11,344.95034127` raw units (`+8.195%` versus record supply), down slightly from `11,533.416`. The small size and delayed timing suggest ongoing redemption/inventory adjustment rather than complete entitlement neutralization. Updated discriminant denominators: at a `$15.385` conversion proxy, gross/no-dilution `324.87bp`, gross/global-dilution `300.26bp`; at the December 10 pre-snapshot price `$13.62`, corresponding values are `366.97bp` and `339.17bp` before any withholding.

## Iteration 525 — official underlying prices sharpen the conversion-clock branches for MUU (2026-12-17 pre-activation UTC)

External market data show MUU closed at `$12.07` on the December 10 ex-date and at `$15.22` on December 16, with after-hours indication near `$15.62`. Therefore the conversion clock matters materially. Exact undiluted multiplier branches are now: `328.39bp` gross or `229.87bp` net70 at the December 16 official close; `319.98bp`/`223.99bp` near after-hours; `366.97bp`/`256.88bp` at the December 10 pre-snapshot price; and about `323.82bp`/`226.67bp` at the current bStock price. Applying global dilution by record/current supply lowers these by about `7.57%` (for example `303.52bp` gross at the official close). The exact multiplier can therefore distinguish tax treatment, dilution, and whether reinvestment/conversion used record-date, pay-date close, after-hours, or bStock reference pricing.

## Iteration 526 — CRM reveals the correct multiplier arithmetic: conversion price is near-processing reference, not record-date price (2026-12-17T00:27Z)

A subtle arithmetic correction materially sharpens tonight's inference. Because CRM's old multiplier was `1.001229509`, the conversion price must be inferred from the absolute multiplier increment `new-old`, not merely from the relative increment. Solving `0.44×70% ÷ (new-old)` gives `$157.106835`, almost exactly the observable bStock/perp reference around the precommitment/freeze window (`~$157.07–157.10`), not the December 16 underlying official close `$156.77` and not the earlier naive `$157.30` artifact. This is strong evidence that the operator converts net dividend cash into additional underlying exposure using a near-processing market/reference price. For MUU tonight, the record-date `$13.62` branch is therefore much less likely; the primary branches should cluster around the current/pay-date reference (`~320–328bp` gross or `~224–230bp` net70 before dilution), with exact supply/dilution and execution price still decisive.

## Iteration 527 — self-correction: CRM actually confirms correct compounding arithmetic and a round `$157.30` conversion reference (2026-12-17T00:29Z)

Iteration 526's alternative interpretation was wrong after explicit derivation. Economically, one raw token represents `old_multiplier` underlying shares, so the dividend per raw token is `old_multiplier × D`; reinvestment therefore implies `new = old × (1 + netD/P)` and the relative increment is `netD/P`, independent of the old multiplier. This validates the existing dynamic forecast formula. The decisive numerical evidence is that solving CRM with the correct formula gives conversion price `$157.299999` — effectively a round cent-level `$157.30` reference — and reproduces the exact new multiplier to within `7.7e-12`. The naive unscaled alternative requires an arbitrary `$157.106835` price. Therefore conversion uses correct compounding arithmetic, most likely against a cent-rounded near-processing reference price. The record-date branch remains unlikely, but Iteration 526's claimed `$157.106` reference should be disregarded.

## Iteration 528 — analyzer upgraded before activation to classify dilution branches explicitly (2026-12-17T00:31Z)

A pre-use audit found that the multiplier analyzer compared exact increments only against the no-dilution withholding bands, even though the dynamic classifier input already freezes gross/net dilution points. The analyzer in [PR #25](https://github.com/rexonce/marketzero/pull/25) now has explicit ±2% classifications for `gross_global_dilution` and `withheld30_global_dilution`, with tests passing locally. This was corrected before the MUU activation rather than retrofitting interpretation afterward.

## Iteration 529 — official product announcement operationalizes a flat 30% withholding prior (2026-12-17T00:32Z)

Binance's launch announcement states that dividends are subject to applicable US withholding tax, parenthetically “currently 30%,” before reinvestment, and that the net benefit is credited ahead of the traditional pay date. Statutory research still says properly reported RIC short-term capital-gain dividends should generally be exempt even for foreign corporations, but the product disclosure raises the probability that the operator applies a conservative flat 30% operational rate rather than tax-character-specific treatment. Thus tonight's clean branches remain sharp: roughly `224–230bp` net70 versus `320–329bp` gross before dilution. The exact multiplier will distinguish statutory pass-through from product-level conservative withholding better than legal reading alone.

## Iteration 530 — CRM's public precommitment produced only a weak partial market reaction (2026-12-17T00:34Z)

The CRM exact multiplier transaction became public at `00:08:10Z`, yet the pre-event spot/perp basis near `-7bp` was essentially unchanged for the first minute and only improved to about `-1.5bp` over the next 5–15 minutes, despite a forecast/confirmed credit near `19.6bp`. Observed CRMB spot volume was tiny: the first post-precommitment spot prints at `00:10` totaled only about `0.214` units (~$34). This is direct evidence that exact on-chain corporate-action precommitments are not being efficiently arbitraged in the visible bStock market, at least for small ordinary dividends. It strengthens the market-neglect hypothesis, while also showing the capacity bottleneck: even a few tens of dollars can move the visible price. MUU's much larger expected credit makes tonight a sharper test of whether neglect scales with economic size.

## Iteration 531 — control comparison confirms the CRM precommitment reaction is symbol-specific but slow and incomplete (2026-12-17T00:39Z)

Compared with same-venue controls, CRM's post-precommitment basis move is unlikely to be market-wide noise. Median spot/perp basis changed from about `-7.3bp` in the five minutes before the exact transaction to `-8.3bp` in the first five minutes after it, then to `-1.0bp` at 5–15 minutes. Over the same intervals SPY stayed near `-9/-8bp` and MUU did not improve. Thus the CRM repricing was symbol-specific, but it was slow and captured only roughly one-third of the confirmed `19.6bp` credit. This is the first causal evidence that exact on-chain precommitments are economically visible yet under-reacted to; it also shows the reaction latency is minutes, not milliseconds, in the small-cap ordinary-dividend case.

## Iteration 532 — the repeatable strategy hypothesis is now explicit: precommitment-scan leveraged distributions before eligibility snapshot (2026-12-17T00:40Z)

The CRM case clarifies the generalizable mechanism. Its exact multiplier was public at `00:08Z`, about 52 minutes before the `01:00Z` eligibility snapshot. For ordinary equities the trade is not economic: forecast credit is only ~19bp, roundtrip cost is ~28bp, and the short perp is exposed to special dividend funding. The leveraged-ETF case is different: official Binance treatment excludes leveraged ETF perpetuals from Special Dividend Funding, while forecast/announced distributions can be 70–150bp or more. Therefore the candidate repeatable strategy is: detect exact multiplier precommitment on-chain before the snapshot, enter long bStock/short leveraged perp only if credit exceeds the frozen cost/depth hurdle, and exit under pre-registered post-reopen arms. This is not yet validated alpha: eligibility, venue pause, withdrawal/conversion gates, operator adjustment, depth, adverse selection, and exact funding treatment remain decisive. But it is now a concrete causal discovery pathway rather than generic ML. Tonight's MUU delayed-activation test measures operator mechanics; CRM/SPY measure small-credit control economics; the upcoming leveraged distribution calendar is the real forward test.

## Iteration 533 — CRM precommitment is a direct operator transaction with exact machine-readable parameters (2026-12-17T00:41Z)

Transaction inspection shows the CRM precommitment was sent directly by issuer/operator address `0xa42436335a41fa6c82cde224ae2b82c025027e5b` to the CRMB contract. The calldata directly encodes the exact new multiplier `1.003189958775718` and effective unix time `1797469200`; no estimation or event parsing inference is required. The broad all-bStock scanner preserved it within about 39 seconds of the block. Therefore the signal is exact, causal, public, and machine-readable. The measured market reaction latency of 5–15 minutes implies a potential structural information-latency seam, but tradability still depends on snapshot eligibility, cost, funding treatment, and depth. A future improvement is mempool/pending-transaction monitoring of the operator address to reduce detection latency below the current confirmed-block scan.

## Iteration 534 — visible leveraged-bStock depth is economically meaningful for small research size (2026-12-17T00:43Z)

Current top-of-book/visible-depth reconstruction shows the leveraged distribution strategy is not merely theoretical at small size. For a $1,000 spot leg, visible impact is roughly `2–8bp` for TQQQ/SQQQ/SOXL/SOXS and about `1bp` for SPY; even at `$10,000`, TQQQ/SOXL/SOXS remain roughly `3–11bp` per side within visible depth. TMF and MUU are materially thinner. These impacts are in addition to the frozen fee policy (`10bp` spot per side plus `4bp` perp taker per side), so a 19bp CRM/SPY credit remains uneconomic, while 70–150bp leveraged distributions may survive costs if the funding exclusion and entitlement mechanics hold. This is capacity evidence, not alpha validation.

## Iteration 535 — the official MUU announcement makes the cohort contradiction explicit (2026-12-17T00:47Z)

The exact Binance announcement says Binance-account eligibility is determined by the `2026-12-10 01:00Z` snapshot, but separately says that “for on-chain holders” the distribution will be applied through the multiplier at `2026-12-17 01:00Z`, without restating a snapshot qualification. It also says MUUB/USDT trading and 1:1 conversion are not affected, while deposits/withdrawals suspend only at `2026-12-17 00:00Z`. Thus the public text itself exposes the structural seam: legal/account entitlement is snapshot-cohort-specific, while the on-chain distribution mechanism is described as holder-state-at-activation. If implemented literally, post-announcement withdrawal before the cutoff could have created a windfall. The absence of large public withdrawals suggests either market neglect, internal inventory ownership, operational friction, or hidden off-chain entitlement correction; tonight's exact multiplier and post-activation flows discriminate among these explanations.

## Iteration 536 — mempool watcher is live and already distinguishes operator inventory minting from multiplier scheduling (2026-12-17T00:53Z)

A research-only pending-transaction watcher is now monitoring the issuer/operator address and the MUU/CRM/SPY multiplier contracts. Before activation it captured two five-minute bursts of operator calls to the minting contract, decoding small inventory mints across many token contracts including SOXL/SOXS/KORU/EWY/QQQ/MSTR but no MUU multiplier scheduling. This validates the detection path and shows that the operator processes inventory/conversion activity in batches shortly before the corporate-action boundary. No MUU precommitment had appeared by this check, making late scheduling or emergency/immediate activation an increasingly important branch relative to CRM's 52-minute public lead.

## Iteration 537 — final pre-activation discriminant refrozen after the second burn (2026-12-17T00:54Z)

The final causal MUU discriminant now uses supply `149,785.42155814` and predicts relative multiplier increments of `321.84bp` gross/no-dilution, `225.28bp` net70/no-dilution, `297.46bp` gross/global-dilution, and `208.22bp` net70/global-dilution at the current conversion-price proxy. Cumulative pre-activation burns are `57,033.17` raw units, about `5.03×` the residual post-record supply-increase proxy; unlabeled external supply remains only about `1,720.55` raw units with no measurable public migration. Thus the chain evidence continues to favor operator-controlled inventory reconciliation and negligible public exploit participation. Freeze sha: `2ccfc13f79d1cf6fa7eb99005d161abb55c5797109e7acb57112aa308fbff53c`.

## Iteration 538 — activation boundary falsifies both automatic MUU activation and the venue-pause assumption (2026-12-17T01:10Z)

The 01:00Z boundary produced a sharp causal result. CRM activated exactly as precommitted: its contract read flipped to `1.003189958775718` immediately after 01:00Z. MUU did **not** activate: no canonical pending multiplier appeared before the boundary, no mempool scheduling transaction was seen, and the multiplier remained `1.0039519680686277` through at least 01:10Z. Under ERC-8056 semantics, maturation emits no new event; therefore the absence of pending state before 01:00Z is meaningful evidence that canonical automatic activation was not scheduled.

A second major falsification is equally important: Binance spot bStock tape did **not** stop during the presumed 00:59–01:05Z pause. Public RWA rows continued to report `TRADING`, websocket depth kept updating, and real trades printed throughout the boundary. CRM printed 8 seller-initiated trades totaling `1.53` units between `+1.048s` and `+2.874s`; MUU printed a large seller-initiated burst of `605.71` units in the first `0.5s` at vwap `15.5369`; SPY remained comparatively quiet. Therefore the earlier venue-closed non-executable treatment is empirically wrong for spot bStock tape and must be revised for future causal policies, while frozen policies still cannot be rewritten ex post.

Boundary-control measurement is in `artifacts/bstock_activation_boundary_measurements.jsonl`. CRM showed only small basis/excess moves around activation and tiny traded volume, so the participant timing reaction is real but economically small. MUU's massive boundary selling did not coincide with any multiplier credit and was absorbed without a persistent spot-vs-perp collapse; this looks more like inventory/uncertainty liquidation than successful monetization. The key mechanism conclusion is that operator discretion/state-transition timing is now a first-class risk variable: exact precommitment is reliable when present, but absence of precommitment can itself signal non-activation.

## Iteration 539 — cross-asset controls falsify the naive “no-precommitment fade” interpretation (2026-12-17T01:18Z)

The first seconds after 01:00Z initially looked like an event-specific MUU sell-off, but leveraged-sector controls invalidate that interpretation. At `+10s`, MUU perp was down `64bp`, yet SOXL was down `57bp`, inverse SOXS was up `65bp`, NVDA was down `29bp`, while SPY was nearly flat. At `+15min`, MUU was down `32bp`, almost exactly NVDA's `33bp`, while SOXL was down `82bp`. Thus the MUU move is largely semiconductor/technology beta and thin-token noise, not clean evidence that absence of multiplier precommitment was monetizable as a short. The correct causal inference is narrower: absence of precommitment proved non-activation as a contract-state fact, but this experiment does **not** yet show a standalone profitable fade. It should become a risk gate — no exact precommitment, no activation-credit entry — rather than a directional short signal.

## Iteration 540 — the leveraged-distribution edge is a funding-adjustment asymmetry, not ordinary dividend prediction (2026-12-17T01:20Z)

External research sharpened the core mechanism. Binance's official equity-perp dividend methodology says ordinary equity perpetuals use a one-time Special Dividend Funding settlement where shorts pay longs to neutralize the ex-date price drop. Leveraged ETF perpetuals on the exclusion list do not receive that compensating settlement. Therefore the structural hypothesis for an excluded leveraged ETF is:

1. On the ex-date, the underlying ETF price drops by the distribution.
2. The short perpetual gains from that price drop and, because the contract is excluded, does not pay the offsetting special funding charge.
3. The long bStock loses mark-to-market price like the underlying, but if the issuer later applies a multiplier credit, the additional units restore or increase its economic value.
4. The hedged pair can therefore capture the distribution as a mechanical credit rather than as a directional forecast.

This also explains the precise causal gate. If the multiplier is not scheduled/activated, the long bStock is not compensated and the supposed credit does not exist; thus exact ERC-8056 precommitment is not merely a timing advantage but a validity condition. MUU's non-activation at 01:00Z is therefore a direct falsification of the naive mechanical-credit assumption, not a small execution detail. Future leveraged-distribution entries must require a visible positive pending multiplier inside the intended holding window, sufficient visible depth, and enough lead time to exit or reprice if the operator cancels/reschedules.

## Iteration 541 — MUU activation race forward result: real boundary trading, zero realized credit (2026-12-17T01:23Z)

The pre-registered MUU activation-race analysis is now preserved in `artifacts/muu_activation_race_analyses.jsonl` and `artifacts/muu_activation_race_causal_summaries.jsonl` (`3e7099d4a06e5e11f4c04942398ac2d479e0e7142374554031c974bc1208f8b0`). Results:

- Exact chain state: MUU did not activate; `ui_multiplier` stayed `1.0039519680686277`, no canonical pending multiplier existed before 01:00Z, and no multiplier mempool transaction was seen. CRM control activated exactly, proving the measurement path itself was live.
- Operator evidence: two pre-activation burns totaled `57,033.17283218` raw units; latest supply remained `149,785.42155814`, still `11,344.95034127` above record supply. No post-activation supply or holder-balance change has been observed through this check.
- Spot race tape: MUU traded aggressively at the boundary — about `$10.5k` notional in the first 20 seconds and `$11.4k` in 120 seconds. Visible $1000 sales were technically complete in top-five displayed depth at +1/+2/+5/+10/+20/+30/+60 seconds, but this is **not** proof of executable queue position.
- Equilibrium sensitivity: preliminary 3–5 minute mid was about `+32–39bp` versus pre-activation, while 10–15 minute and 15–20 minute references were negative (`-6bp` and `-74bp`) mainly because the semiconductor tape sold off. Therefore the apparent later “seller premium” is not causal alpha.
- Futures-adjusted control: MUU's initial moves were closely matched by SOXL/SOXS/NVDA; after sector control there is no evidence of a large stale-price premium. Realized multiplier credit is currently zero, so the naive activation-race hypothesis is falsified for this event unless a delayed activation later occurs.

Preliminary conclusion: this was a valid forward falsification, not a profitable paper trade. The structural mechanism remains viable only when exact pending multiplier evidence exists before entry; absence of precommitment must be a no-entry gate.

## Iteration 542 — exact scan confirms no MUU multiplier event; the withholding/dilution discriminant remains unresolved (2026-12-17T01:33Z)

The requested exact scan over `2026-12-16T20:00Z` to `2026-12-17T02:00Z` appended `no_events_in_window` for MUU in `artifacts/bstock_multiplier_exact_events.jsonl`. Therefore as of the scan time there was no `UIMultiplierUpdated` event, no first appearance of pending multiplier, no exact new cumulative multiplier, and no event ratio to classify. The live contract state at 01:31Z remained `ui=new=1.0039519680686277` with no pending effective time. CRM's exact event in the same infrastructure proves this is not a scanner outage.

Market context around the announced processing clock:

- MUU pre-boundary spot/perp mids were about `15.535/15.565` (`-19.3bp` spot basis); funding rate tape was `0.0`, consistent with leveraged-perp special-funding exclusion rather than a regular-equity dividend charge.
- Displayed spot top-five bid liquidity at +1s was about `$8.4k` and a fixed `$1000` visible sweep was complete, so the boundary was not merely a no-liquidity artifact; nevertheless queue position and actual saleability of multiplier credit remain unproven.
- Spot traded roughly `$10.5k` in the first 20 seconds, but price movement was dominated by semiconductor beta. No economically meaningful futures-adjusted stale-price premium is established.
- Because no activation occurred, the four pre-registered branches — gross/no-dilution, net70/no-dilution, gross/global-dilution, net70/global-dilution — remain untested. The correct inference is not “the seam is impossible”; it is that delayed corporate-action processing is manually/operationally gated and exact precommitment must be mandatory before any future paper or live candidate.

This event is now a timing/operations laboratory rather than a pre-snapshot trading experiment. Monitoring should continue for delayed activation, deposit/withdrawal resumption, and any later exact event.

## Iteration 543 — CRM forward snapshot race: exact activation confirmed, but $1000 visible exit failed closed (2026-12-17T01:43Z)

The frozen CRM entry was evaluated without changing exit arms or cost policy. The outcome is evidence-insufficient/fail-closed, not a hidden profit or loss estimate.

**Chain and venue evidence**
- Exact CRM `UIMultiplierUpdated`: tx `0xd68ea495...966908`, block `139774589`, emitted `00:08:10Z`, effective `01:00Z`; cumulative multiplier moved `1.001229509379035 -> 1.003189958775718`, an exact event increment of `19.580419657214687bp` versus the frozen forecast `19.37838177928778bp` (`+0.202bp` forecast error).
- RWA public rows showed CRM/CRMB `TRADING` before and after the boundary, with reference/token prices about `156.98/157.17` at `00:58:55Z` and `156.69/156.88` at `01:33:08Z`; the supposed venue-wide pause was empirically false.

**Analyzer on one-second leveraged depth tape**
- Pre-snapshot reference mid `156.845`; 3–5 minute post-equilibrium mid `156.72` (`-7.97bp` adjustment).
- First usable depth at +1s: bid/ask `156.80/156.87`, so the spread was only about `4.5bp`; first visible bid was `+5.10bp` versus later equilibrium, indicating a small stale-bid effect but far below the frozen credit.
- A fixed `$1000` sale was **not fully visible** at any early arm: +1s visible bid notional `$778.87` (sweep VWAP `156.5569`, `-10.41bp` vs equilibrium), +2s `$794.90`, +5s only `$427.94`; later +20/+30s visible notional `$946.63` was still incomplete.
- Trade tape was thin: only about `8` trades / `$239.53` in the first 20 seconds. This strongly confirms queue/capacity, not direction, is the bottleneck.

**Frozen evaluator result**
- Offsets +1/+2/+5s: `fail_closed_incomplete_visible_exit_depth` because the full `6.354379` CRMB spot quantity could not be sold within visible depth; unfilled quantities were about `1.379`, `1.275`, and `3.617` units respectively.
- Offsets +10 through +120s: `missing_causal_contemporaneous_depth` in the websocket race tape, so no total-PnL number is claimed. The one-second REST analyzer provides supplemental evidence but does not rewrite the frozen evaluator.

**Zero-credit versus full-credit accounting**
- Zero-credit control: no evaluated complete arm exists; visible evidence implies negative execution economics, but it is not a complete PnL measurement.
- Full-credit scenario: frozen net multiplier credit would be about `$1.94` on `$1000`; however CRM is an ordinary equity, so the short perp is estimated to pay gross dividend funding. The pre-registered cost band is about `$1.94–$2.77`, already zero-to-negative before `$2.80` roundtrip fees and adverse visible execution. Thus even exact activation does **not** make ordinary-equity CRM economically attractive.
- Main forward lesson: exact precommitment works mechanically, but ordinary-equity special funding and shallow spot depth eliminate the apparent credit. The leveraged-ETF exclusion remains the only live structural branch worth testing.

## Iteration 544 — exact-precommitment trigger infrastructure is now live (2026-12-17T01:58Z)

Historical exact events show why the static 22:00 UTC leveraged-distribution decision cannot capture the real mechanism: precommitments usually appear only minutes before activation. Computed leads were AVGO `1129s`, SOXS `1309s`, MUU `1129s`, SOXL `830s`, TQQQ `530s`, SQQQ `42s`, EWY `1009s`, EWT `769s`, ARTY `469s`, and CRM `3110s` (median about `920s`). A policy that requires exact pending evidence hours before the boundary would therefore never trade; a policy that ignores exact pending evidence is not testing the structural hypothesis.

Infrastructure added in [PR #32](https://github.com/rexonce/marketzero/pull/32):

- the race freezer/evaluator now accepts both websocket partial-depth rows and one-second REST `spot_depth20` rows;
- mixed tape freezes stream full filtered tapes so an older REST row cannot mask a fresher websocket book;
- a new `exact_triggered_snapshot_race_monitor.py` watches exact precommitment rows, computes the true incremental multiplier `(new/old)-1`, freezes a research-only `$1000` long-bStock/short-perp shadow only if the conservative expected edge is positive, and otherwise writes a fail-closed/no-entry diagnostic;
- a low-latency unconfirmed precommitment scanner is running every 5 seconds, and the trigger monitor is running every 2 seconds against the one-second leveraged spot depth tape.

This converts the central structural idea into a repeatable causal machine: exact on-chain precommitment first, then entry only when visible depth/cost leaves positive edge, then fixed-offset forward evaluation. It is still unvalidated and no live trading is authorized.

## Iteration 545 — NRA tax exemptions are real but probably not immediately monetizable through bStock multipliers (2026-12-17T02:12Z)

External tax research produced an important refinement. IRS Publication 515 exempts properly designated interest-related dividends and short-term capital-gain dividends paid by RICs from chapter-3 withholding. ProShares' official 2025 NRA supplement shows that much of SQQQ/TQQQ income was indeed NRA-exempt:

- SQQQ 2025 quarterly distributions: first three payments fully exempt; December had `$1.187827` exempt versus `$0.317699` taxable out of `$1.505526`, implying only about `6.33%` of gross lost to 30% withholding if the exemption were applied perfectly.
- TQQQ 2025 payments were also mostly exempt but less cleanly; estimated gross retention ranged about `87.2–95.9%`.

This initially suggested the system's flat `net70` assumption was too conservative. The forward evidence says otherwise: September 2026 SQQQ's exact multiplier increment `98.410bp` was almost exactly `70%` of the contemporaneous distribution yield (`~140bp`), not the higher NRA-exempt retention. Therefore the operationally correct assumption is still that BTech/Binance applies conservative upfront withholding or otherwise fails to pass through the NRA exemption in the immediate multiplier. The exemption may matter for later tax reclaim/legal analysis, but it must **not** be counted as paper-trading edge unless exact multipliers begin to disprove the flat-withholding model.

Net effect: leveraged inverse ETFs remain attractive because even `70%` of large income can exceed cost, but the alpha estimate should remain net70 until exact precommitment says otherwise. This is precisely why exact on-chain precommitment, not issuer amount alone, is the validity gate.

## Iteration 546 — exact-trigger cutoff corrected; PR32 hardening round pushed (2026-12-17T02:34Z)

A deeper review cycle exposed and fixed an important causal-accounting error: multiplier activation time is not necessarily the legal/funding snapshot cutoff. Binance's September SQQQ notice used a `2026-09-23 00:00 UTC` record snapshot while exact activation was about one minute later. Therefore entries after the 20:00 ET funding/snapshot settlement but before multiplier activation cannot be assumed eligible for credit. The exact-trigger monitor now converts the effective timestamp through the `America/New_York` 20:00 pre-ex-date settlement and refuses new entries after that snapshot cutoff. This makes the strategy stricter but truthful: only precommitments early enough before the actual eligibility boundary can create paper entries.

PR32 review hardening was pushed through `5b5f992`: default evaluation no longer lets later cash/no-entry trigger rows hide executable entries; regular-equity special funding uses the correct ET settlement rather than activation time; incomplete archive days force insufficient coverage instead of false precision; queue analysis counts recorded trade coverage even without depth rows; spot recorder aliases share canonical cursors. Full tests pass (`543 passed`). The corrected exact-trigger monitor was restarted live. No live trading or validated alpha is implied.

## Iteration 547 — exact-trigger feasibility is event-type dependent (2026-12-17T02:35Z)

Recomputing historical precommitment leads against the corrected legal/funding snapshot cutoff sharply changed the opportunity set. Only 6 of 10 exact events were precommitted before the true snapshot. Positive true leads include CRM `3110s`, AVGO `1129s`, EWY `1009s`, EWT `769s`, TQQQ `530s`, and ARTY `469s`. But SQQQ was `18s` too late, and the September Direxion events were far too late relative to eligibility: SOXS `4091s` late, MUU `4271s` late, SOXL `4570s` late even though their activation-time leads looked positive.

This is a major falsification of the naive exact-trigger idea: exact on-chain precommitment is sufficient only when it appears before the legal snapshot. Delayed Direxion activations still credit the snapshot cohort retroactively, but they cannot support a riskless contingent entry after seeing the exact multiplier. Therefore the system now has two distinct research arms:

1. **Exact-trigger arm:** only early exact precommitments; lower forecasting risk but limited opportunity set.
2. **Forecast/policy arm:** entries before snapshot using issuer/audited-income forecasts; wider opportunity set, especially Direxion, but exposed to amount/timing uncertainty.

This split is a more honest path to repeatable structural alpha than treating every activation as a free contingent option.

## Iteration 548 — MUU still unactivated two hours after announced adjustment (2026-12-17T03:01Z)

The 03:00 UTC delayed-activation check found no activation and no canonical precommitment. A direct exact scan of MUU blocks `139741512–139797476` through `2026-12-17T03:01Z` returned `no_events_in_window`; both the priority and all-symbol multiplier snapshots still show `ui_multiplier = new_ui_multiplier = 1.0039519680686277` with `pending_multiplier = null`.

Chain state also remained operationally static: raw supply `149,785.42155814002`, hotwallet `85,149.21376251003`, tracked labeled balances `148,064.82319854034`, unlabeled external/dust balances only `1,720.59835959968`, and zero transfers/mints/burns in the monitored windows since roughly `01:31Z`. No new reconciliation burn or targeted entitlement adjustment appeared.

Market evidence supports segmentation/no recognition rather than fungible pricing of a certain credit: MUUB spot mid about `$15.75` versus MUU perp mid about `$15.765`, a basis of only `-9.5bp`, inside the frozen ±25bp no-recognition band. External Binance/KCEX/LBank quotes remained close (`~$15.72–15.77`), while Hotcoin still showed trading active but deposits and withdrawals offline. Public evidence whether Binance deposits/withdrawals resumed is not directly available; the announcement says no further notice will be posted.

Interpretation: this is not proof of cancellation. It is consistent with the prospectus mechanism under which the issuer may advance dividends operationally but is only strictly required to process after receipt/reinvestment; MUU's payment date is Dec17. The withholding/dilution discriminant remains unresolved. The repeating reminder stays enabled.

## Iteration 549 — visible capacity screen favors SQQQ/SOXS, not the whole leveraged panel (2026-12-17T03:05Z)

A causal visible-depth screen for a frozen `$1000` research pair showed every leveraged candidate mechanically fillable at that size, but costs differ sharply. Approximate one-way visible entry cost in bp `(spot, perp)` was: SOXL `(1.3,1.3)`, TQQQ `(2.5,1.1)`, SNXX `(2.9,2.8)`, SOXS `(3.8,1.2)`, KORU `(8.2,0.8)`, SQQQ `(8.3,1.1)`, MUU `(8.5,3.2)`, TMF `(11.9,3.4)`, UVXY `(25.6,2.3)`. These are entry-only visible costs before exit impact and queue withdrawal.

Using the frozen cost hurdle (`28bp` roundtrip fees + `10bp` safety), SQQQ remains the strongest forecast candidate because the ensemble net70 credit is about `111bp`; even doubling current visible entry cost leaves a positive margin. SOXS is second but much thinner after its forecast downgrade. TMF/KORU/SOXL do not currently clear their forecast hurdles. This is a capacity screen, not a signal or validated alpha: event-time depth can vanish and exact multiplier precommitment remains mandatory for the contingent arm.

A local exact-trigger evaluation daemon is now running: if the monitor freezes a paper entry, the evaluator waits until the final pre-registered `+120s` arm plus buffer and evaluates that specific hash. This closes the paper-trading loop operationally rather than relying on manual evaluation.

## Iteration 550 — issuer-exact-amount trigger arm is now live for forward paper trading (2026-12-17T03:16Z)

A new trigger arm is now running in addition to the exact-chain-precommitment arm. It watches point-in-time official issuer distribution rows, hard-filters out secondary/estimated amounts, converts the exact cash amount into a conservative `net70` bp estimate using causal spot depth, and freezes a research-only long-bStock/short-perp paper entry immediately if visible edge remains positive. This matters because ProShares says December amounts will be announced after the close on Dec22 while the ex-date/snapshot is Dec23; the exact amount should therefore be public hours before eligibility cutoff even if the on-chain operator precommitment is late.

This closes an important gap discovered in the prior iteration: delayed on-chain precommitments cannot be used for contingent entry after the legal snapshot, but issuer exact amounts can still be known before it. The system now has three independent forward arms:

1. static v1.4 clock-gated policy, already frozen;
2. exact-chain-precommitment trigger, strict but often too late for Direxion;
3. issuer-exact-amount trigger, new and operationally live.

A synthetic end-to-end dry run with a hypothetical `$0.50` SQQQ amount and current causal depth produced a valid frozen paper-entry structure: net70 estimate `75.6bp`, expected edge `+12.8bp` after the pre-registered cost model. This is **not** an actual signal and no issuer amount exists yet; it only proves the mechanism can freeze an entry. A matured-entry evaluator daemon is also running for both trigger tapes. No live trading is authorized.

## Iteration 551 — capacity is execution-style dependent, not just visible-depth dependent (2026-12-17T03:22Z)

One-hour causal spot tape shows large heterogeneity in the leveraged candidates. Approximate one-hour spot volume was SOXL `$1.14m` total aggressive flow, SOXS `$0.89m`, TQQQ `$169k`, KORU `$161k`, SQQQ only `$12.8k`, and TMF only `$317`. Thus `$1000` is trivial for SOXL/SOXS/TQQQ/KORU over an hours-long window, meaningful for SQQQ, and essentially impossible for TMF without dominating the market.

Crucially, passive-entry capacity is much larger than instantaneous visible depth because the issuer-exact-amount trigger should fire hours before the legal snapshot. Sell-initiated volume available to a passive buyer was roughly `$345k` in SOXS, `$144k` in TQQQ, `$87k` in KORU, and `$7.7k` in SQQQ over the hour. A patient order still faces queue position and adverse selection, so this is not free execution; but it means the current aggressive `$1000` paper freeze is a conservative lower bound, not the optimal execution policy.

Implication: SQQQ remains capacity-constrained but potentially executable over hours; SOXS is the best liquidity-adjusted inverse candidate; TMF should be deprioritized regardless of forecast. A passive/participation paper-execution arm is a high-value next research step, but it must model queue position rather than assuming every touch fills.

## Iteration 552 — trigger pipelines pass synthetic end-to-end tests after review hardening (2026-12-17T03:27Z)

Both forward trigger pipelines now complete end-to-end against real causal order-book tapes using synthetic trigger metadata. A synthetic exact-chain SQQQ precommitment produced a valid `frozen_entry` with a full spot/perp visible-depth sweep; a synthetic official `$0.50` SQQQ issuer amount also produced a valid `frozen_entry` and, under current depth, about `+14.2bp` expected edge after the frozen cost model. These are mechanism tests only, not live signals.

Review hardening fixed three real correctness issues before they could contaminate forward evidence: issuer yield conversion now uses execution VWAP rather than midpoint, evaluator paths are normalized consistently, and later zero/revised issuer amounts supersede older positives causally. The operational issuer-amount monitor was restarted on the corrected code.

Remaining known limitation: ordinary funding cashflow is not yet included in the exact-trigger edge/evaluation accounting. This is small while target rates are near zero but must be corrected before treating marginal positive results as economically validated. No live trading is authorized.

## Iteration 553 — ordinary funding is now inside the trigger and evaluation accounting (2026-12-17T03:33Z)

The exact-trigger and issuer-amount arms now inspect causal `markPriceUpdate` evidence before freezing. If the position would cross exactly one regular funding settlement, the signed short-perp funding rate enters expected edge: positive funding is income to the short and negative funding is cost. If no settlement is crossed, funding is correctly zero; if several settlements would be crossed, the monitor fails closed rather than pretending it can forecast multiple future rates. Forward evaluation now includes the entry-rate funding estimate in zero-credit and full-credit PnL instead of silently omitting it.

This is important because issuer-exact entries are likely to occur after the U.S. close and before the `00:00 UTC` funding boundary, while chain-precommitment entries may occur after that boundary and correctly incur no regular funding. The operational monitors were restarted with mark-price evidence enabled. Funding remains an entry-rate estimate until realized-rate reconstruction is added, but it is no longer absent from the accounting.

## Iteration 554 — passive execution is not automatically better; naive passive is adversely selected (2026-12-17T03:35Z)

A per-symbol read of the existing end-of-visible-queue test episodes weakens the naive passive-execution hypothesis. For buy-side probes, mean execution savings versus taker was negative in SQQQ (`-0.96bp`), SOXS (`-0.84bp`), TQQQ (`-0.59bp`), KORU (`-0.42bp`) and MVLL (`-0.93bp`); only SOXL (`+0.05bp`), MUU (`+0.23bp`) and SNXX (`+0.22bp`) were slightly positive. Filled passive buy probes also had negative markouts, e.g. SQQQ `-2.40bp` and TQQQ `-2.22bp`.

Interpretation: queue savings are often compensation for adverse selection, not free spread capture. The earlier positive execution result was only for a model-selected subset and did not survive the liquid-symbol cross-sectional audit. Therefore the December leveraged-carry entries should continue to use conservative aggressive visible-depth accounting until an event-specific execution model proves otherwise. Passive execution remains worth testing, but as a risky execution decision with opportunity cost — not as an assumed cost reduction.

## Iteration 555 — exact-amount trigger needed a decision window, not immediate entry (2026-12-17T03:38Z)

A design flaw was caught before the first real issuer trigger: some issuer amounts can be public days or weeks before ex-date (Direxion capital-gain rows are an example). If the new monitor entered immediately, it would either cross multiple unpredictable funding settlements or fail closed and permanently mark the event seen before the economically relevant entry window. The monitor now waits until six hours before the legal/funding snapshot before converting an exact issuer amount into a paper entry; if the amount first appears inside that window, it still triggers immediately.

This preserves the key advantage of exact public information without taking unnecessary multi-day funding/liquidity risk. It also means early Direxion/Tradr/GraniteShares publications remain useful rather than being consumed too early. The change is committed locally in PR32 and will be pushed after the active review round settles.

## Iteration 556 — issuer history confirms large but unstable distribution yields (2026-12-17T03:42Z)

Official Direxion distribution rows matched with recent Yahoo prices confirm that the leveraged-carry phenomenon is economically material, not a few-bp artifact. Recent post-split/structurally comparable yields include SOXS Sep2026 about `123bp`, TMF Sep2026 about `116bp`, MUU Sep2026 about `57bp`, and the MUU Dec2026 capital gain about `366bp`; SOXL Sep2026 was only about `6.5bp`. TMF's recent history is consistently high (`~90–125bp` across several quarters), while SOXS and single-stock leveraged funds are highly episodic.

Older apparent yields are not reliable without reverse-split adjustment because issuer dividend amounts are nominal at the time while Yahoo historical prices are split-adjusted. They were therefore not used as model evidence. The valid conclusion is narrower but important: inverse/fixed-income leveraged funds can carry recurring large distributions, while single-stock funds occasionally carry very large capital gains. Exact issuer amounts are essential; trailing averages alone are too unstable for trustworthy pre-event sizing.

## Iteration 557 — official margin/funding specifications sharpen capacity accounting (2026-12-17T04:01Z)

Official Binance launch notices for the leveraged TradFi perpetuals state that MVLL/TQQQ/SQQQ have maximum leverage `20x`, fixed eight-hour funding settlement, zero interest-rate component, ±2% funding caps, and no automatic compression to one-hour funding after touching the cap. Earlier SPY-class equity/index contracts were launched with lower `10x` maximum leverage. This means the spot leg dominates capital usage for the hedged paper strategy: even at maximum perp leverage a `$1,000` leveraged-perp hedge needs only about `$50` initial margin, so margin is not the primary capacity constraint. Visible book depth, queue position, adverse selection, withdrawal/transfer gates, and operator adjustment remain much more binding.

This evidence does **not** justify using maximum leverage as the economic policy. A production return-on-capital model still needs a pre-registered leverage/margin buffer because the hedge can experience basis stress, operational delays, and liquidation constraints before credit realization. The correct next implementation is conservative scenario capital (`2x`/`5x`/`10x`) rather than treating maximum leverage as free capacity.

## Iteration 558 — forward execution models fail the first causal hour (2026-12-17T04:05Z)

Two pre-registered execution experiments have now matured and both fail. The capacity-aware execution model evaluated on the frozen 21:00–22:00 UTC forward hour had capacity-weighted CI95 `[-4.49, +0.46]bp` with only `9.4%` bootstrap probability of being positive; large relevant books such as SOXL (`-1.55bp` capacity-weighted), SPY (`-0.37bp`), and UVXY (`-5.89bp`) did not validate the model. A separate dynamic-cancellation forward test also degraded performance: paired improvement `-0.117bp` with CI95 `[-0.386, +0.248]`, queue-weighted improvement `-0.241bp`.

Consequence: execution must remain conservative aggressive-visible-depth accounting. No ML execution overlay, passive-fill assumption, or dynamic cancellation may reduce the cost hurdle in leveraged-distribution decisions until a future frozen forward test proves positive. This is another falsified component rather than validated superintelligence.

## Iteration 559 — tax research keeps the exact-credit model conservative (2026-12-17T04:06Z)

Primary IRS sources sharpen but do not eliminate the withholding ambiguity. Publication 519 says certain written-designated short-term capital-gain dividends from a mutual fund/RIC may avoid the 30% tax for nonresident aliens, and non-effectively-connected capital gains are generally exempt outside the 183-day rule. That supports the possibility that properly designated capital-gain components could be credited gross. However Publication 515 also warns that corporate distributions may still be subject to chapter-3 withholding even when part is later characterized as return of capital or capital gain rather than FDAP income.

Consequence: the operational flat `70%` haircut remains the correct conservative decision input until exact on-chain multipliers empirically demonstrate component-exempt treatment. A later enhancement can report component-weighted upside scenarios, but it must not gate entries until operator behavior proves it. MUU's delayed capital-gain activation remains the key discriminant; its non-activation is itself evidence that operationally ambiguous distributions may be manually reviewed rather than mechanically credited.

## Iteration 560 — new structural candidate: hedged leveraged-ETF decay (2026-12-17T04:12Z)

External research led to a second repeatable structural candidate beyond distribution capture. Bessembinder's 2026 single-stock leveraged-ETF study finds average underperformance of roughly `0.75–1.47%` per month versus simple leveraged benchmarks, driven by both daily rebalancing costs and opaque leverage/friction costs. A causal Yahoo adjusted-close replication on TradFi pairs available on Binance is consistent: idealized daily beta-hedged `short leveraged ETF + 2x long underlying` produced approximate gross excess per month of `116bp` for MUU/MU over 500 days, `150bp` for MVLL/MRVL since inception, `107bp` for INTW/INTC, and `162bp` for SNXX/SNDK. Estimated daily-close hedge turnover would cost only about `6–9bp/month` at a conservative 4bp taker rate, leaving a large gross research signal.

This is **not yet validated alpha**. The backtest is daily-close/adjusted-price evidence, not executable proof. It omits funding-rate cashflows, margin/liquidation capital, exact rebalance timing, queue/adverse selection, contract-specific corporate-action funding, and the possibility that perpetual funding already prices the decay. The correct forward test is a research-only frozen perp-perp market-neutral portfolio: short the leveraged ETF perp, long the underlying perp in beta ratio, rebalance causally once per day, and include realized funding plus aggressive visible-depth execution. Current captured funding for MUU/MU/MVLL/MRVL is near zero, so there is no evidence yet that funding fully offsets the decay.

## Iteration 561 — hedged leveraged-decay forward paper portfolio is live (2026-12-17T04:19Z)

A new research-only forward test has been frozen and is now running. Freeze `ca99212184de0c3b9573ea0d97f4a95154b47f819256db71adb57f38a1b66e59` at `2026-12-17T04:17:20Z` opened paper positions in four beta-hedged pairs: short `250 USD` each of MUU/MVLL/INTW/SNXX leveraged perpetuals and long `500 USD` each of MU/MRVL/INTC/SNDK underlying perpetuals. Entries used causal aggressive visible depth plus a 4bp taker fee; initial equity was about `-16.9bp` of the `$1,000` leveraged-short notional, making the execution-cost hurdle explicit instead of hidden.

The monitor is append-only and causal. It marks the portfolio to market, applies signed funding at 00/08/16 UTC (`cash -= quantity × mark × rate`, so positive funding benefits shorts), and rebalances only the underlying leg back to 2x leveraged short notional at weekday 21:05 UTC. Evaluation hours 24/120/240/480 are pre-registered. This is now the second major forward structural experiment, alongside leveraged-distribution capture; it remains unvalidated until realized funding, rebalances, corporate actions, and mark-to-market outcomes mature.

## Iteration 562 — early realized funding does not erase the decay signal (2026-12-17T04:26Z)

The captured mark-price tape now contains four recent 00/08/16 UTC funding settlements. Using only the final pre-settlement `r` values, net pair funding per settlement (`leveraged short income − 2 × underlying long cost`) averaged approximately: MUU/MU `-0.121bp`, MVLL/MRVL `-0.148bp`, INTW/INTC `+0.734bp`, and SNXX/SNDK `-0.421bp`. Very rough monthlyization is `-8bp`, `-9bp`, `+46bp`, and `-27bp` respectively, but the sample is only four settlements and INTW is dominated by one large print.

Interpretation: regular funding is material enough that it must be in the forward ledger, but the first realized sample does not obviously erase the historical `107–162bp/month` decay hypothesis. Funding is not yet evidence of market efficiency. The forward portfolio started in iteration 561 is therefore the correct discriminant; no live implication is warranted.

## Iteration 563 — visible-depth capacity is meaningful but not unlimited (2026-12-17T04:32Z)

A one-pass visible-depth screen for the hedged decay pairs shows that `$250` per leveraged leg is comfortably executable and even `$5,000` per leveraged leg was visible in all four pairs at the sampled moment. Approximate one-way leveraged-leg costs at `$5k` were MUU `3.2bp`, MVLL `5.1bp`, INTW `3.8bp`, and SNXX `4.9bp`; the simultaneous 2x underlying hedge added roughly `0.8–1.7bp` one-way on its own notional. Because the underlying leg is twice as large, its cost contributes about double per unit of leveraged-short notional.

At `$25k` per leveraged leg costs rise to roughly `6–11bp` on the leveraged leg and `1.4–4.2bp` on the underlying leg, and one MU hedge leg was not fully visible. This suggests initial research capacity is at least thousands per pair but not yet proof of institutional-size capacity. Since expected gross edge is measured in hundreds of bp/month, execution cost is not obviously fatal; the binding unknowns are funding persistence, rebalancing slippage, margin stress, and whether the decay itself continues.

## Iteration 564 — external evidence validates decay direction but warns on financing cost (2026-12-17T04:35Z)

Issuer-reported Direxion performance gives a strong independent directional check: MUU market/NAV YTD performance through 2026-11-30 was about `+147%`, while MU total return over the same dates was about `+119%`. Under naive ideal two-times compounding, the leveraged product should have vastly outperformed the underlying during such a strong directional year; instead it barely exceeded the underlying in cumulative terms. This supports the existence of large financing/expense/volatility drag independent of our Yahoo replication pipeline.

The literature also supplies the key falsification warning. Tsalikis/Papadopoulos and Avellaneda/Dobi find that volatility-decay short strategies can appear profitable before financing but are materially diminished after borrow costs. A 2026 SSRN study of double-short leveraged ETF strategies similarly reports that profits concentrate in high-volatility periods and largely disappear in ordinary conditions after borrowing and implementation costs. The Binance-perp implementation avoids explicit stock borrow, but perpetual funding is the economic substitute and can move against the short. Therefore the forward test must not count historical drag as alpha until realized funding plus execution and rebalancing remain favorable.

## Iteration 565 — margin risk is now the dominant economic unknown (2026-12-17T04:42Z)

Daily replication residuals (`leveraged ETF return - 2× underlying return`) are economically favorable on average for the short-decay portfolio but have fat adverse tails. Over roughly the last year of available overlapping Yahoo data, mean residuals were about `-5` to `-8bp/day` (negative is profit for a short leveraged/long underlying portfolio), while worst one-day adverse residuals were approximately MUU `+219bp`, MVLL `+68bp`, INTW `+187bp`, and SNXX `+299bp` of leveraged-leg notional. Worst five-day adverse cumulative residuals were much smaller but still reached `+253bp` for SNXX.

This means beta neutrality in expectation is not margin safety. Even if the hedge is directionally correct, a one-day tracking/basis residual can consume several percent of the leveraged leg. A thin 20x-style margin allocation could be liquidated or forced to de-risk before the mean favorable decay accrues. The forward paper return scaled to initial leveraged-short notional is therefore not yet an economic return on capital; a pre-registered collateral/liquidation overlay is required before any capacity or profitability claim.

## Iteration 566 — margin evaluation frozen before first funding measurement (2026-12-17T04:46Z)

A margin-policy overlay for the leveraged-decay paper portfolio has now been frozen at `2026-12-17T04:46:25Z`, before the first 08:00 UTC funding settlement and before any daily rebalance. Hash: `9cc04f3e63d67962e4f74a2299e13b21aa502ead05622109a9a8060adfca2f87`. The overlay evaluates capital at `25%`, `50%`, and `100%` of initial leveraged-short notional using a conservative approximate cross-margin model: initial margin `5%` and maintenance margin `2.5%` of the sum of absolute position notionals.

This does not change the immutable portfolio or rewrite its PnL. It prevents the current return-on-leveraged-notional metric from being misread as return on capital. The overlay is still approximate: exact venue margin tiers, liquidation penalties, ADL, oracle gaps, transfer latency, and collateral haircuts are not yet modeled. A positive paper return will only be economically meaningful in a capital scenario that survives this stress overlay while funding and execution remain favorable.

## Iteration 567 — critical correction: volatility decay is not free beta-hedged alpha (2026-12-17T04:51Z)

Deeper literature review exposed a major conceptual risk in the leveraged-decay hypothesis. NYU Stern's 2026 “In Defense of Leveraged and Inverse Funds” argues that daily-reset convexity does **not** inherently destroy value: rebalancing is a dynamic trading strategy and, in an efficient frictionless market, its cost is part of fair replication. CME's leveraged-EFT analysis similarly compares short volatility-decay implementations to a negative-gamma position. In plain terms: the apparent “volatility drag” may be compensation for convexity/rebalancing risk, not free money.

A quick dynamic-hedge replication also showed why the earlier residual metric was not an economic backtest: `leveraged_return - 2×underlying_return` is a tracking residual, not the PnL of a beta hedge whose notional drifts and must be rebalanced. Simulating normalized price series produced apparently huge positive PnL, but only because the fixed short leveraged leg compounds to a much larger notional in trending winners while the underlying hedge is continually resized. That is a high-margin, path-dependent convexity exposure, not a clean arbitrage, and Yahoo adjusted-price levels are not directly tradable quantities.

Therefore the historical “107–162bp/month gross edge” language must be treated as hypothesis-generating only, not validated alpha. The live forward paper is still useful precisely because it trades the actual perp quantities, funding, fees, and rebalance rule; it will measure the real implementable economics rather than the naive residual. The expected defensible edge, if any, is more likely financing/expense/tracking-error plus possible perpetual mispricing — not volatility decay alone.

## Iteration 568 — leveraged-distribution capacity is much better than CRM (2026-12-17T04:55Z)

A current visible-depth screen of the leveraged bStock spot books shows that the main liquid distribution candidates are much deeper than CRM. Approximate visible cost to buy `$5,000` at 04:54 UTC was SQQQ `2.1bp`, TQQQ `1.8bp`, SOXL `1.8bp`, SOXS `2.0bp`, TMF/SOXL-style liquid rows near zero at best level, and KORU near zero. At `$10,000`, costs remained only about SQQQ `2.3bp`, TQQQ `2.3bp`, SOXL `3.5bp`, SOXS `3.2bp`, TMF `1.5bp`, and KORU near zero. Even smaller single-stock leveraged books were usable but more expensive: MVLL `9.4bp` and INTW `19.6bp` at `$5k`.

This is only visible-depth cost, not executable alpha: adverse selection, queue position, futures hedge depth, activation/credit risk, and venue transfer gates can dominate. But it meaningfully raises the economic importance of the December leveraged-distribution tests versus CRM, and suggests first live-fire paper sizes of `$5k–$10k` per leg are not absurd if the frozen exact-amount gate produces positive edge.

## Iteration 569 — exact-trigger detection latency reduced before the December events (2026-12-17T04:59Z)

The operational exact-precommitment path has been tightened before the December leveraged distributions. The all-contract unconfirmed chain scanner now polls every `1s` instead of `5s`; the exact-trigger freezer now polls every `0.5s` instead of `2s`; the issuer-amount monitor now polls every `1s` instead of `5s`. Public RPC burst testing showed no errors at this cadence, and all three processes were restarted with the faster parameters.

This does not create edge by itself, but it attacks the binding constraint observed in CRM: the market began reacting only seconds after the precommitment. Detection latency is now plausibly about `1–2s` plus block propagation, rather than roughly `7s`. The next exact event will measure whether this improvement is sufficient or whether websocket/mempool monitoring is still required.

## Iteration 570 — websocket precommitment watcher is live (2026-12-17T05:04Z)

A websocket subscription watcher for all 128 public bStock contracts is now live and subscribed successfully. It appends the same exact `UIMultiplierUpdated` precommitment schema into `bstock_multiplier_precommitment_watch_unconfirmed.jsonl`, alongside the existing 1s polling scanner as redundancy. A short real network test established the subscription without errors.

Expected detection latency is now dominated by block inclusion/propagation rather than poll interval: websocket push plus roughly one short block-time lookup, then a `0.5s` exact-trigger monitor. This is still not mempool/validator latency and does not guarantee winning the race, but it is a material infrastructure improvement before the December events. Implementation is in [PR #25](https://github.com/rexonce/marketzero/pull/25).

## Iteration 571 — IRS evidence says the flat 70% haircut is legally too conservative for capital-gain distributions (2026-12-17T05:06Z)

Current official IRS material for 2026 changes the tax prior materially. Publication 515 says a distributing corporation/intermediary may elect not to withhold on the portion that represents a capital-gain distribution or exempt-interest dividend by a RIC, and separately says certain interest-related and short-term-capital-gain dividends paid by a mutual fund/RIC are exempt from chapter-3 withholding. The 2026 Form 1042-S instructions explicitly say capital-gain distributions paid by mutual funds/RICs use income code `36` with exemption code `02`, including both long-term and short-term capital-gain dividends; interest-related dividends are also reported with exemption code `02`.

Therefore the legally correct prior is no longer a blanket `70%` of issuer amount. Properly designated RIC capital-gain distributions can be gross/`100%` for foreign shareholders, and interest-related or short-term-capital-gain dividends can also be exempt. Ordinary non-designated investment income can still suffer `30%` withholding, and Binance/BTech may deduct fees or operationally use a conservative rate. The exact MUU activation ratio remains the discriminating measurement, but the exact-precommitment strategy now has a stronger legal reason to treat capital-gain events as potentially gross rather than automatically net-70.

## Iteration 572 — issuer-amount policy upgraded before the upcoming entries (2026-12-17T05:09Z)

The issuer-amount triggered forward monitor has been upgraded before the December events from a flat `70%` distribution haircut to a component-aware conservative tax model. Capital-gain components and return-of-capital are treated gross because current IRS rules generally exempt properly designated RIC capital-gain distributions from chapter-3 withholding; ordinary/non-designated income remains at `70%`, and unknown/unclassified residual components also remain net-70. This is still conservative because it does not assume interest-related dividend exemption unless exact evidence later proves it.

The change matters because capital-gain distributions can legally be much closer to gross than the old model assumed. It is implemented and tested in [PR #32](https://github.com/rexonce/marketzero/pull/32), and the live monitor was restarted before the ProShares/Direxion amount publications. This does not override the stronger exact-chain trigger: once a precommitment exists, the exact multiplier ratio remains the authoritative forecast.

## Iteration 573 — funding mechanism materially strengthens the leveraged-decay hypothesis, but not into proof (2026-12-17T05:25Z)

External venue documentation adds an important missing piece: Binance states that stock-linked TradFi perpetuals have a **0% interest-rate component**, unlike standard crypto perpetuals. The mark-price tape for all four forward leveraged-decay symbols currently shows `r=0` into the first 08:00 UTC settlement. Under the documented funding formula this is consistent with small premium-index values inside the ±5bp clamp, not with a missing recorder.

This matters economically. Ordinary funding does not need to price the predictable volatility/financing drag of the leveraged ETF NAV; funding only anchors the perpetual to the contemporaneous spot/index. If the underlying token itself depreciates through leveraged-ETF rebalancing and financing drag, a beta-hedged short-perp portfolio can capture that depreciation even when funding is zero. Therefore zero funding is not evidence against the strategy; it removes a potential cost/offset and makes the forward experiment cleaner.

At the same time, the academic decomposition remains a warning. Avellaneda-Zhang gives the leveraged-ETF ratio approximately as underlying price power beta times financing, expense, borrow, and realized-variance terms. The variance term is negative for both long and inverse leveraged funds, stronger for inverse funds. Thus the return being harvested is compensation for realized variance/path risk, financing structure, margin capital, and liquidation risk — not free mechanical alpha. The forward paper remains the correct test because it includes execution depth, fees, funding, rebalancing, and margin stress rather than only NAV decay.

## Iteration 574 — precommitment capture hardened for reorgs before the December distribution events (2026-12-17T05:27Z)

Review-driven falsification found and fixed a real class of capture errors in the exact-multiplier pipeline. The zero-confirmation scanner now treats the mutable chain head as reorgable: coverage checkpoints lag the head by a fixed safety window, legacy checkpoints roll back once, removal notifications are explicit, and scan deduplication replays inclusion/removal state. The exact-trigger monitor now restores a transaction if it is canonically re-included after a removal. This prevents two opposite errors: acting forever on an orphaned precommitment and missing the same precommitment when it re-enters the canonical chain.

This is infrastructure rather than alpha, but it directly protects the highest-value forward tests. Exact issuer amounts and chain precommitments are the strongest current edge candidates; a reorg-induced false trigger would contaminate the immutable paper record. The capture daemons were restarted with the hardened code. Because the safety overlap makes every scan more expensive, the redundant polling fallback now runs every `10s`; low latency comes primarily from the websocket trigger, while polling supplies independence and backfill.

## Iteration 575 — forward attribution now separates variance harvest from financing/tracking noise (2026-12-17T05:35Z)

A new post-hoc attribution tool decomposes each leveraged-decay pair into the leveraged log return, beta times the underlying log return, the beta-adjusted residual, minute realized variance, the theoretical Avellaneda variance term, and an implied financing/expense/tracking residual. This matters because the raw paper PnL alone cannot distinguish true volatility-decay capture from directional hedge error, stale off-hours marks, financing structure, or noise.

The first overnight hour is scientifically uninformative and should not be interpreted as alpha: theoretical minute-variance capture is only about `0.13–0.14bp` for MUU/INTW because US cash markets are closed and measured variance is tiny. Most of the expected effect should occur during regular equity hours. This is now a pre-registered interpretation discipline: no economic conclusion will be drawn until the 24h horizon includes a full US trading session and at least one funding/rebalance cycle.

## Iteration 576 — exact venue specifications sharpen the leveraged-decay economic model (2026-12-17T05:48Z)

Binance's launch notice for `MUUUSDT` confirms three contract facts directly: eight-hour funding, ±2% funding cap, **0% interest-rate component**, and 25x maximum leverage. It also confirms that these TradFi perpetuals are exempt from the automatic move to one-hour funding when the cap is hit. This removes a major model uncertainty: there is no crypto-style 1bp/8h baseline funding cost built into the hedge.

The equilibrium logic is now sharper. Arbitrage capital can only erase the leveraged-decay carry indirectly by moving perp/spot premia far enough to create adverse funding or by eliminating execution liquidity. Small premia inside the funding deadband do not create funding at all because the interest component is zero. Meanwhile, the leveraged ETF's financing drag is embedded in the ETF/token NAV itself. This is a plausible structural inefficiency rather than a pure statistical pattern. The correct hypothesis is not “volatility decay is free”; it is “zero-interest perpetual margining may undercharge the financing and convexity cost embedded in leveraged-equity NAVs, after fees, depth, margin, and path risk.”

This also clarifies why inverse leveraged ETFs and bull leveraged ETFs play different roles in the research program. Bull leveraged funds are the cleaner decay/financing-drag shorts. Inverse leveraged funds can instead be attractive distribution-capture candidates because financing income increases distributable income. These are separate mechanisms and must not be blended into one generic leveraged-ETF thesis.

## Iteration 577 — historical funding materially taxes the leveraged-decay hedge (2026-12-17T05:58Z)

A reproducible validator now downloads Binance's official monthly funding archive and aligns every leveraged/underlying settlement. Positive funding is income to the short leveraged leg but a cost to the long underlying hedge; because the hedge is 2x notional, the pair cost is approximately `2 × underlying_rate − leveraged_rate`.

For July–November 2026, mean pair funding costs were large: MUU `0.941bp` per 8h (`~84.7bp` per 30 days), INTW `1.087bp` (`~97.9bp` per 30 days), SNXX `0.593bp` (`~53.3bp` per 30 days), while MVLL was slightly negative-cost/`benefit` at `-0.176bp` (`~-15.9bp` per 30 days). Median cost was zero for all four, meaning the cost is episodic and tail-driven rather than a constant carry.

This is a decisive falsification input. The earlier historical gross decay estimate of roughly `107–162bp/month` cannot be treated as implementable edge: funding alone consumed a large fraction of that range in three of four pairs, before taker fees, visible impact, rebalancing error, corporate actions, margin, or tail risk. The zero-interest-rate contract design does **not** imply zero financing cost in equilibrium; funding appears exactly where arbitrage/directional demand pressures the hedge leg. The forward test remains valuable, but the economically honest prior is now much weaker. A spot-bStock hedge rather than an underlying-perp hedge is the natural next comparison because it avoids recurring funding at the cost of much higher cash usage, wider execution, and corporate-action complexity.

## Iteration 578 — spot-hedged decay arm frozen; funding history corrected for asymmetric settlements (2026-12-17T06:12Z)

A Devin Review falsification correctly found that the first funding archive validation dropped underlying-only settlements whenever funding frequency differed. The corrected accounting includes every settlement in either leg and normalizes by elapsed time. Corrected July–November pair costs are MUU `~84.5bp` per 30 days, INTW `~98.1bp`, SNXX `~53.5bp`, and MVLL `-17.4bp` (a benefit). The qualitative conclusion is unchanged but now the accounting is settlement-complete.

A parallel **spot-hedged** leveraged-decay shadow was frozen before the first 08:00 UTC funding event. It shorts the same leveraged perpetuals but holds 2x underlying exposure in spot bStock instead of underlying perpetuals, so the underlying leg pays no recurring funding. Final immutable freeze hash `2aea21d74da70313364bed72c18013178c3a16a55662dd2ef7ddd4d9e333e29d`, timestamp `2026-12-17T05:54:42Z`, four complete openings. Earlier rows in the same artifact are fail-closed diagnostics from schema debugging and are not positions.

The first depth-aware liquidation snapshot is already economically important: approximately `-56bp` versus initial leveraged short notional, of which the mechanical roundtrip fee hurdle alone is about `48bp` (spot taker fees on 2x underlying notional dominate). Thus the spot hedge removes recurring underlying funding but pays a large upfront liquidity/fee toll. The forward comparison is now sharp: perpetual hedge accrues episodic funding cost, while spot hedge starts far underwater and must recover through avoided funding plus leveraged-leg funding income/decay. Neither arm is validated alpha.

## Iteration 579 — paired bull/bear leveraged-decay shadow discovered and frozen (2026-12-17T06:20Z)

External literature review surfaced a sharper implementation than hedging one bull LETF with its underlying: short equal dollar notional of the bull and inverse leveraged ETFs on the same benchmark. Hessel/Nam/Wang/Xing/Zhang report that this is directionally hedged to first order, benefits when volatility is high and autocorrelation is negative, and produced >1% mean monthly returns in several traditional ETF pairs before borrow/frictions. A 2026 leveraged-ETF cost study independently estimates single-stock LETF funding spreads around `6.8–9.8%` annually, supporting the economic source of the drag while warning that financing is real compensation for risk.

Binance already lists at least three paired perpetuals: SOXL/SOXS, TQQQ/SQQQ, and SKUU/SKDD. A preliminary official-archive reconstruction suggests large positive gross decay in SOX/SKH, but also showed extreme sensitivity to rebalance frequency and possible corporate-action/contract-adjustment artifacts. Funding validation is essential: short funding income was favorable for SOX (`~40bp/30d`) and QQQ (`~50bp/30d`), but strongly unfavorable for SKH (`~393bp/30d`) because SKDD funding was persistently negative. Therefore the historical result is a hypothesis, not validated alpha.

A forward paired shadow has now been frozen before the 08:00 UTC funding event: hash `7960f3ccb6800b8a4862f980f207559a7a7dcd6424bc0844ea8cd8389be23a89`, timestamp `2026-12-17T06:11:45Z`, three complete pairs, `$250` per leg. Initial depth-aware liquidation is about `-11.45bp`, almost exactly the mechanical roundtrip taker-fee hurdle. This is now the third parallel implementation arm: underlying-perp hedge, spot-bStock hedge, and paired bull/bear short. The comparison will test which financing/liquidity structure dominates in real forward data.

## Iteration 580 — paired-decay archive validation: strong but unstable, funding decisive (2026-12-17T06:35Z)

The paired-shadow reconstruction is now reproducible in `validate_paired_leveraged_decay_history.py`, using official Binance kline/funding archives and applying funding to the actual simulated short quantity at every settlement. This corrects the earlier ad hoc result where funding was treated only as an average overlay.

Results are not a clean stable edge. With daily rebalancing, net performance including funding was roughly QQQ `21bp/30d`, SOX `139bp/30d`, SKH `63bp/30d`; maximum drawdowns were large (`-160`, `-517`, `-228bp` of initial pair notional). Weekly/monthly rebalancing produced much higher headline returns, especially SOX/SKH, but the difference is mostly a **rebalancing-frequency/trend-exposure effect**, not pure volatility decay. Weekly/monthly results were also concentrated in November and had drawdowns up to roughly `-1200` to `-1900bp`. SKH funding was persistently adverse (`-431bp` cumulative under daily rebalancing), confirming that funding can dominate naive decay.

Falsification conclusion: the paired short is economically promising but not yet validated alpha. The pre-registered forward implementation uses weekly rebalancing, fixed `$250` per leg, policy hash `30e113291fe04b848208eaef595e96d875d73863fb6479d62919575fd03ab488`. The forward test must separate (1) true variance/daily-reset decay, (2) funding, (3) trend/rebalance exposure, and (4) corporate-action artifacts. The upcoming leveraged-ETF distribution ex-dates are a feature of the test, not noise, because Binance officially excludes leveraged ETFs from special dividend funding.

## Iteration 581 — causal paired validation hardened; headline instability exposed (2026-12-17 06:28 UTC)
- Devin Review exposed six correctness defects in the paired/spot validation stack: candle-open timestamps created lookahead, missing funding archives could still print successful returns, sparse price archives could be silently bridged, and spot/paired funding tape gaps could be hidden.
- Fixes are pushed in [PR #25](https://github.com/rexonce/marketzero/pull/25): causal close timestamps, funding-archive coverage checks, archive-gap rejection, exact mark coverage fail-closed checks, combined tape scanning, and prelaunch archive-gap handling. Full crossvenue test suite passes.
- Corrected causal validation still supports the paired-decay hypothesis but confirms it is unstable rather than established alpha. Net per 30d after fees/funding: daily QQQ `21.1bp`, SOX `138.5bp`, SKH `62.8bp`; weekly is much larger (`178.7/713.9/848.9bp`) but has severe drawdowns and contains trend/rebalance exposure, not pure variance harvesting.
- SKH daily funding alone was about `-432.5bp` cumulative, so carry can dominate naive decay. Weekly/monthly headline returns must not be interpreted as executable edge until forward rebalances, corporate actions, liquidation constraints, and exact funding are observed.
- Research conclusion: the strongest implementation candidate remains daily or weekly rebalancing only if forward evidence shows positive net carry after exact funding and depth. No live trading or alpha claim.

## Iteration 582 — volatility timing literature enters forward design (2026-12-17 06:52 UTC)
- External research confirms the paired short is not simply “volatility decay harvesting”: the literature says returns are strongest when underlying volatility is high and autocorrelation is negative, while financing/borrow costs can erase the edge. Funding in the perpetual implementation is the direct analogue of borrow cost.
- A causal trailing-volatility study on the three paired universes supports volatility timing: correlation of trailing 20-day implied-underlying volatility with next-day pair capture is about `0.23–0.24` in all three. High-volatility quartiles have mean next-day capture roughly `91bp/day` (SOX), `17bp/day` (QQQ), and `108bp/day` (SKH), versus low-volatility quartiles `26/3/22bp/day`.
- This does **not** validate the current fixed-notional implementation: log-based capture is not identical to linear short-position PnL after rebalancing. Leg attribution also shows directional exposure dominates: e.g. daily SOX cumulative bull price PnL `+3511bp` versus bear `-2902bp`. The weekly improvement may partly be trend/rebalance exposure, not pure decay.
- Pre-registered alternative arms are now immutable under `artifacts/paired_leveraged_decay_alternative_arms_policy_freeze.jsonl` (`ea85895f...`): no rebalance, fixed daily, fixed weekly, bear-heavy 2:1 weekly, and equity-scaled weekly. This turns the implementation question itself into a forward experiment instead of choosing the best backtest ex post.
- First exact funding forecast is frozen (`394e6f0f...`): paired arm expected first cashflow about `-$0.289` because SKDD/SKUU negative funding makes shorts pay; underlying-perp hedge about `-$0.032`; spot-hedged arm currently zero. These are forecasts, not settled cashflows.

## Iteration 583 — major mechanism correction: frequent fixed-dollar rebalancing can destroy decay capture (2026-12-17 07:03 UTC)
- A controlled ideal-ETF experiment using actual QQQ returns separated mechanical leveraged decay from traded-perp noise. Over the 44-day sample, fixed-quantity/no-rebalance ideal pair capture was about `410bp`; weekly fixed-dollar rebalancing captured `181bp`; daily fixed-dollar rebalancing captured essentially `0bp`. Traded TQQQ/SQQQ perpetuals were close (`396bp` no-rebalance, `158bp` weekly, `3bp` daily).
- Interpretation: the strong daily-rebalanced historical results were not evidence of mechanical decay capture. They were mostly funding plus noise/trend exposure. Daily resetting fixed dollar shorts buys back exposure after rallies and adds exposure after declines in a way that can cancel the compounding benefit.
- The implied-underlying estimator was validated: QQQ implied vs actual 1x returns correlate `0.9991`; trailing volatility estimates match (`170.4` vs `170.7bp/day`) and lag-1 autocorrelation is strongly negative (`-0.403`). This supports the literature's high-volatility/negative-autocorrelation regime hypothesis, but not a naive daily rebalance implementation.
- Forward consequence: the pre-registered no-rebalance, weekly, daily, 2:1, and equity-scaled arms are now scientifically important. The correct question is not “is there decay?” but “which rebalance rule captures it without reintroducing trend/tail exposure?” No alpha claim yet.

## Iteration 584 — MUU delayed activation remains inactive at 07:03 UTC (2026-12-17 07:05 UTC)
- Exact `UIMultiplierUpdated` scan over `2026-12-17T00:00–07:10Z` found no MUU events; multiplier remains `1.0039519680686277` with no pending multiplier. Thus the announced capital-gain activation has still not executed and the dilution/withholding discriminant remains untested.
- Chain state at `07:03Z`: raw supply `149,785.42155814`; hotwallet `85,149.21376251` (56.85%), cold28 `49,856` (33.28%), deposit-ceffu `8,570.40841064`, custody proxy `3,391.59597885`. No evidence of a new operator burn/mint in the current scan window.
- External monetization remains operationally constrained: Hotcoin reports trading active but deposits and withdrawals offline; prior KCEX/LBank deposit suspensions remain relevant. Even a mechanical credit would not yet have a clean external execution path.
- Repeating MUU activation reminder remains enabled; no live trades or policy rewrite.

## Iteration 585 — forward arm machine and dynamic allocation hypothesis are live (2026-12-17 07:35 UTC)
- The alternative-arm forward evaluator is implemented in [PR #25](https://github.com/rexonce/marketzero/pull/25) and running every five minutes. It reconstructs lot-level positions, applies exact funding at settlement boundaries, supports per-pair independent rebalances, and archives exact funding observations incrementally so historical tape scans remain bounded.
- Pre-registered dynamic scores (`cab9560d...`) rank the current regime as: SOX strongest (`weekly +10.1bp/day`, no-rebalance `+22.6bp/day` hypothetical), QQQ positive but small (`+1.7/+3.7bp/day`), SKH weekly negative (`-8.7bp/day`) because negative SKDD/SKUU funding costs about `17.4bp/day`, while SKH no-rebalance is only slightly positive (`+2.1bp/day`). These are hypotheses, not validated returns.
- A causal panel walk-forward ML check falsified unnecessary complexity: ridge using volatility/autocorrelation/capture/funding had IC `0.139`, worse than volatility-only `0.212`; persistence baseline IC was `0.172`. Cross-sectional IC is unstable because only three pairs exist. Conclusion: use simple volatility/funding rules until more forward data exists; deep learning is not justified here yet.
- Current forward snapshots before first funding show all equal-notional arms identical at about `-11.8bp` because no rebalance has occurred; bear-heavy 2:1 differs as expected because it has directional exposure.

## Iteration 586 — first exact funding settlement validates the causal forecast mechanism (2026-12-17 08:05 UTC)
- The first forward funding boundary was captured exactly. The archive detected the transition at `08:00:13.221 UTC` and selected the final causal pre-settlement mark at `07:59:59.309 UTC`; no fixed-grid assumption was used.
- Exact paired-arm result: SKDD funding rate was `-10.716bp` per 8h, producing a short-position cash cost of `-$0.2679425`; SKUU, SOXL/SOXS and TQQQ/SQQQ were exactly zero. This is the perpetual-market analogue of borrow/financing cost and confirms that funding can dominate naive volatility harvesting.
- Exact underlying-perp result: INTC funding rate was `+0.1772bp`; because the hedge was long INTC, cashflow was `-$0.0088974`. All other underlying legs were zero. The spot-hedged arm was exactly zero as forecast.
- Forecast verification: final causal T-4.1m forecast erred by only `+$0.003017` for the paired arm (`-$0.270959` forecast vs `-$0.267943` actual) and `+$0.000833` for the underlying arm. The frozen ladder converged monotonically: paired error fell from `+$0.0212` at T-75.9m to `+$0.0030` at T-4.1m; underlying error fell from `+$0.02325` to `+$0.00083`.
- Interpretation: this validates the funding measurement/forecast loop, not trading alpha. It shows the system can turn an exchange microstructure rule into accurate forward cashflow predictions. The economic hurdle remains large: at `08:04 UTC` paired equity was `-13.41bp` and spot-hedged equity `-61.48bp`, still dominated by entry/exit costs before any decay edge is proven.
- Alternative-arm accounting is working: before any rebalance all equal-notional arms had identical funding and equity, while the bear-heavy arm differed only through directional price exposure, exactly as designed.

## Iteration 587 — official funding mechanics corrected and forecast research formalized (2026-12-17 08:15 UTC)
- External documentation review produced an important correction: Binance says the displayed funding rate estimates the trailing eight-hour premium-index dataset, e.g. at 09:00 it uses 01:00–09:00 rather than only the post-08:00 interval. The empirical tape confirmed this: SKDD moved smoothly from `-10.716bp` at 07:59:59 to about `-10.715bp` immediately after 08:00 rather than resetting.
- This makes funding prediction a rolling-horizon state-estimation problem, not a simple intrainterval average. The first successful comparison therefore validates exact measurement and short-horizon convergence, but does not yet prove long-horizon predictability.
- A continuous append-only `funding_rate_forecast_v0_1` capture is now running every five minutes for all fourteen relevant leveraged/underlying perpetuals.
- A frozen model policy (`funding_rate_forecast_model_policy_v0_1`) pre-registers simple baselines (carry, 30-minute slope extrapolation, horizon-normalized slope) and explicitly gates ML: deep learning is allowed only if simple baselines fail across at least nine independent settlement batches. This prevents unnecessary complexity from masquerading as intelligence.

## Iteration 588 — residual-hedged decay becomes a live forward experiment (2026-12-17 08:35 UTC)
- Historical residual-hedge validation showed why unhedged paired shorts are not yet evidence of decay alpha: much of the apparent profit is directional drift. Hedging that residual with the underlying perpetual massively reduced drawdowns but also removed most naive profit.
- Daily residual hedging was regime-dependent, not universally positive: QQQ monthly net was `-87.6bp` in July, `-1.1bp` August, then `+51.8/+35.3/+38.2bp` in September–November. SKH was `+87.5bp` September and `+161.0bp` October, but `-123.2bp` in November as negative funding overwhelmed price capture. This is strong evidence for a volatility/funding-gated dynamic allocator rather than a static strategy.
- Threshold hedge versions had lower drawdowns but thousands of hedge adjustments and very high turnover; they are not economically credible without much better execution. Daily hedging is the cleaner first forward candidate.
- New causal capture was added for QQQUSDT and SKHYUSDT futures depth/mark data. A live generic funding tailer now records exact settlement transitions for all sixteen relevant symbols without rescanning historical tapes.
- A new immutable forward experiment (`residual_hedged_decay_shadow_v0_1`, freeze `5966eec3...`) opened research-only paper positions at `08:31:11 UTC`: short equal-dollar TQQQ/SQQQ and SKUU/SKDD, with two independent hedge arms — daily 22:00 UTC residual hedge and 10% threshold hedge. Initial snapshots are correctly negative because entry/exit cost is charged immediately; no edge is claimed.

## Iteration 589 — historical funding forecasting validated, ML only marginally useful (2026-12-17 09:05 UTC)
- The funding-rate forecasting problem is now backed by a large causal historical laboratory, not just one settlement: minute-level premium-index archives for nine relevant perpetuals were matched to 1,643 public funding settlements in October–November and scored at frozen horizons from 15 minutes to 440 minutes.
- Simple causal interval-mean forecasts are strong near settlement. Across all symbols, MAE is about `1.03bp` at T-60m and `2.53bp` at T-4h. Among economically nonzero events, sign accuracy remains around `99%` at T-60m and about `90%` at T-4h when the prediction itself clears a 1bp threshold.
- A naive zero-rate baseline has low unconditional error because many funding rates are exactly zero, but it misses essentially all carry. The interval model is therefore economically meaningful despite only modest aggregate MAE improvement.
- Historical persistence of prior completed funding rates is weak: a trailing 21-settlement mean has about `5.1bp` MAE on >1bp events versus `2.5bp` for the T-60m interval predictor. Current premium-index information dominates stale funding history.
- A first ridge model trained on October and tested on November improves long horizons (`2.32bp` vs `3.25bp` interval-mean MAE at T-4h) but is worse than simple causal predictors at T-15m (`0.79bp` vs `0.52bp`). This is not yet evidence for deep learning; it suggests horizon-specific simple models, not a monolithic black box.
- Important caveat: the funding targets are reconstructed/validated from public minute premiums and official funding archives. The experiment is legitimate causal validation, but corporate-action/off-hours effects and the small two-month sample still limit confidence. Live forward forecasts remain the decisive test.

## Iteration 590 — live displayed funding mechanics reconstructed; naive slope falsified (2026-12-17 09:35 UTC)
- The live Binance displayed funding rate was reverse-validated against minute premium archives: a rolling eight-hour linearly recency-weighted premium reconstruction matches recorded websocket funding rows with roughly `0.13bp` MAE for SKDD, `0.005bp` for INTC, and exact zero-clamped agreement for TQQQ in the sampled window. This validates the causal mechanism rather than guessing from one settlement.
- Historical validation of the exact real-time observables used by the live forecaster is less flattering: simple `carry` has `2.29bp` MAE at T-60m and `2.97bp` at T-4h, much worse than raw current-interval premium predictors. The displayed rate is stale by construction because it includes prior-interval samples.
- Sign information remains useful: carry gets about `96%` of >1bp events directionally correct at T-15/60m and still about `84–86%` at T-4/6h among predictions that themselves clear 1bp. It is useful for gating, not exact cash forecasting.
- The pre-registered `slope30_linear` predictor is falsified historically: extrapolating the last 30 minutes worsens error monotonically (`2.60bp` at T-60m, `4.99bp` at T-4h, `9.52bp` at T-440m). Horizon normalization helps but remains worse than carry. The 16:00 forward evaluation should therefore treat slope failure as expected, not as noise.
- Research implication: the best live model must either reconstruct current-interval premium from depth/impact data or use a horizon-specific correction to displayed carry. Raw carry is a useful risk gate but not enough for superintelligence-grade forecasting.

## Iteration 591 — impact-premium forecaster expanded to leveraged decay universe before the 16:00 test (2026-12-17 10:45 UTC)
- The mature causal impact-premium freezer in [PR #35](https://github.com/rexonce/marketzero/pull/35) is now causally freezing forecasts for the leveraged-decay universe as well as the original equity-perp universe: TQQQ/SQQQ, SKUU/SKDD, SOXL/SOXS, INTW/MVLL/MUU/SNXX, plus QQQ and SKHY. This directly addresses Iteration 590's requirement to reconstruct current-interval premium instead of relying on stale displayed carry.
- Meta-analysis of the first four automatic settlement evaluations is cautionary but useful. In clean coverage at 1–2h, the best simple variant usually has MAE about `0.09–0.36bp`; at 2–4h about `0.12–0.54bp`; at 4–8h about `0.16–0.62bp`, depending on settlement/regime. `offhours_30m_median_weighted` is the most consistent simple variant, while raw stream persistence is sometimes competitive but structurally stale early in intervals. Rows are repeated overlapping freezes, so these are forecast observations rather than independent statistical samples.
- The first expanded row at `10:27:44 UTC` already shows why stale carry is dangerous: SKDD displayed funding was `-12.31bp`, while the current-interval 30m impact/offhours forecasts were only about `-1.17bp`. Conversely QQQ displayed zero while raw mechanism forecasts were positive. These are hypotheses to be falsified at 16:00, not trading signals.
- A separate lower-cost minute-bar impact recorder is now running as research infrastructure in [PR #25](https://github.com/rexonce/marketzero/pull/25), but it is not yet the canonical forecasting input: its triangular reconstruction differs modestly from the mature event-level pipeline and must be validated before replacing the heavier scanner. No live trades or alpha claim.

## Iteration 592 — external research sharpens the two main structural hypotheses (2026-12-17 11:00 UTC)
- New literature review directly supports the loop's falsification-first design. Belobrad/Vojtko's 2026 TQQQ/SQQQ study finds that borrow costs materially reduce volatility-decay profits and that post-cost returns concentrate in a few high-volatility periods. An independent replication is even harsher: daily close rebalancing produced only `0.36%` annualized before borrow and `-1.63%` after stylized `1%/3%` borrow on the same 2015–2026 window; weekly rebalancing was sometimes positive but fragile and exposed to severe trend tails. This independently confirms Iteration 583: daily resetting can destroy the compounding leak, while weekly/no-rebalance arms are different trades with real tail risk.
- The same replication adds a financing decomposition directly relevant to perpetuals: the short pair collects fund expense ratios but pays approximately the risk-free/financing rate through the leveraged-funding structure. In our Binance implementation, positive/negative perpetual funding is the direct analogue of borrow/financing cost. Therefore funding is not a nuisance term; it is one of the strategy's central state variables.
- The older Journal of Trading paper remains the theoretical prior: leveraged-pair short returns should be strongest when volatility is high and weighted autocorrelation is negative. That supports the pre-registered volatility/funding-gated allocator, but the newer implementation literature warns that this prior is easy to overstate after costs.
- Tokenized-equity research adds two important measurement constraints. Dombrowski/Arshadi's 57-xStock study finds a UTC date-labeling offset can destroy inference, token price-to-NAV deviations revert with a half-life around `0.4` trading days, and exchange-closed intervals show approximately zero beta because off-hours depth is insufficient for true price discovery. This validates our strict timestamp alignment and explains why off-hours basis/premium behavior cannot be treated like regular-session price discovery.
- CF Benchmarks' public xStocks corporate-action methodology independently confirms the raw-balance/multiplier state machine: raw balances do not change for corporate actions, effective token exposure is raw balance times a global multiplier, and multiplier adjustments are applied before the ex-date with versioned pending/effective records. This is analogous rather than direct evidence for Binance bStocks, but it strongly supports the corporate-action seam framework used in the CRM/SPY/MUU experiments.
- Research consequence: prioritize forward validation of weekly/no-rebalance and funding-gated arms, treat daily rebalancing as a control rather than the expected best implementation, and require tokenized-market timestamp/depth sanity checks before any basis or corporate-action inference. No live trades or alpha claim.

## Iteration 593 — reconstructed actuals make the impact-forecast verdict more honest (2026-12-17 11:15 UTC)
- A direct audit showed the automatic stream-proxy actual is not identical to independent premium-index reconstruction. Across the first four scored settlements, proxy-minus-reconstructed differences had MAE about `0.03–0.12bp`, with isolated deviations up to `0.30bp`. Since those differences are the same size as the best forecast errors, the earlier stream-proxy metrics were partially circular.
- Re-evaluating `9,322` immutable forecast/symbol/variant observations against reconstructed funding actuals gives a more conservative but still meaningful result in clean coverage: `offhours_30m_median_weighted` MAE is about `0.233bp` below 1h, `0.311bp` at 1–2h, `0.400bp` at 2–4h, and `0.518bp` at 4–8h. Correlation is strong below 1h (`~0.81`) but weak at 4–8h (`~0.02` for the best MAE variant), meaning long-horizon low MAE partly reflects many zero outcomes rather than economically strong prediction.
- This is exactly the kind of anti-overclaim loop required for superintelligence-grade research: the mechanism is real and short-horizon forecasts are useful, but the first flattering evaluation was contaminated by using the exchange's own trailing estimate as the target. Reproducible evaluation is now implemented on [PR #35](https://github.com/rexonce/marketzero/pull/35) and written to `artifacts/binance_impact_funding_reconstructed_eval.json`.
- The low-cost minute impact recorder was also validated against the mature event-level reconstruction for SKDD in hour 10: minute-level MAE only `0.056bp`, correlation `0.99995`. Missing 10:00–10:08 rows explain most of the earlier triangular-weight discrepancy; those rows are being backfilled causally from immutable tape. The minute recorder is therefore promising infrastructure, but still not a trading signal.

## Iteration 594 — MUU activated late; the mechanical seam was real but entitlement remains unproven (2026-12-20 10:10 UTC)
- Exact public-chain evidence now shows the delayed MUU multiplier was precommitted at `2026-12-17T07:23:11Z` in tx `0xba7909ed16fee52cb88bfd6a7d67aa5ecbcc8d776bc7e129e7b9f770f94a5787`, effective `07:30:00Z`: cumulative multiplier moved `1.0039519680686277 -> 1.0378163437016619`, a ratio increment of `337.3107bp`. The public RWA API did not reflect the new multiplier until about `08:51:26Z`, so exact chain scanning beat the venue API by roughly 81 minutes.
- The increment is between the frozen no-dilution gross scenario (`356.64bp` using the frozen reference) and global-dilution scenario (`297.46bp`), so the multiplier alone does not prove tax/dilution treatment. However market prices did **not** make a wealth-neutral activation jump: MUU perp was unchanged across the exact activation second, and after 30 minutes its small decline was consistent with the underlying MU move rather than a `337bp` quantity adjustment.
- Applying the already frozen hypothetical $10k long-bStock/short-perp measurement and fixed cost rules to the actual delayed activation gives a very large mechanical treatment-control difference: about `$378` at +60s, `$378` at +5m, `$377` at +30m, and `$390` at +2h, with visible exit depth complete at those exact timestamps. This is the strongest mechanical seam evidence so far, but it is **not validated executable alpha**: the control/treatment comparison measures chain-multiplier mechanics, while customer entitlement, post-record eligibility, operator internal adjustment, withdrawal recognition, queue position, and saleability remain unproven.
- Operational interpretation also changed: the operator burned a large amount of inventory before activation but did not fully neutralize post-record supply; final pre-activation supply remained `149,785.42155814` versus record supply `138,440.47121687`. Thus the seam was not purely theoretical, but the public data still cannot prove a non-operator user could harvest it.
- Infrastructure consequence: exact low-latency chain precommitments are now validated as economically important data, not just forensic evidence. The `2026-12-17` VM sleep created a capture gap until `2026-12-20T10:04Z`; the supervisor has restarted critical capture daemons and the current spot/futures/multiplier/precommitment tapes are live again. This gap limits continuous forward evaluation but does not alter the immutable activation evidence above.

## Iteration 595 — Retrospective funding validation recovered the missed 16 UTC checkpoint, but only as a small-sample result (2026-12-20 10:25 UTC)
- The VM slept before the first `2026-12-17T16:00Z` funding checkpoint, so live exact settlement capture and the SPY snapshot-race freeze were missed. This is an operational failure of the forward loop: SPY race evaluation is evidence-insufficient, not negative evidence. Capture daemons were restarted at `2026-12-20T10:04Z` and a new hard checkpoint is scheduled for `2026-12-20T16:05Z`.
- Public Binance minute-premium archives were backfilled through `2026-12-19` for 22 equity/leveraged perpetuals. Reconstructed funding now lets the frozen impact forecasts be scored despite the live-capture gap. These are overlapping forecast observations, not independent trading outcomes.
- Deduplicated to the latest frozen cutoff per symbol/settlement, clean-coverage reconstructed validation gives `offhours_30m_median_weighted` MAE `0.201bp`, bias `-0.073bp` over 70 symbol-settlement pairs. Across 21 reconstructed nonzero events (`abs(actual)>=0.5bp`), sign was correct in 21/21 for that variant. This is encouraging but **not yet statistically strong**: most pre-restart rows were only about one hour before settlement; the first long-horizon sample is one boundary with 20 symbols.
- The important long-horizon case is `2026-12-17T16:00Z`, where the last freeze was about 4.73h before settlement. SKDD reconstructed actual funding was `-7.784bp`; the ensemble mean forecast was `-8.994bp` (error `-1.210bp`) and the off-hours median forecast was `-5.452bp` (error `+2.332bp`). GOOGL/CRCL/INTC/NVDA smaller nonzero signs were also correct. This is the first real long-horizon forward reconstruction success, but one boundary cannot establish alpha.
- The independent custom minute-impact forecaster froze only the 300-minute horizon before shutdown. For SKDD its `mean60` forecast was `-6.502bp` versus reconstructed actual `-7.784bp` (error `+1.282bp`), while `last1`, `mean15`, and interval-mean overestimated the negative rate. Across 14 covered symbols, mean absolute errors at that single horizon were: zero-future `0.640bp`, mean60 `1.028bp`, last1 `1.122bp`, interval mean `1.243bp`, mean15 `2.188bp`. This supports the triangular/off-hours design over naive persistence but remains one-boundary evidence.
- Forward paper positions continued only insofar as immutable state existed; the sleep prevented exact funding capture and scheduled rebalances. Current marks are therefore diagnostics, not valid completed forward tests. Residual-hedged snapshots are explicitly `incomplete_coverage`; alternative allocation arms are `incomplete_fail_closed`. The simple paired leveraged-decay shadow is about `+49bp` on initial leveraged short notional at the latest mark, but funding coverage is incomplete and rebalancing did not operate during the gap, so this must not be interpreted as validated profit.
- Operational-review hardening was merged into the archived loop: compressed tape reading, exact RWA supervisor process matching, funding-tailor stale-mark protection, daily-archive backfill, passive-timeout execution accounting, ProShares direct-equity/derivative exposure classification, race-tape spaced-key parsing, and reset-scheduler clock arithmetic. These fixes matter because the loop is now being judged on operational completeness as much as model quality.

## Iteration 596 — weekend orderbook-EWMA research exposed a major input bug and a better causal forecast (2026-12-20 10:45 UTC)
- Official Binance TradFi documentation materially changes weekend funding interpretation. During underlying weekends/holidays/closures, equity TradFi Price Index is not a fixed external reference: it is derived from the orderbook Impact Mid Price, smoothed by EWMA, with movement limits. The regular mark-price rule still applies in this mode, and each raw Premium Index point is multiplied by `0.5` before averaging. Therefore a weekend premium is partly reflexive: if the book stays still, the index converges toward the book and the raw premium mechanically decays rather than persisting.
- This means the prior persistence-style weekend forecasts can overstate large premiums. A new `ewma_orderbook` model has been added to the immutable minute-impact freezer: it estimates the causal EWMA convergence rate from already observed minutes, models the no-arbitrage impact-spread equilibrium `-(impact_ask-impact_bid)/(2*index)`, and projects the latest deviation forward with exponential decay. It is a causal hypothesis, not yet validated alpha.
- The same external research exposed a more serious measurement bug: Impact Margin Notional is not universally `$4,000`. Official funding documentation defines `IMN = 200 USDT / initial-margin-rate at maximum leverage`, so it is `200 * maximum leverage`. Launch notices are not enough because leverage tiers changed. Current DefiLlama/Binance trading-parameter snapshots on 2026-12-20 imply examples such as SKDD/SKUU/TQQQ/SQQQ/MVLL at 20x (`$4,000` IMN), SOXS/INTC/INTW/MUU/SNXX/QQQ at 25x (`$5,000`), SOXL/MRVL/MU/SKHY at 50x (`$10,000`), and SNDK at 75x (`$15,000`).
- The immutable impact-minute schema was therefore versioned to `impact_premium_minute_v0_3`; older rows are preserved but must not be interpreted as exact official impact premiums. This is a significant falsification of the prior custom-impact measurements and exactly why external documentation research is part of the loop. The mapping is still a point-in-time static snapshot and needs an auditable rolling leverage-parameter recorder.
- Because the VM capture gap removed most of the current funding interval, today's custom minute-impact rows will be explicitly frozen as `diagnostic_incomplete_interval` with `executable_eligible=false` rather than hidden or treated as valid trading signals. They can still test predictive mechanics honestly at 16:00, but they cannot qualify as executable evidence.
- No live trades or alpha claim. The immediate falsification test is whether `ewma_orderbook` beats `last1`, `mean15`, `mean60`, interval mean, and the mature impact forecasts at the `2026-12-20T16:00Z` boundary despite incomplete coverage.

## Iteration 597 — official trailing-rate semantics and orderbook-EWMA alpha falsify another shortcut (2026-12-20 11:25 UTC)
- The first corrected horizon-300 diagnostic freeze succeeded exactly at `2026-12-20T11:00:15Z`: 96 rows for boundary `1797782400000` across 16 symbols and six models, all explicitly `diagnostic_incomplete_interval` with coverage `0.0667` because the capture gap removed most of the funding interval. No rows were overwritten and no repair was needed.
- External Binance documentation falsified a tempting calibration shortcut: the websocket/displayed funding rate is an estimate over the trailing eight hours of premium-index data, not the accumulated premium of only the current settlement interval. At 09:00 it uses 01:00–09:00, not 08:00–09:00. Therefore it must be evaluated as `displayed_persistence`, but it cannot be inverted as current-interval past contribution. This also explains why raw displayed carry is structurally stale early in an interval.
- A mathematical review falsified the first `ewma_orderbook` equilibrium interpretation. The official premium is piecewise: when the index is inside the impact bid/ask band it is exactly zero; it does not converge to a negative half-spread equilibrium. The linear model is retained only as a falsifiable baseline. The new `ewma_orderbook_piecewise` model converges the index toward impact mid and zeroes the premium after it enters the band.
- A second causality bug was removed before the next freeze: missing elapsed minutes are no longer backfilled with the current premium in EWMA models. Missing historical positions are zero-imputed as an explicit conservative diagnostic; only genuinely future positions are projected. This is less flattering but much more honest.
- Reconstructing correct leverage-dependent impact minutes from immutable live tape (`10:04–11:16 UTC`) gives a strong mechanical validation: estimated EWMA alpha is almost exactly `0.0582` per minute across all 16 symbols, implying an index half-life of about `11.6` minutes. This is consistent with the live estimator (`~0.059`) and is now one of the cleanest exchange-microstructure measurements in the project.
- The same reconstruction shows minute premium autocorrelation around `0.958`, minute impact-mid return autocorrelation around `0.122`, and essentially no useful predictive effect from the current index gap on the next mid move. Extreme positive/negative mid-return quintiles continue by roughly `+1.1/-0.9bp` on the next minute in this small sample. Because symbols share market-wide shocks, this is only a hypothesis; it is now frozen as `ewma_momentum_piecewise` with fixed ex-ante decay `0.12` rather than tuned after outcomes.
- The official leverage/IMN correction is stricter than Iteration 596 initially states: the mapping is now from Binance's public brackets endpoint, captured hourly in append-only snapshots, and the live minute schema is `impact_premium_minute_v0_5`. The v0_4 numerical premiums were mostly correct, but v0_4 metadata incorrectly repeated the last symbol's IMN; v0_5 records per-sample IMN correctly.
- GitHub visibility was repaired: [PR #25](https://github.com/rexonce/marketzero/pull/25) was reopened and updated as the consolidated cross-venue/funding validation branch, [PR #42](https://github.com/rexonce/marketzero/pull/42) carries the leverage-dependent impact measurement corrections, and [PR #41](https://github.com/rexonce/marketzero/pull/41) carries operational archive/report infrastructure. No merge, live trading, or alpha claim.
- Next hard falsification checkpoint remains `2026-12-20T16:05Z`: compare simple displayed, mature impact, custom static-piecewise, momentum-piecewise, and persistence forecasts against exact post-boundary stream evidence, with overlapping rows treated as observations rather than independent statistical samples.

## Iteration 598 — orderbook-EWMA rate identified at one-second resolution; causal minute backfill validated (2026-12-20 11:40 UTC)
- High-frequency alignment of immutable depth and mark tapes gives a much sharper mechanical result than the minute-level estimate: consecutive one-second index moves regress on the contemporaneous impact-mid/index gap with alpha `0.000998` per second (median ratio `0.0009995`, correlation `0.994`). This is almost certainly the exact operating parameter `0.001` per second, equivalent to `0.058264` per minute and a half-life of about `11.55` minutes. The forecaster fallback now uses this measured one-second EWMA rather than the older ad-hoc `0.13` per minute.
- This is an example of the intended loop working: official documentation gave the mechanism but not the parameter; immutable market tape plus causal reconstruction recovered the parameter with high precision. It remains an inference, not an officially published constant, and the rolling estimator remains as a diagnostic in case Binance changes the mechanism.
- A causal backfill of missing impact-premium minutes from immutable depth/mark tape was dry-run validated before writing: across `656` overlapping live minute rows the mean and max absolute premium difference were both exactly `0.0bp`. The backfill then appended `704` missing `impact_premium_minute_v0_5` rows without overwriting existing rows. This increases the information available to the noon/16:00 freezes while preserving append-only provenance (`backfill_complete_minute=true`).
- Important interpretation: backfilled rows are causally valid for future freezes because they are derived only from raw tape that existed before those minute closes, but they were not available to the original live tailer at the time. The provenance field makes this distinction explicit rather than hiding it.
- The review automation is currently degraded: the findings API returns repeated HTTP 502 errors even though a new PR25 review completed. No findings are being guessed or triaged without retrieval; time-critical append-only freeze work continues while retrying the review channel.

## Iteration 599 — Omega attachments read as a validation blueprint, not as alpha evidence (2026-12-20 12:00 UTC)
- The user-supplied Omega files were read in full and integrated as a research-only gate in [PR #43](https://github.com/rexonce/marketzero/pull/43). Their most important contribution is not a profitable model; it is a stricter causal validation contract.
- `hierarchy.py` is the right representation contract for the next stage: explicit UTC decision closes, missing slots preserved, no interpolated candles, incomplete higher-timeframe candles invalidated, and higher-timeframe context available only after its closing print. This matches MarketZero rule zero more strictly than many ad-hoc feature pipelines.
- `metrics.py` exposed two genuine reporting defects in the repository: first-bar losses were invisible to `max_drawdown`, and Sortino normalized by only negative periods rather than downside RMS over all periods. Both are now corrected and regression-tested. Historical performance summaries produced before this correction must be treated as potentially optimistic in those two fields.
- `omega.py` is not superintelligence and not an execution model. It is a small purged walk-forward logistic benchmark with train-only interaction discovery, fold audit metadata, package versions, and input/source hashes. Its proper role is adversarial: any deeper model must beat this simple causal benchmark after realistic cost before activation.
- Replication on cached BTC 4h data through `2025-12-31T00:00Z` at a 24h horizon gave pooled OOS Brier `prior=0.249500`, `base=0.248682`, `hierarchy=0.249062`, `interactions=0.250178`. Fold inspection shows the interaction model can help in one regime and degrade sharply in another. This is evidence for regime instability and interaction overfitting, not hidden alpha.
- The Omega conversation's larger vision remains the correct long-term direction: hierarchical representation, world-model evaluation, symbolic/neural discovery, memory of negative results, adversarial validation, and promotion gates. The current MarketZero loop is strongest in measurement integrity, funding/corporate-action mechanics, immutable forward freezes, and falsification memory; it is still missing a validated deep market representation, an execution-aware world model, and autonomous discovery that repeatedly beats simple causal baselines.
- The user's constraint against self-modifying source is preserved: Omega may improve research artifacts, hypotheses, datasets, forecasts, and memory, but must not rewrite its own source autonomously. Source changes remain reviewable pull requests.
- Immediate roadmap consequence: use the Omega benchmark as a promotion gatekeeper while continuing the live funding/distribution loop. Do not activate deep learning merely because it trains; activation requires forward causal predictions that beat `prior`/`base` and survive execution cost, depth, adverse selection, and multiple-comparison controls.

## Iteration 600 — self-supervised order-book representations reproduce part of VOMA, but not direction (2026-12-20 12:55 UTC)
- The first causal VOMA-inspired pilot passed adversarial review only after real leakage fixes: masked levels had influenced normalization statistics, labels needed both event-time and receipt-time delay bounds, caches needed exact preprocessing/input fingerprints, and holdout windows had to begin strictly after the train boundary. The initial positive-looking row is therefore superseded, not cited as evidence.
- The merged pilot in [PR #47](https://github.com/rexonce/marketzero/pull/47) shows masked order-book reconstruction is genuinely learnable: on the scaled weekday run, test reconstruction MSE improved from random `1.830` and interpolation `0.809` to pretrained `0.500`. Reconstruction success alone remains meaningless for trading.
- The first scaled eight-hour weekday validation (`91be54416ff6f37b4ce0de07c44bdee25be6e061609e8ab03d0d154855f82ae0`, 24,176 windows) reproduced part of the VOMA result locally: frozen pretrained representations improved volatility decodability over an identical random encoder. Directional transfer remained weak and interval-crossing. A fixed weekend run showed larger positive transfer, but weekend tape is a different orderbook-EWMA regime and does not generalize to weekday execution.

## Iteration 601 — simple baselines dominate the order-book representation; external JEPA research converges on the same wall (2026-12-20 13:10 UTC)
- Important correction to Iteration 600: the volatility gain over a random encoder is real, but it is **not sufficient evidence of a useful representation**. A one-feature ridge using only trailing window realized volatility predicts future 10-second volatility much better than the pretrained 128-dimensional encoder probe: Pearson `0.7335` versus `0.5846`, rank `0.7839` versus `0.6399`, and R² `0.6616` versus `0.4577`. Thus the encoder preserves volatility information but currently destroys or fails to exploit information already present in a trivial volatility-clustering feature.
- External research independently supports this exact caution. The 2026 JEPA feasibility study reports that self-supervised representations can match supervised encoders yet never beat simple linear baselines or transaction costs; LOB order-flow signal is strong but decays within seconds, liquidity-taking economics are negative, and latent volatility/energy is weaker than trailing realized volatility. LOBench is more positive about frozen representation transfer across China A-share datasets, but its tasks are reconstruction/trend/imputation rather than net-of-cost executable alpha.
- A new causal order-flow baseline on the same eight-hour weekday tape (386,676 observations) shows simple top-of-book depth imbalance/microprice deviation has mean Spearman IC around `+0.090` at 5s, `+0.063` at 10s, and `+0.038` at 30s. This is real predictive structure, but top-minus-bottom quintile moves are only about `1.4–2.2bp` in the best short-horizon cases, so spread/fees can consume the edge. Volume-intensity effects at longer horizons are volatility/regime hypotheses, not directional alpha.
- Consequence for the singularity loop: deep learning must not be scaled merely because reconstruction improves. The minimum promotion gate is now explicit — beat random encoder, interpolation, trailing-volatility ridge, simple order-flow imbalance/linear ridge, multi-period walk-forward, and realistic execution constraints. The most promising alpha direction remains structural/venue inefficiency (funding mechanics, corporate actions, leveraged-ETF distribution/decay, cross-sectional relative value), not liquidity-taking directional HFT.
- No executable alpha or live trading authorization exists.

## Iteration 602 — dividend-fair funding research gives the leveraged-distribution experiment a rigorous settlement mechanism (2026-12-20 13:35 UTC)
- External research found a directly relevant 2026 preprint, *Basis-Only Funding Is Not Dividend Fair: Settlement Design in Crypto Equity Perpetuals* (`arXiv:2610.22839`). Its core result is mathematically important for this project: predictable dividends are event atoms, and no absolutely continuous premium-index funding path can replicate those atoms across arbitrary entry/exit intervals. Dividend fairness requires an explicit event credit/payment, total-return or dividend-adjusted mark, dividend accrual account, or an equivalent singular settlement mechanism.
- The paper separates two roles that coincide for ordinary crypto but split for equities: basis control and cash-flow settlement. Its venue-native evidence reports a discrete Binance special-dividend funding atom on covered ordinary-equity events and no such atom on standard premium-index venues. It emphasizes this as settlement measurement, not arbitrage net of fees.
- Binance's current official methodology independently supplies the key operational facts: US-equity special funding is processed around 20:00 ET on the day before ex-date after a reduce-only/tightened-deviation window; ETF dividend amounts are estimated best-effort; and **leveraged ETFs are explicitly excluded from special dividend funding**. Kraken xStocks documentation corroborates the broader venue-design pattern of realizing cash-flow corporate actions through discrete funding payments.
- This materially strengthens the theoretical basis for the existing leveraged-distribution forward experiment. A long-bStock/short-leveraged-perp pair is not merely a naive “free dividend” idea: it tests a concrete settlement mismatch in which the bStock side may receive multiplier/reinvestment economics while the short perpetual benefits from the ex-price drop without paying a symmetric special-funding adjustment. This is still only a hypothesis because pre-event basis compensation, eligibility/record-date treatment, withholding, operator adjustment, queue/capacity, and post-multiplier hedge drift can erase it.
- A new exact falsification target emerged: the paper reports observed atoms as approximately `-D/(Mark-D)`, while current Binance documentation states `-D/M` with `M` the real-time mark at execution. These differ slightly for nonzero dividends. Future ordinary-equity special-funding rows should discriminate the exact denominator rather than assume either formula.
- Research consequence: structural settlement/corporate-action inefficiency remains a higher-priority alpha candidate than deep directional order-book prediction. The correct forward question is not whether prices drop on ex-date — they should — but whether bStock multiplier credit plus perpetual price/basis/funding paths leave a residual transfer after all costs, eligibility constraints, hedge drift, and capacity limits. Full synthesis is in `docs/dividend_fair_funding_synthesis.md`.

## Iteration 603 — control-group capture expanded before the first QQQ/SMH/AVGO snapshot; a supervisor false-positive was fixed (2026-12-20 13:40 UTC)
- The new Binance bStock notice creates an imminent controlled experiment: QQQ/SMH/AVGO have a record snapshot at `2026-12-21T01:00Z`, VST at `2026-12-22T01:00Z`, and STX/SQQQ/TQQQ at `2026-12-23T01:00Z`. QQQ/AVGO/SMH/VST/STX are useful control or special-funding comparisons, while SQQQ/TQQQ are the leveraged-ETF exclusion treatment group.
- High-frequency spot race capture and low-frequency spot execution capture were expanded to QQQ/SMH/VST/STX in addition to existing AVGO/EWY/control and leveraged symbols. High-frequency depth1s capture now includes those symbols as well. Rows are already appearing in the public-mirror race tape; this is capture infrastructure only, not a trading decision.
- A real operational bug was found and fixed: the supervisor checked merely for the string `binance_spot_leveraged_depth1s`, which also appears in exact-trigger evaluator command lines. That meant the high-frequency spot recorder could die while the supervisor falsely considered it alive. The process match now requires the actual recorder command and output directory. This is exactly the kind of operational falsification that matters more than model complexity.
- No live trades or alpha claim. The purpose is complete causal evidence for the upcoming snapshot/special-funding control-treatment experiment.

## Iteration 604 — exact precommitment capture was operationally blind; websocket decoding is now direct (2026-12-20 14:00 UTC)
- A critical infrastructure falsification was found: public BSC RPC endpoints impose archive/rate limits, while the old precommitment artifact checkpoint was hundreds of thousands of blocks behind after VM sleep. The polling scanner therefore could not catch up, and the websocket watcher was subscribed but depended on the failing archive scan instead of decoding the event log itself.
- The websocket watcher now decodes multiplier precommitments directly from the subscription log and appends the exact event without requiring an archive scan. Block timestamps remain explicitly missing until a later confirmed scan enriches them; this is preferable to silently dropping live evidence.
- The unconfirmed stream is being rotated to an explicit v2 artifact rather than overwriting immutable history. The v1 artifact remains a truthful record that coverage ended around its last checkpoint; v2 starts a new coverage epoch. This is an evidence-health repair, not alpha and not a trading decision.
- Scientific lesson: operational blindness is itself part of epistemic state. A financial scientist must know when its instruments are broken; capture volume is not intelligence if coverage integrity is unknown.
