# FMRB-1 Feasibility Audit — Financial Meta-Research Benchmark

Date: 2026-12-21  
Status: pre-preregistration feasibility audit. No FMRB implementation or validation exists.

## 1. Purpose

MZIB-0 through MZIB-5 established that the current synthetic hidden-law/power-weight program is narrow, regime-dependent, and partly vulnerable to noise-floor fingerprints. The next scientifically useful step is not another synthetic benchmark designed to make adaptation win. It is a real financial meta-research benchmark that asks a narrow, falsifiable question:

> Does accumulated experience from previous financial prediction experiments improve the selection of later prediction experiments, beyond strong fixed, random, within-program, and non-contextual controls?

This remains predictive research validation only. It is not paper trading, not execution validation, and not authorization for orders.

## 2. Data inventory

### U.S. equities

- Local universe: 51 daily CSVs, including 50 non-SPY equities plus SPY.
- Uniform coverage in sampled files: 2,249 rows, `2018-01-02` through `2026-12-11`.
- Schema: `date, open, high, low, close, volume`.
- Limitation: static current-ticker list; explicit survivorship bias. Suitable for mechanism research but not economic claims.

### Crypto

- Local 4h universe: 22 CSVs; 18 continuously current assets survive the existing loader's history/delisting filters.
- Aligned pilot universe: 13,511 bars per asset, `2020-10-15` through `2026-12-14`.
- Assets used in the public development pilot: BTC, ETH, BNB, XRP, ADA, SOL, DOGE, TRX, LINK, LTC, ATOM, ETC, XLM, NEO, AVAX, DOT, UNI, AAVE.
- Limitation: static survivor universe; LUNA/FTT-type failed or migrated assets are absent. This is acceptable for a predictive model-selection benchmark only if disclosed, not for profitability claims.

### Potential disjoint validation cohort

A data-availability probe of Binance Vision monthly archives identified 39 additional candidate USDT spot assets with monthly 4h archives present in both January 2022 and January 2025:

ALGO, AXS, BAT, BCH, CELO, CHZ, COMP, CRV, DASH, DYDX, ENJ, ENS, FET, FIL, FLOW, FTM, GALA, GLMR, GRT, HBAR, ICP, IMX, INJ, IOTA, KAVA, KSM, MANA, MKR, NEAR, QTUM, SAND, SNX, STORJ, THETA, VET, XTZ, YFI, ZEC, ZRX.

No prediction outcomes, returns, factor performance, or model performance have been inspected for these candidates. They are therefore suitable as a blinded disjoint-asset validation cohort if the quality rule, exact universe, implementation, controller seeds, and analysis protocol are frozen before any outcome matrix is computed.

## 3. Literature constraints and relevant evidence

1. Financial backtest selection is vulnerable to multiple-testing and overfitting; performance selection must be evaluated out of sample, not by in-sample ranking. Bailey et al.'s probability-of-backtest-overfitting work and purged/embargoed validation literature therefore argue for strict causal separation and strong simple controls.
2. Time-series model-selection meta-learning is an established research problem. AutoForecast-style work shows that cross-dataset performance databases and task similarity can sometimes select forecasting models faster than exhaustive evaluation, but results are domain-dependent.
3. Negative transfer is real: unrelated or incorrectly matched tasks can make transfer worse than no transfer. Any transfer controller must therefore include fixed/no-transfer and placebo controls.
4. Crypto short-term reversal is strongly liquidity-dependent. Published studies find stronger reversal in smaller, more volatile, less liquid cryptocurrencies and even momentum-like behavior in the largest, most liquid coins. This gives an ex ante reason to expect cross-asset structure that a research-policy learner could exploit, rather than an arbitrary synthetic regime variable.

## 4. Equities feasibility result: unsuitable for FMRB-1

A pilot cross-sectional factor audit on the 50 non-SPY equities used causal terminals and next-open execution-correct forward returns. Monthly feedback was noisy and weakly persistent:

- Short-horizon feedback selection often failed to beat even the uniform action mean.
- A strong fixed short-term-reversal control dominated most geometries.
- Longer windows increased persistence but left too few independent time blocks.
- Adjacent-block action-mean correlations were unstable and often negative.

Representative 21-day split: feedback-selected endpoint mean `-0.00254` versus uniform `+0.00261`; best fixed reversal mean was much higher. At longer horizons persistence improved but sample count collapsed. Therefore daily mega-cap equities do not currently provide enough independent program structure for a first financial meta-research benchmark.

## 5. Crypto feasibility result: suitable but difficult

### Raw fixed-sign terminal pilot

Across 1,332 asset-month rows in the 18-asset development universe:

- Oracle action mean: `0.1874` mean rank IC.
- Uniform action mean: `0.0134`.
- Same-episode feedback selection: `0.0495`.
- Strong fixed 18-bar reversal action: `0.0915`.

Interpretation: there is large oracle headroom, but naive feedback chasing is far below a strong fixed control. Exact opposite momentum/reversal action pairs must not be used, because they make sign classification artificially dominant.

### Frozen-pipeline pilot

A better pilot used complete causal pipelines rather than opposite sign pairs. Ridge pipelines were retrained at each monthly episode start on trailing data; simple fixed reversal signals were included as strong controls. Across 864 development rows:

| pipeline | mean endpoint rank IC | feedback/outcome corr. | positive fraction |
|---|---:|---:|---:|
| meanrev ridge | 0.0233 | 0.063 | 0.590 |
| microstructure ridge | 0.0149 | 0.098 | 0.550 |
| market-relative ridge | 0.0275 | 0.150 | 0.589 |
| all-feature ridge | 0.0272 | 0.091 | 0.588 |
| fixed 18-bar reversal | 0.0428 | 0.151 | 0.648 |
| fixed close-position reversal | 0.0243 | 0.138 | 0.600 |

Same-episode feedback selection mean was `0.0415`, approximately equal to fixed reversal `0.0428` and above uniform `0.0267`; oracle was `0.1527`. Thus the problem is neither trivial nor hopeless: fixed control is strong, feedback is noisy, and large oracle headroom remains.

### Cross-asset structure

The 18-bar reversal effect is strongly asset-dependent and comparatively stable across time. The asset-level correlation between early and late reversal performance in the pilot was approximately `0.877`. More importantly, ex ante asset characteristics explain much of this heterogeneity:

- correlation of reversal performance with log dollar volume: approximately `-0.772`;
- correlation with return volatility: approximately `+0.819`;
- correlation with lag-1 autocorrelation: approximately `-0.493`.

This matches published crypto liquidity-provision research. BTC/ETH/TRX had weak or negative reversal performance, while smaller/less liquid assets generally had stronger reversal. This is exactly the kind of cross-program structure a contextual meta-research controller should either exploit or falsify.

### Naive bandit pilot limitation

A crude cold-start epsilon-greedy controller did not beat fixed reversal. Exploration cost was material, and uncontextual hierarchical pooling was insufficient. This is a useful falsification result: FMRB-1 must not assume adaptation wins. It motivated the complete-feedback amendment: because simple pipelines are cheap to evaluate after completion, artificial explore-exploit censorship is the wrong primary frame. The benchmark instead needs a contextual controller, strong fixed/local/static controls, and placebo control.

## 6. Chosen feasibility direction

FMRB-1 is feasible if it is framed narrowly as cross-asset financial model-selection transfer:

- program: one validation asset (the earlier asset×epoch framing was rejected because short epochs fragment local adaptation and make any exploration control dominate);
- episode: one monthly causal model-selection experiment;
- action: a frozen forecasting pipeline;
- outcome: forward mean rank IC for next-bar market-residual returns;
- validation assets: disjoint from the public development cohort and blinded until the frozen validation run;
- controls: fixed simple reversal, uniform, within-program cumulative/recent memory, static contextual meta-model, contextual transfer, placebo/context scramble, oracle diagnostics. Because these simple pipelines are cheap to backtest after completion, the benchmark uses complete causal feedback rather than artificial bandit censorship; costly experiment allocation is deferred to a later benchmark.

Equities daily data are rejected for FMRB-1. Crypto 4h data are selected because they provide more observations, more assets, continuous trading without overnight execution ambiguity, and literature-supported liquidity-dependent structure.

## 7. Principal risks that must remain explicit

1. Static crypto universe and validation cohort carry survivorship bias.
2. Assets share market-wide regimes; episode count is not independent sample count.
3. Rank-IC reward measures predictive association, not profitability, execution capacity, fees, borrow, or funding.
4. Liquidity/volume context may proxy asset selection rather than causal market mechanism.
5. Validation cohort outcomes must not be inspected before the official frozen run; feasibility numbers above come only from the separate development cohort.
6. A historically blinded validation run is still retrospective. A later true forward extension will be necessary even if FMRB-1 passes.

## 8. References consulted

- Bailey, Borwein, López de Prado, and Zhu, “The Probability of Backtest Overfitting,” *Journal of Computational Finance*, DOI `10.21314/jcf.2016.322`.
- Abdallah et al., “AutoForecast: Automatic Time-Series Forecasting Model Selection,” CIKM 2022, DOI `10.1145/3511808.3557241`.
- “Up or down? Short-term reversal, momentum, and liquidity effects in cryptocurrency markets,” *International Review of Financial Analysis* (2021), DOI `10.1016/j.irfa.2021.101908`.
- “Cryptocurrency return reversals,” *Applied Economics* (2020), DOI `10.1080/13504851.2020.1784831`.
- “Trading Volume and Liquidity Provision in Cryptocurrency Markets,” CERGE-EI Working Paper 730.

## 9. Decision

Proceed to preregistration. Do not implement validation or compute validation-cohort outcomes before the preregistration, data-quality rule, controller equations, seeds/root commitment, and PASS/FAIL/INCONCLUSIVE rules are frozen.
