# FMRB-2 Feasibility Audit — power-aware blinded replication

Date: 2026-12-21
Status: feasibility/design evidence only; no validation outcome exists

## Purpose

FMRB-1 produced an official **INCONCLUSIVE** result. The post-validation diagnosis showed three independent limitations:

1. monthly rank-IC rewards were noisy and weakly persistent;
2. realized episode-winner oracle headroom was mostly a winner's-curse diagnostic rather than attainable causal headroom;
3. the 1,050-episode validation cohort was underpowered relative to the frozen practical margin `delta = 0.005`.

FMRB-2 is therefore designed as a **power-aware replication and asset-generalization test**, not as a redesign intended to make adaptive transfer win. The controller, action menu, feedback semantics, causal ordering, margin, and contrast hierarchy remain anchored to FMRB-1. The principal change is a larger cohort of newly blinded crypto assets with enough episodes to make practical futility informative when the effect is absent or small.

## External methodological evidence

The design is informed by the following established results:

- Bailey et al., *The Probability of Backtest Overfitting*, DOI `10.21314/jcf.2016.322`: repeated model selection creates winner's-curse false discovery even when individual holdouts look clean.
- Talagala et al., *Meta-learning how to forecast time series*, DOI `10.1002/for.2963`: feature-based forecast-model selection is a real meta-learning problem, but requires evaluation on genuinely new series rather than reuse of inspected validation tasks.
- Thompson, *Simple formulas for standard errors that cluster by both firm and time*, Journal of Financial Economics 99: finance panels can be dependent across both assets and time. This supports retaining dependence-aware inference rather than treating episodes as independent.
- The FMRB-1 post-validation diagnostic: pooled within-month split-half reliability was near zero and optimistic power calculations implied roughly 2,200-3,200 independent episodes before additional dependence penalties.

These sources do not justify claiming trading alpha. They inform measurement, dependence, and meta-learning validation only.

Important external-validity limitation: requiring continuous archive coverage through 2026-11 creates a survivor-conditioned cohort. Delisted or failed assets are not represented. In addition, liquidity/volatility eligibility is a measurement-quality filter but can still alter the cross-sectional distribution of reversal strength. FMRB-2 therefore tests causal research-policy generalization across newly blinded surviving liquid-enough programs; it is not an unbiased investable-crypto universe study.

## Blinded candidate-universe construction

The candidate pool was constructed before any FMRB-2 reward/outcome matrix existed:

1. Enumerate Binance spot USDT symbol prefixes in the public Binance Vision monthly 4h archive.
2. Require monthly archive files for every month from 2022-01 through 2026-11.
3. Exclude the 18 original development assets and all 39 original FMRB-1 validation candidates. The 35 FMRB-1 validation assets are quarantined because their outcomes have now been inspected; they are neither scored nor used as memory in FMRB-2. The four original quality-excluded candidates remain excluded as well.
4. Download only raw OHLCV data for the remaining candidates. No reward, policy outcome, oracle outcome, or model-selection outcome was computed.

This produced 117 newly blinded candidate symbols with complete monthly archive availability.

## Deterministic quality and measurement eligibility rules

The following rules were fixed as measurement/data-quality criteria, not as performance selection:

- convert open-time Binance klines to completed-bar close time by shifting four hours;
- quality window: 2022-01-01 through 2026-12-01, exclusive;
- validation episode months: 2024-01 through 2026-11 inclusive;
- overall coverage at least 98%;
- maximum consecutive missing-bar run at most 12 four-hour bars;
- strictly positive OHLC and nonnegative volume;
- at least 90% expected bars in every validation episode month;
- trailing 1,080 causal panel-grid slots before 2024-01 must have median dollar volume of at least 100,000 USDT per four-hour bar (`log median dollar volume >= log(100000)`);
- one-bar log-return volatility over adjacent valid closes in the same causal grid window must be at least `0.005` per four-hour bar.

The liquidity and volatility floors exclude assets whose reversal measurements are dominated by illiquidity or near-constant prices. They are not profitability filters and were computed only from raw price/volume history before outcome generation.

## Audit result

Machine-readable evidence: `data/fmrb2_design/candidate_universe_audit.csv`

Audit-file SHA256 at design freeze:

`147bb5b9b8b8ad34893061213173e9fc579abbe247e1cf818fba0db7827e2432`

Of 117 candidates:

- 6 failed gap/episode quality rules;
- 29 additional candidates failed the liquidity floor;
- 2 additional candidates failed the volatility floor;
- 80 candidates passed all rules.

The exclusions are deterministic and outcome-independent. Notably, the reused/structurally discontinuous `LUNAUSDT` series is already excluded by the gap rule; no manual outcome-driven removal was needed.

## Validation cohort

The frozen intended validation cohort is:

`1INCHUSDT, AGLDUSDT, ALICEUSDT, AMPUSDT, ANKRUSDT, ARPAUSDT, ARUSDT, AUCTIONUSDT, AUDIOUSDT, BANDUSDT, BELUSDT, BICOUSDT, BNTUSDT, C98USDT, CAKEUSDT, CELRUSDT, CFXUSDT, CHRUSDT, CKBUSDT, COTIUSDT, CTKUSDT, CTSIUSDT, CVXUSDT, DODOUSDT, DUSKUSDT, EGLDUSDT, FIDAUSDT, FLUXUSDT, GTCUSDT, HOTUSDT, ILVUSDT, IOSTUSDT, IOTXUSDT, JASMYUSDT, JOEUSDT, JSTUSDT, KNCUSDT, LPTUSDT, MASKUSDT, MBLUSDT, MINAUSDT, MOVRUSDT, MTLUSDT, NMRUSDT, OGNUSDT, OGUSDT, ONEUSDT, ONGUSDT, ONTUSDT, PEOPLEUSDT, PHAUSDT, POWRUSDT, QNTUSDT, RADUSDT, RAYUSDT, RIFUSDT, RLCUSDT, ROSEUSDT, RSRUSDT, RUNEUSDT, RVNUSDT, SANTOSUSDT, SFPUSDT, SHIBUSDT, SKLUSDT, SLPUSDT, SPELLUSDT, STXUSDT, SUSHIUSDT, TLMUSDT, TRBUSDT, TWTUSDT, UMAUSDT, WAXPUSDT, XECUSDT, XVGUSDT, XVSUSDT, YGGUSDT, ZENUSDT, ZILUSDT`

At 35 validation months, this gives `80 * 35 = 2,800` scored episodes, versus 1,050 in FMRB-1.

## Power projection

The first projection used only paired-contrast standard deviations and a simple dependence inflation. A later pre-outcome diagnostic resampling of the already-burned FMRB-1 archive showed why that projection was optimistic: asset-only and month-only bootstrap half-widths do not combine the two dependence dimensions. With 10,000 diagnostic replicates on FMRB-1 contrasts, the approximate 95% half-widths were:

| contrast | asset-only | month-block-only | joint asset x month-block |
|---|---:|---:|---:|
| transfer - fixed reversal | 0.00517 | 0.00445 | 0.00778 |
| transfer - within recent | 0.00477 | 0.00578 | 0.00846 |
| transfer - static contextual | 0.00613 | 0.00667 | 0.01014 |
| transfer - placebo | 0.00375 | 0.00342 | 0.00622 |

A simple variance-component projection to 80 assets and 35 months gives approximate joint half-widths of 0.0051, 0.0060, 0.0072, and 0.0039 for the four contrasts, before any additional interaction inflation. These are not validation results and are not guarantees: the calendar span still has only twelve non-overlapping three-month blocks, so common-time dependence cannot be removed merely by adding assets. The honest interpretation is that FMRB-2 can detect large practical transfer effects and can falsify the absence of large practical effects, but it may remain INCONCLUSIVE for effects close to the 0.005 margin. This limitation is preferable to an overconfident power claim.

## Feasibility decision

**GO**, subject to the frozen preregistration in `docs/fmrb2_preregistration.md`.

FMRB-2 is feasible because a sufficiently large, newly blinded cohort exists and because raw data quality can be frozen before outcome computation. It remains a test of predictive model-selection research behavior only. It is not evidence of tradable alpha, execution feasibility, or paper-trading readiness.
