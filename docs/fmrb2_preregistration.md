# FMRB-2 Preregistration — power-aware cross-asset transfer replication

Protocol: `FMRB2-CAX-POWER-v1.1`
Date frozen: 2026-12-21
Status: design freeze before implementation, validation root generation, or validation outcomes

Pre-outcome amendment to v1.1: after implementation integrity review but before validation-root generation or any validation outcome, diagnostic resampling of the already-burned FMRB-1 archive showed that asset-only and month-only bootstrap envelopes can understate joint asset/time dependence. The inferential resampler is therefore strengthened below. This amendment makes the test more conservative; it does not alter the action menu, feedback, estimands, contrasts, margin, controller, cohort, or decision hierarchy, and it was not informed by any FMRB-2 outcome.

## 1. Scientific question

Does the FMRB contextual cross-asset transfer mechanism produce a practically meaningful, causal improvement in selecting simple financial prediction pipelines for **newly blinded validation assets**, when the validation cohort is large enough to improve resolution of the frozen practical margin under dependence-aware inference?

This benchmark tests predictive research-program selection. It does not test trade execution, portfolio construction, market impact, risk management, or profitability.

## 2. Relationship to FMRB-1

FMRB-2 is a controlled power-aware replication/generalization benchmark. Unless explicitly changed here, all definitions follow frozen protocol `FMRB1-CAX-SCIENCE-v1.1` and its implementation freeze.

Intentionally preserved:

- the six-action menu;
- causal monthly episodes and complete ex-post feedback for every action;
- rank-IC reward definition;
- causal feature construction and completed-bar close-time indexing;
- contextual transfer controller, asset-residual shrinkage, static contextual control, within-asset recent control, fixed reversal control, semantic placebo, and oracle diagnostics;
- practical margin `delta = 0.005`;
- development-anchored context scaling;
- exactly-once validation under a private root and prior public root commitment.

Intentionally changed:

1. validation assets are a newly blinded 80-asset cohort;
2. validation months are 2024-01 through 2026-11 inclusive;
3. original FMRB-1 validation assets are quarantined rather than reused;
4. the month-block bootstrap supports a final partial calendar block because 35 months is not divisible by three;
5. the decision taxonomy adds an explicit practical-futility failure mode;
6. v1.1 adds a joint asset-by-month-block bootstrap to the inferential envelope.

No change is made to tune the controller after inspecting validation outcomes. No validation outcome exists at the time of this freeze.

## 3. Asset roles

### 3.1 Development anchor assets

The original 18 development assets are retained exactly:

`BTCUSDT, ETHUSDT, BNBUSDT, XRPUSDT, ADAUSDT, SOLUSDT, DOGEUSDT, TRXUSDT, LINKUSDT, LTCUSDT, ATOMUSDT, ETCUSDT, XLMUSDT, NEOUSDT, AVAXUSDT, DOTUSDT, UNIUSDT, AAVEUSDT`

Their experiment-outcome rows cover 2022-01 through 2026-11, preserving the FMRB-1 continuing-causal-experience semantics. They anchor context scaling and initial/static memory and continue to provide causal development feedback during validation. They are never scored as validation episodes.

### 3.2 Quarantined FMRB-1 candidate assets

All original FMRB-1 validation candidates are excluded from FMRB-2. This includes both the 35 assets whose validation outcomes were generated and the four candidates excluded by the original data-quality audit. They are not validation assets, memory assets, scaling assets, controls, or outcome rows in FMRB-2.

This prevents reuse of outcome-inspected tasks as supposedly fresh holdout tasks.

### 3.3 FMRB-2 validation assets

The frozen validation cohort contains exactly these 80 assets:

`1INCHUSDT, AGLDUSDT, ALICEUSDT, AMPUSDT, ANKRUSDT, ARPAUSDT, ARUSDT, AUCTIONUSDT, AUDIOUSDT, BANDUSDT, BELUSDT, BICOUSDT, BNTUSDT, C98USDT, CAKEUSDT, CELRUSDT, CFXUSDT, CHRUSDT, CKBUSDT, COTIUSDT, CTKUSDT, CTSIUSDT, CVXUSDT, DODOUSDT, DUSKUSDT, EGLDUSDT, FIDAUSDT, FLUXUSDT, GTCUSDT, HOTUSDT, ILVUSDT, IOSTUSDT, IOTXUSDT, JASMYUSDT, JOEUSDT, JSTUSDT, KNCUSDT, LPTUSDT, MASKUSDT, MBLUSDT, MINAUSDT, MOVRUSDT, MTLUSDT, NMRUSDT, OGNUSDT, OGUSDT, ONEUSDT, ONGUSDT, ONTUSDT, PEOPLEUSDT, PHAUSDT, POWRUSDT, QNTUSDT, RADUSDT, RAYUSDT, RIFUSDT, RLCUSDT, ROSEUSDT, RSRUSDT, RUNEUSDT, RVNUSDT, SANTOSUSDT, SFPUSDT, SHIBUSDT, SKLUSDT, SLPUSDT, SPELLUSDT, STXUSDT, SUSHIUSDT, TLMUSDT, TRBUSDT, TWTUSDT, UMAUSDT, WAXPUSDT, XECUSDT, XVGUSDT, XVSUSDT, YGGUSDT, ZENUSDT, ZILUSDT`

No asset may be added, removed, substituted, or reweighted after implementation freeze or root commitment.

## 4. Data and episodes

Raw Binance 4h spot klines are converted from open-time indexing to completed-bar close-time indexing by shifting every row four hours, exactly as in FMRB-1.

The causal panel grid begins at 2020-01-01 exactly as in FMRB-1 so development pipelines retain their pre-2022 training history. Development raw data cover 2020-01-01 through 2026-12-01 exclusive. Validation-candidate raw archives cover 2022-01-01 through 2026-12-01 exclusive; validation assets simply have no rows before their archive availability and are never scored before 2024-01.

Validation episode months: 2024-01 through 2026-11 inclusive, for 35 monthly episodes per validation asset and 2,800 scored episodes total.

Missing bars remain missing. They are not silently converted to zero returns, flat prices, or synthetic microstructure evidence.

The frozen cohort/quality evidence is `data/fmrb2_design/candidate_universe_audit.csv`. Any later canonical dataset manifest must reproduce these inclusion decisions exactly.

## 5. Actions and rewards

The action menu is unchanged:

1. `simple_rev18`
2. `simple_closepos`
3. `meanrev_ridge`
4. `micro_ridge`
5. `marketrel_ridge`
6. `all_ridge`

For each asset/month/action, the reward is the Spearman rank correlation between causal predictions and realized next-bar returns inside that completed episode. Every action receives complete ex-post feedback after the episode finishes; unchosen-action outcomes are not artificially censored.

Rank IC is a predictive research metric, not economic return.

## 6. Policies and causal memory

The scored and diagnostic policies are unchanged:

- `transfer_contextual`
- `fixed_rev18`
- `within_recent6`
- `static_contextual`
- `placebo_context`
- ex-post `oracle` diagnostics

At each validation month, only completed experiment outcomes from before that month may enter memory. Development rows are always eligible. Validation-asset rows become eligible only after their episodes complete. Raw price history may train asset-local prediction pipelines causally before the episode, but pre-coverage experiment outcomes do not exist and are never imputed.

The static contextual policy is fitted only on pre-2024 development outcomes. The adaptive transfer and placebo policies may use causally accumulating memory. Context scaling remains anchored to development assets even when validation outcomes later enter regression memory.

## 7. Primary estimands and contrasts

For every validation asset/month episode, paired rewards are compared on exactly the same episode set. The primary contrasts are unchanged:

- `C1 = transfer_contextual - fixed_rev18`
- `C2 = transfer_contextual - within_recent6`
- `C3 = transfer_contextual - static_contextual`
- `C4 = transfer_contextual - placebo_context`

The practical margin remains `delta = 0.005` average monthly rank-IC improvement.

C1 and C2 are required practical-improvement contrasts. C3 distinguishes continual adaptive updating from a frozen contextual model. C4 tests whether episode-specific semantic context contributes beyond asset-local residual memory and the mechanical geometry of the controller.

## 8. Inference

Inference uses a conservative dependence-aware envelope extending the FMRB-1 design:

1. an asset-cluster bootstrap sampling assets with replacement;
2. a contiguous non-overlapping three-month block bootstrap sampling time blocks with replacement;
3. a joint two-way bootstrap that independently resamples assets and contiguous three-month time blocks within each replicate, duplicating repetitions in both dimensions;
4. a conservative interval formed from the lower-most lower endpoint and upper-most upper endpoint of those three intervals.

Because the validation span has 35 months, the final non-overlapping calendar block contains two months. Partial final blocks are valid and must be preserved rather than discarded. Internal missing-value padding may be used only as a representation detail and must never count as episode evidence. Repeated blocks and repeated assets must be duplicated, not collapsed by membership tests.

The bootstrap replicate count remains 10,000 and is seeded deterministically from the private validation root. The root is never printed, committed, or stored inside the repository.

Scope of inference: the resampling envelope is a conservative dependence-sensitivity procedure for the realized panel of episode contrasts, not an exact finite-sample confidence procedure under every possible form of asset/time dependence. In particular, it does not re-simulate the adaptive controller's counterfactual learning trajectory: adaptive policy choices depend causally on prior outcomes, while the bootstrap treats realized policy rows as panel observations. Recent econometric work by Chiang, Hansen, and Sasaki on two-way clustering with serially correlated time effects also shows that arbitrary persistent common shocks can defeat standard two-way bootstrap/cluster methods. The joint bootstrap is therefore retained as a transparent conservative envelope, and residual inferential fragility must be reported rather than hidden.

The oracle is diagnostic only. Realized episode-winner oracle headroom must not be interpreted as attainable causal headroom because winner's-curse noise selection is expected.

## 9. Frozen decision rules

Let `lo(C)` and `hi(C)` denote the conservative interval endpoints.

1. **FAIL-HARM** if `hi(C1) < 0` or `hi(C2) < 0`.
2. Otherwise, **FAIL-PRACTICAL** if `hi(C1) < delta` or `hi(C2) < delta`.
3. Otherwise, **PASS-TRANSFER** if `lo(C1) > delta`, `lo(C2) > delta`, and `lo(C4) > 0`.
4. **PASS-CONTINUAL** instead of PASS-TRANSFER if the PASS-TRANSFER conditions hold and also `lo(C3) > delta`.
5. Otherwise, **INCONCLUSIVE**.

FAIL-PRACTICAL means the data provide evidence that the required practical improvement over at least one strong control is below the frozen margin, even if harm is not established. It is distinct from FAIL-HARM and from proof that the effect is exactly zero.

No top-up validation, seed replacement, asset replacement, margin revision, contrast reweighting, or action-menu revision is permitted after outcome inspection.

## 10. Validation-control protocol

Before official validation:

1. implementation must be frozen at a public commit;
2. deterministic development integrity evidence must be archived;
3. a private 32-byte validation root must be generated outside the repository with owner-only permissions;
4. only the SHA256 commitment of the exact raw root bytes may be published before validation;
5. exactly one official validation run may then generate the outcome matrix, policy rows, and evaluation artifact;
6. existing validation artifacts must cause refusal rather than overwrite;
7. replay/hash provenance must be archived with the outcome.

Development/proxy evidence may be used only to verify integrity and feasibility, not to tune validation decision rules.

## 11. Reuse and burning rule

Once FMRB-2 validation outcomes are inspected, all 80 validation assets become burned for future validation claims. They may be demoted to development/memory in a later explicitly new benchmark, but may never again be presented as unseen validation assets.

This creates an append-only research-program lifecycle rather than repeated reuse of the same holdout.

## 12. Non-claims

Even a PASS would mean only that this contextual mechanism improved predictive model selection under this frozen benchmark. It would not establish:

- profitable trading alpha;
- execution feasibility after costs and slippage;
- portfolio-level risk control;
- cross-episode scientific intelligence in general;
- superintelligence or live/paper-trading readiness.

Those claims require separate preregistered benchmarks and forward validation.

The validation cohort is also survivor-conditioned because continuous archive availability through 2026-11 is required. It must not be interpreted as an unbiased investable-crypto universe.
