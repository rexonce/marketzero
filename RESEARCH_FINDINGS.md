# MarketZero Research Findings — Hierarchical Alpha-Meta Stochastic MuZero

> **خلاصه‌ی اجرایی (فارسی):** در این فاز یک سیستم دوسطحی کامل ساختیم: سطح ۱ کشف خودکار آلفای
> cross-sectional با جستجوی تکاملی سیمبولیک، و سطح ۲ یک meta-planner مبتنی بر Stochastic MuZero که
> روی ۹ «stance» گسسته‌ی پورتفویی تصمیم می‌گیرد. نتایج کلیدی: **آلفای cross-sectional کریپتو واقعی
> است** — book استاتیک لانگ/شورت در دلِ یک زمستان کریپتو (بازار −۶۲٪ تا −۶۸٪) با اجرای واقع‌بینانه
> (کارمزد ۱۵bps، smoothing، no-trade band) به **+۱۴.۲٪ با Sharpe +۱.۶۵ و حداکثر افت ۶.۷٪** رسید،
> net of costs. سه درس بزرگ: (۱) **اقتصاد اجرا از هر ارتقای مدل مهم‌تر است** — هزینه‌ی معاملات
> سه‌چهارم آلفای ناخالص را می‌بلعد؛ (۲) **«تله‌ی رژیم»** — آلفا دقیقاً در پنجره‌ی آموزش planner مرده
> بود، پس planner دفاعی شد و وقتی رژیم برگشت نتوانست سوار شود؛ (۳) ارزیابی‌های planner تا امروز
> عملاً **ترمز اضطراری** را اندازه می‌گرفتند نه هوش شبکه را (۸۷٪ بارها kill-switch لاتched بود).
> هر دو بازار داوری صادقانه‌ی promotion gate را **رد کردند** — یعنی سیستم هنوز research است نه
> استراتژی قابل‌دیپلوی، ولی زیرساخت، روش‌شناسی و آلفای سطح ۱ واقعی و امیدوارکننده است.
> paper-trading forward از ۲۰۲۶-۱۲-۱۳ فعال است.

---

## 1. What was built

A strictly causal, leak-free two-level research system:

```
Level 1 — Evolutionary symbolic alpha discovery (AlphaGen-style grammar,
          institutional terminals: parkinson_vol, hl_range, close_pos, gap,
          overnight_spread, intraday, vol_ratio; k-fold purged fitness)
                │
                ▼
        AlphaPool (ridge-weighted composite, cross-sectional z-scored)
                │
                ▼
Level 2 — Meta-Portfolio Stochastic MuZero: 9 discrete stances
          (CASH, MARKET_BETA, LONG_ALPHA_FULL/HALF, LS_CONSERVATIVE,
          DEFENSIVE_LOWVOL, ACTIVE_130_30, DEFENSIVE_HEDGE, LS_AGGRESSIVE)
          over causal sleeve books; 25 causal regime/sleeve features;
          exact multi-asset counterfactual augmentation; chance-coded
          stochastic outcomes; trained on 3 independent seeds
                │
                ▼
Validation — 3-stage purged pipeline (discovery | training | untouched holdout),
          CPCV + PBO (Probability of Backtest Overfitting), DSR,
          regime slicing, institutional promotion gate
```

Everything is net of a realistic cost model (fees + slippage + short borrow),
with volatility-targeted sizing and a production risk governor.

## 2. Experiment results

### 2.1 U.S. equities — 51 mega-caps, daily bars, holdout Jan 2025 → Dec 2026

| Strategy | Return | Sharpe | MaxDD |
|---|---|---|---|
| MuZero ensemble | +12.8% | +0.51 | 16.3% |
| MuZero seed 42 | +13.9% | +0.61 | 15.9% |
| MuZero seed 101 | +14.9% | **+0.86** | **9.6%** |
| MuZero seed 777 | +21.4% | +0.81 | 16.1% |
| Static Long-Only Alpha | **+25.8%** | +0.92 | 16.4% |
| Equal-Weight (vol-tgt) | +24.4% | +0.88 | 15.9% |
| SPY Buy & Hold | +21.7% | +0.58 | 19.8% |
| Static L/S Alpha | −4.0% | −0.31 | 14.3% |

- **First multi-seed positive out-of-sample result in project history**: 3/3 seeds positive,
  all beating SPY Sharpe. Seed 101 achieved SPY-like returns at half the drawdown.
- But the holdout was a strong bull market; static baselines beat the ensemble. The planner's
  defensive value (102/648 days in CASH) had no chance to pay off.
- **Promotion gate honestly REJECTED** (DSR 0.19 after multiple-testing haircut, PBO 0.667).

### 2.2 Crypto — 18 liquid USDT pairs, 4h bars (13,503 bars ≈ 6× the statistical depth of equities), holdout Aug 2025 → Dec 2026 — a crypto winter

Reference: Equal-Weight buy-and-hold **−62.6% to −68.5%**, Sharpe −1.3 to −1.5, MaxDD ~75%.

| Strategy | v1 (fast sleeves) | v3 (span-15 smoothing + 1% no-trade band) |
|---|---|---|
| **Static L/S Alpha** | +4.8%, SR +0.59, DD 8.6% | **+14.2%, SR +1.65, DD 6.7%** |
| MuZero ensemble | −3.5%, SR −0.31 | −4.2%, SR −0.35 |
| Static Long-Only Alpha | −25.0%, SR −1.04 | −20.4%, SR −0.82 |
| Equal-Weight (raw) | −68.5% | −62.6% |

(The v3 static number is vol-targeted; the same book at full size measures +29.1%, SR +1.30.)

**Central hypothesis confirmed**: cross-sectional crypto alpha — betting on relative strength
*within* the coin universe while staying dollar-neutral — survives a −68% market crash,
net of a 15bps cost model. The same L/S construction was **negative** in U.S. mega-caps:
crypto's cross-section is genuinely less efficient.

### 2.3 Discovered alpha families differ by market — consistent with the academic literature

```
EQUITIES: overnight/intraday flow divergence  (-ts_mean(ts_corr(gap, intraday, 20), 60))
          volatility-structure tilts          (close_pos / vol_ratio families)
CRYPTO:   momentum/sign persistence           (-ts_max(sign(ret20), 60))
          volatility-structure                (hl_range / parkinson_vol interaction)
```

Surviving factors share one trait: **very low turnover** (0.01–0.15/bar). Fast signals all died
to transaction costs regardless of predictive IC.

## 3. The five big lessons

### Lesson 1 — Multiple-testing discipline is the whole game in alpha discovery

Stronger search made things *worse* before they got better:
v1 (weak search): train SR +0.91 → OOS −0.33. v2 (stronger search): train +1.94 → OOS **−0.94**.
The engine was systematically selecting noise. Two fixes turned the sign of OOS performance:
**k-fold purged fitness** (noise doesn't replicate across folds; alpha does) and
**cross-sectional breadth** (51 assets ≫ 10 — Grinold's fundamental law confirmed empirically).
Result: first positive OOS in project history.

### Lesson 2 — Execution economics dominate every modeling decision

Static crypto L/S book on the *same* holdout bars, varying only execution assumptions:

```
span=3,  no band   →   +9.6%   (cost drag 23.1%/yr)
span=15, band 1%   →  +29.2%   (cost drag 13.2%/yr)
span=30, band 2%   →  +34.5%   (cost drag  9.4%/yr)
```

Gross alpha ≈ 30%/yr; costs were eating three quarters of it. Slowing the sleeves
(EMA smoothing) and adding a no-trade band (rebalance only when deviation > threshold;
closing-to-zero always exempt) tripled net performance. **Cost control is a bigger lever
than any model upgrade** — confirmed independently by the v1→v3 pipeline ablation
(+4.8% → +14.2% for the identical signal stream).

### Lesson 3 — The regime trap: hierarchical RL inherits the alpha cycle

The static L/S book, measured per period with production economics:

```
alpha-discovery window (2020–23):   strongly positive (selection-inflated by construction)
MuZero training window (2023–25):   −15.7%, Sharpe −0.50   ← alpha was DEAD here
untouched holdout (winter 25–26):   +29.1%, Sharpe +1.30   ← alpha was ALIVE here
```

The planner trained exactly when its alpha sleeves didn't work, correctly learned to avoid them,
and then faced a regime where they worked again. This is a structural finding about hierarchical
alpha+planner architectures in non-stationary markets: **the meta-learner inherits the regime
distribution of its training window**. It is also a genuinely novel, publishable-quality
negative-result mechanism worth explicitly designing against (regime-diverse training slices,
regime-conditioned gating, much longer training).

### Lesson 4 — The kill-switch confound: we were measuring the brake, not the driver

In both crypto holdout evaluations, the risk governor's kill-switch latched at bar ~388 of 2960
and **never re-opened** (`force_flat()` is permanent): 2572/2960 bars = 87% of the evaluation
was forced cash. The reported "MuZero ensemble" numbers are therefore mostly a measurement of
the emergency brake plus the few pre-halt weeks — the network, MCTS, and counterfactual
augmentation barely participated. The v1≈v3 ensemble equivalence is explained by this alone.
Whether the planner has any genuine intelligence is *still an open measurement problem* —
see `scripts/ablate_governor.py` (full / off / rearm ablation on identical checkpoints and bars;
results in `results/governor_ablation.json` when complete).

### Lesson 5 — Ensemble aggregation in RL is not free

The three seeds learned distinct personalities: seed 42 conservative (47% CASH),
seed 101 alpha-focused (64% LONG_ALPHA_HALF — best Sharpe/DD), seed 777 aggressive beta.
Policy-averaging produced mushy-middle actions that were *worse than every individual seed*.
Majority-vote aggregation was marginally better (+14.2% vs +12.8%) but action distributions
barely changed — the seeds usually agree, and their consensus in a bull market was defensive.
**In RL, ensembling helps only when members make independent *good* decisions, not average ones.**

## 4. Forward validation clocks (the ultimate judge)

Backtests — even honest purged ones — are hypotheses. Both systems now run as forward
paper-trading trackers with permanent, append-only, timestamped decision logs:

```
equities: scripts/alpha_paper.py   (tracking since 2026-12-11)
crypto:   scripts/crypto_paper.py  (tracking since 2026-12-13 08:00 UTC)
```

First live crypto decision: long TRX/DOGE/ATOM/UNI vs short XLM/LINK/BTC/SOL (dollar-neutral).
Logs in `results/crypto_paper_decisions.jsonl`. No order execution exists anywhere in this
repo — by design.

## 5. Honest limitations

- Promotion gates **reject** both markets: research-grade, not deployable strategies.
- Survivorship bias in both universes (delisted coins like MATIC/EOS are excluded only
  from the panel construction date forward; equities are today's mega-caps).
- Single contiguous holdout per market; regime slicing shows bull +2.15 / bear −1.68 /
  chop −1.19 instability in CPCV paths.
- Crypto pool quality is limited: 2 of 6 factors are near-constant tilts (zero turnover,
  zero validation SR) that ridge over-weights; pool refinement is the highest-leverage
  next step for the alpha layer.
- 35 training iterations is small for a 9-action stochastic planner over 4h bars;
  the planner's ceiling is unexplored, not disproven.

## 6. Reproduce

```
python -u scripts/run_super_equities.py --config configs/super_equities.yaml      # equities
python -u scripts/run_super_equities.py --config configs/super_crypto_4h.yaml     # crypto
python scripts/crypto_paper.py --once                                             # forward clock
python scripts/ablate_governor.py --modes full,off,rearm                          # kill-switch ablation
python -m pytest                                                                  # 80/80 green
```

Full numerical reports: `results/equities_holdout_report.json`,
`results/crypto_v1_holdout_report.json`, `results/crypto_v3_holdout_report.json`.
Discovered alpha pools: `results/alpha_pool_equities.json`, `results/alpha_pool_crypto.json`.
