# MarketZero — Agent Guide

Strictly causal, honestly validated trading-research system. Rule zero: **no lookahead, ever** —
every feature/weight at bar `t` uses only data known at or before `close[t]`, and every
suspiciously good result is treated as a bug until proven otherwise.

## Architecture (4 unified phases)

1. **Phase 1 — multi-asset data + execution reality** (`equities.py`, `crypto_universe.py`, `portfolio_env.py`)
   - `EquityUniverse` is asset-class-agnostic `(T, N)` OHLCV panel. Equities: Yahoo daily cache.
     Crypto: Binance klines via `intraday.py` incremental cache (proxy `socks5h://127.0.0.1:10808`).
   - `PortfolioEnv`: continuous-weight multi-asset env — next-open fills, drifted holdings,
     L1 turnover fee+slippage, short-borrow. Crypto is continuous 24/7 → use `execution: close`.
2. **Phase 2 — Stochastic MuZero** (`models.py`, `mcts.py`, `trainer.py`)
   - Afterstate dynamics + discrete chance encoder (ICLR 2022) + alternating decision/chance MCTS.
   - EfficientZero consistency loss (`train_consistency_w`), reward scaling (`train_reward_scale`),
     counterfactual reward augmentation (`train_action_augment`).
3. **Phase 3 — symbolic alpha discovery** (`alpha_search/`)
   - Causal expression grammar (all ops scramble-tested), evolutionary search, purged k-fold
     fitness (`fitness_folds`), turnover/complexity/correlation penalties, ridge pool weights.
   - Wrapper mutation lets evolution refine terminals hierarchically (`gap` → `ts_mean(gap,5)`).
4. **Level-2 Meta-Portfolio Stochastic MuZero** (`meta_portfolio.py`) — THE NOVEL CORE
   - Discrete 9-stance action book (CASH, DEFENSIVE_HEDGE, LS_CONSERVATIVE/FULL, DEFENSIVE_LOWVOL,
     LONG_ALPHA_HALF/FULL, ACTIVE_130_30, MARKET_BETA) built causally from the AlphaPool.
   - Meta-features: market regime (multi-horizon ret/vol/DD/skew), cross-sectional structure
     (dispersion, breadth, avg correlation, Parkinson vol, Amihud), and *realized sleeve health*
     lagged by execution offset (zero peek).
   - `MetaPortfolioEnv` accounting matches `PortfolioEnv` bit-for-bit (tested), emits exact
     counterfactual rewards `cf_rewards` for ALL 9 stances per step → 9x dense supervision.
   - Phase 4: `cpcv.py` — CPCV splits, PBO, institutional Promotion Gate.

## Key entry points

- `scripts/run_super_equities.py --config configs/super_equities.yaml` — full 3-stage leak-free
  benchmark (alpha discovery → 3-seed training → untouched holdout eval + CPCV/PBO gate).
- `scripts/super_signal.py` — daily stock intelligence dashboard from trained checkpoints.
- `scripts/download_crypto.py` — resumable Binance universe cache builder.
- `configs/super_crypto_4h.yaml` — crypto 4h variant (bars_per_year 2190, close execution).

## Verification

- `python -m pytest tests -q` — full suite (80+ tests). Causality scramble tests are sacred:
  never weaken them. Windows quirk: torch may print exit `-1073741819` AFTER all tests pass —
  cosmetic teardown crash, not a failure. To capture output reliably:
  `cmd /c "python -m pytest tests -q > artifacts\_pytest.txt 2>&1"` then read the file.

## Hard-won lessons

- Turnover is the alpha killer: at 7bps cost, only low-turnover vol-structure/microstructure
  factors survive OOS. 15m crypto is an HFT graveyard — don't trade it with market orders.
- Stronger search without fold-averaged fitness = stronger overfitting (v2 run proved it).
- Survivorship bias exists in BOTH static equity lists and static crypto lists (LUNA/FTT absent).
- `TRADE/` contains exchange secrets — never commit it.
