# Dividend-fair funding synthesis for equity perpetuals

**Research date:** 2026-12-20  
**Primary source:** Seo et al., *Basis-Only Funding Is Not Dividend Fair: Settlement Design in Crypto Equity Perpetuals*, arXiv:2610.22839, 2026 preprint.  
**Venue sources:** Binance equity-perpetual dividend-adjustment methodology and TradFi perpetual contract documentation; Kraken xStocks corporate-action FAQ.

This is a research synthesis, not validated trading authorization.

## 1. Core theoretical result

For equity perpetuals, funding has two jobs that coincide for ordinary non-dividend crypto assets but separate for equities:

1. **basis control** — push the perpetual price \(P_t\) back toward the reference cash/index price \(S_t\);
2. **cash-flow settlement** — reproduce shareholder distributions over arbitrary entry/exit intervals.

The paper writes the financed spot-long/perp-short residual as

\[
R_{\tau_1,\tau_2}
= \int_{\tau_1}^{\tau_2}(dS_t+dA_t-r_tS_tdt)
-\int_{\tau_1}^{\tau_2}dP_t
+\int_{\tau_1}^{\tau_2}\phi_tP_tdt,
\]

where \(A_t\) is cumulative dividends and \(\phi_t\) is the funding rate paid by longs to shorts.

Away from predictable dividend events, weak timing fairness implies

\[
f_t^{\mathrm{fair}}
=\frac{r_tS_t+\mu_t^e-a_t}{P_t},
\]

where \(e_t=P_t-S_t\), \(\mu_t^e\) is the predictable basis drift, and \(a_t\) is the continuous dividend/accrual density. Thus the fair funding rate is generally a state-dependent drift, not a scalar \(r-q\) and not generally a function of the contemporaneous basis alone.

The decisive result is about predictable dividends. If the ex-time dividend is \(D_\tau\) and both the cash price and perpetual price drop by the same amount, then \(\Delta e_\tau=0\) but the dividend remains a cash-flow atom. Weak fairness requires

\[
\mathbb E[\Delta e_\tau\mid\mathcal F_{\tau-}]=D_\tau
\]

or a separate event credit. A continuous/premium-index funding path cannot replicate that atom over arbitrary holding intervals. In interval-discrepancy terms, every absolutely continuous funding measure remains a full \(D\) away from the event measure in the worst holding interval. Shape or front-load the funding spike however you like: a trader can choose an arbitrarily short straddling interval and isolate the unmatched dividend.

Design consequence: dividend fairness requires a mechanism with an atom of its own — an explicit event credit/payment, total-return or dividend-adjusted mark, dividend accrual account, or equivalent settlement adjustment.

## 2. Venue evidence reported by the paper

The paper compares venue-native funding/mark/index data without external spot prices. It reports that:

- Binance posts a discrete short-to-long special-dividend funding atom at US-equity processing time, while standard premium-index venues such as Hyperliquid/OKX post none in the covered events;
- the atoms match a dividend-proportional rate very closely in five covered Binance events;
- a long perpetual held across ex-date on a venue without the atom loses the dividend leg; the short side mechanically gains the ex-price drop unless market basis/entry pricing compensates;
- in an MSFT event window, entry-before-ex/exit-after-ex pairs showed a positive residual block around `+17bp` versus `D/Mark=21.7bp` before adding the theoretical atom; posting the atom collapsed the block close to ambient baseline;
- the authors emphasize this is a settlement-leg measurement, not an arbitrage net of fees.

The paper reports the observed Binance atom as approximately

\[
-\frac{D}{\mathrm{Mark}-D}.
\]

The currently published Binance methodology instead states the cash-dividend formula as

\[
-\frac{D}{M},
\]

with \(M\) the real-time mark price at execution. These are close for small dividends but not identical. This denominator discrepancy is a concrete empirical falsification target for MarketZero: compare exact event funding rows, pre-event mark, announced \(D\), and both candidate formulas.

## 3. Binance operational details that matter causally

For US equity perpetuals, the documented process is approximately:

- ex-date minus one, 15:30 ET: funding interval modified to one hour, effective 16:00;
- 19:30 ET: reduce-only mode; mark/index deviation threshold tightened to 1%;
- 20:00 ET: standard funding then special dividend funding;
- 20:01 ET: reduce-only disabled and normal funding interval/deviation settings restored.

Binance states there can be up to about a 15-second deviation in actual funding-fee transaction time. Therefore exact boundary execution cannot be treated as a clean nanosecond race; position state at the special funding snapshot/processing instant is what matters.

For non-leveraged ETFs, Binance estimates dividend payouts using historical distributions, issuer news, and vendor projections. Estimates are announced roughly 4–12 hours before ex-date, are best-effort, and are not corrected to the final issuer amount.

Crucially, Binance says **leveraged ETFs are excluded from the dividend-adjustment process**: no special dividend funding amount is applied on the ex-date.

Kraken's xStocks futures FAQ independently confirms the broader market-design pattern: cash-flow corporate actions can be realized through a discrete funding payment from shorts to longs, while structural events adjust positions/orders. This corroborates that dividend settlement in equity perpetuals is a real venue-design issue, not a Binance-only artifact.

## 4. Implication for MarketZero's leveraged-distribution hypothesis

The paper does **not** prove that leveraged ETF distributions are arbitrageable. It studies ordinary equity perpetuals and settlement design. But it supplies a rigorous mechanism for why the current MarketZero leveraged-distribution experiment is economically coherent:

1. leveraged ETF shares distribute cash;
2. the underlying tokenized bStock may credit holders through a multiplier/reinvestment mechanism;
3. the leveraged ETF perpetual references the cash price;
4. Binance excludes leveraged ETF perpetuals from special dividend funding;
5. therefore, absent sufficient pre-event basis compensation, a long-bStock/short-perp pair can isolate a settlement mismatch: the spot/bStock leg receives distribution economics while the short perpetual benefits from the ex-price drop without paying a symmetric special-funding adjustment.

This is a structural settlement hypothesis, not a generic “free dividend” claim.

It can fail or vanish because:

- the perpetual basis adjusts before the event and compensates longs;
- bStock eligibility/record-date mechanics mean a user does not receive the distribution;
- the multiplier credit is net of withholding, fees, operator adjustment, or delayed recognition;
- the exact amount is estimated or incorrectly forecast;
- depth/spread/queue/capacity consume the edge;
- the hedge ratio drifts when the multiplier changes share-equivalent units;
- venue rules or operational restrictions prevent harvesting even if a paper mismatch exists.

## 5. Immediate measurement requirements

The next leveraged-distribution experiments must measure, causally and immutably:

1. pre-event basis path for at least 24–72h, not just a single quote;
2. exact Binance notices and estimated dividend amounts, with publication timestamps;
3. issuer final amounts and tax/designation breakdown when available;
4. exact on-chain pending/current multiplier precommitments before activation;
5. whether leveraged-perp funding rows contain or omit a special atom;
6. exact spot/perp/depth race tape around snapshot/activation/ex-date;
7. post-event saleability/recognition evidence, separated from raw chain-credit mechanics;
8. whether pre-event basis compensates the missing dividend atom;
9. capacity and queue-adjusted entry/exit cost at fixed notional sizes;
10. denominator validation for ordinary equity special funding: `-D/M` versus `-D/(Mark-D)`.

## 6. Research consequence for priority

This paper materially raises the priority of leveraged-distribution/corporate-action research relative to deep directional order-book prediction. It gives a mathematically precise reason why a venue-level structural inefficiency can exist even in a competitive market: continuous basis funding cannot solve event cash-flow settlement. Market efficiency can remove much of the harvest through pre-event pricing, but that is an empirical question rather than something to assume away.

The correct experiment is therefore not “does price drop on ex-date?” — everyone knows it should. The correct experiment is:

> Does the combined bStock multiplier credit plus perpetual price/basis/funding path leave a residual settlement transfer after all costs, eligibility constraints, hedge drift, and capacity limits?

That is exactly the forward paper-test design MarketZero should continue.
