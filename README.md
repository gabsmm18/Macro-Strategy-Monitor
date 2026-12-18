# Macro Strategy Monitor

**Live dashboard:** https://gabsmm18.github.io/macro-strategy-monitor/

An automated, public monitor of my systematic macro strategies in rates and FX. Every Monday a GitHub Action downloads fresh data from **FRED**, the **ECB Data Portal** and **Statistics Denmark**. It re-runs every strategy, updates the dashboard and **logs each new signal before its outcome is known**, which builds a verifiable out-of-sample track record.

## What the dashboard shows

| Section | Content |
|---|---|
| **Central-bank map** | Interactive map in two layers. *Policy mispricing* colours the US and the euro area by the gap between the 2-year yield and an ELB-constrained Taylor rule, colours Denmark by exchange-market pressure on the krone peg, and shows the Fed–ECB divergence signal. *FX book* colours each G10 currency by its current weight. Click a region for rates, gaps and a 10-year history. |
| **Today's signals** | Current position, driving metrics and a one-line reading for each strategy. |
| **Performance** | Cumulative returns of all strategies and an equal-risk portfolio, each scaled to 5% volatility. Includes crisis windows (GFC, euro crisis, COVID, 2022) and a full statistics table with Sharpe, drawdown, skew, hit rate and benchmark comparison. |
| **Stress episodes and correlation** | Returns in five macro regimes, and the correlation matrix that shows why combining the strategies diversifies. |
| **Live track record** | Every signal with the date it was logged. Timestamps are verifiable in the git history. |

## Strategies

| Strategy | Idea | Repository |
|---|---|---|
| US Taylor-rule duration | 10y Treasury duration timed by the yield–Taylor-rule gap | [Taylor-rule-duration-strategy](https://github.com/gabsmm18/Taylor-rule-duration-strategy) |
| Euro Taylor-rule duration | Euro 2y duration timed by an ELB-constrained Taylor gap | [fed-ecb-policy-divergence-strategy](https://github.com/gabsmm18/fed-ecb-policy-divergence-strategy) |
| G10 macro momentum | G10 bonds, equities and currencies on 12-month trends in growth, inflation, competitiveness, policy and risk sentiment | [g10-macro-momentum](https://github.com/gabsmm18/g10-macro-momentum) |
| Danish mortgage carry | Beta-hedged covered bonds vs government bonds, sized by carry z-score | [Danish-mbs-rate-neutral-carry](https://github.com/gabsmm18/Danish-mbs-rate-neutral-carry) |
| G10 FX carry + value + momentum | Top-3 vs bottom-3 G10 currencies on a composite of carry, value and 12-month momentum | [g10-fx-carry-value-momentum](https://github.com/gabsmm18/g10-fx-carry-value-momentum) |
| Krone peg monitor (map) | Exchange-market pressure index for Danmarks Nationalbank | [Predicting the Nationalbank](https://github.com/gabsmm18) |

## How it works

```
GitHub Action (weekly)
   └── build.py
         ├── src/taylor_strategy.py   (FRED)
         ├── src/fed_ecb.py           (FRED + ECB Data Portal)
         ├── src/mortgage_spread.py   (Statistics Denmark)
         ├── src/fx_carry.py          (FRED)
         └── src/dkk_peg.py           (FRED + Statistics Denmark)
               ↓
   docs/data.json  +  docs/track_record.json  (committed)
               ↓
   docs/index.html  (GitHub Pages, D3.js)
```

- **No look-ahead.** Macro data are lagged to their publication dates, and positions decided at month *t* earn the return of month *t+1*. Costs are included.
- **Comparability.** Each strategy is rescaled to 5% annual volatility for the charts. The portfolio is the equal-risk average.
- **Robustness.** Each strategy runs independently. If one data source fails, the others still update and the issue is shown at the bottom of the page.

## Setup

1. Add a repository secret `FRED_API_KEY` (Settings → Secrets and variables → Actions).
2. Settings → Pages → *Deploy from a branch* → `main` / `docs`.
3. Actions → *Update monitor* → **Run workflow** (the first run creates the data; afterwards it runs every Monday).

*Research project, not investment advice. Backtest results are hypothetical.*
