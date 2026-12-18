"""
Macro Strategy Monitor: builds docs/data.json for the dashboard.

Runs every strategy of the portfolio on fresh data (FRED, ECB Data Portal, Statistics Denmark),
computes performance, current signals and the central-bank map, and keeps a live, timestamped
log of the signals in docs/track_record.json.

Usage:  FRED_API_KEY=... python build.py
"""
from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
DOCS = ROOT / "docs"
DATA_JSON = DOCS / "data.json"
TRACK_JSON = DOCS / "track_record.json"

GITHUB = "https://github.com/gabsmm18/"
TARGET_VOL = 0.05          # every strategy is shown at 5% annual volatility
EPISODES = {
    "Global financial crisis": ("2008-07", "2009-06"),
    "Euro debt crisis": ("2011-04", "2012-09"),
    "COVID-19": ("2020-02", "2020-12"),
    "2022 hiking cycle": ("2022-01", "2022-12"),
    "2024-25 easing": ("2024-06", "2025-06"),
}

# ISO 3166 numeric codes, used by the world map
EURO_AREA = ["040", "056", "100", "191", "196", "233", "246", "250", "276", "300", "372", "380",
             "428", "440", "442", "470", "528", "620", "703", "705", "724"]
CCY_COUNTRIES = {"USD": ["840"], "EUR": EURO_AREA, "GBP": ["826"], "JPY": ["392"], "CHF": ["756"],
                 "AUD": ["036"], "NZD": ["554"], "CAD": ["124"], "NOK": ["578"], "SEK": ["752"]}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def to_period(s: pd.Series) -> pd.Series:
    s = s.copy()
    if not isinstance(s.index, pd.PeriodIndex):
        s.index = pd.DatetimeIndex(s.index).to_period("M")
    return s.groupby(level=0).last().astype(float)


def num(x, d=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, d)


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    vol = r.std() * np.sqrt(12)
    cum = r.cumsum()
    down = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(12)
    mdd = (cum - cum.cummax()).min()
    return {
        "sortino": num(r.mean() * 12 / down if down > 0 else np.nan),
        "calmar": num(r.mean() * 12 / abs(mdd) if mdd < 0 else np.nan),
        "sharpe": num(r.mean() * 12 / vol if vol > 0 else np.nan),
        "ann_return_pct": num(r.mean() * 12 * 100),
        "ann_vol_pct": num(vol * 100),
        "max_dd_pct": num((cum - cum.cummax()).min() * 100),
        "skew": num(r.skew()),
        "hit_rate_pct": num((r > 0).mean() * 100, 1),
        "months": int(len(r)),
        "start": str(r.index[0]) if len(r) else None,
        "end": str(r.index[-1]) if len(r) else None,
    }


VOL_WINDOW, VOL_MIN_OBS, MAX_LEVERAGE = 36, 24, 15.0


def scaled(r: pd.Series) -> pd.Series:
    """Ex-post scaling to 5% volatility (full-sample vol). Kept only for comparison."""
    return r * TARGET_VOL / (r.std() * np.sqrt(12))


def ex_ante(r: pd.Series) -> pd.Series:
    """Volatility targeting with information available at the time: the leverage applied to the
    return of month t uses the volatility of the previous 36 months only (t-36 ... t-1)."""
    r = r.dropna()
    vol = r.rolling(VOL_WINDOW, min_periods=VOL_MIN_OBS).std().shift(1) * np.sqrt(12)
    lev = (TARGET_VOL / vol).clip(upper=MAX_LEVERAGE)
    return (r * lev).dropna()


COST_LEVELS = [0, 1, 2, 5, 10]          # basis points per unit of turnover


def with_cost(r: pd.Series, turnover: pd.Series | None, base_bp: float, bp: float) -> pd.Series:
    """Re-price a net return series at a different cost per unit of turnover."""
    if turnover is None:
        return r
    t = turnover.reindex(r.index).fillna(0.0)
    return r + (base_bp - bp) * t / 10_000


# --------------------------------------------------------------------------
# strategies: each returns a dict with monthly returns (decimal) and the current signal
# --------------------------------------------------------------------------

def taylor_us():
    import taylor_strategy as ts
    df = ts.load_data(verbose=False)
    out = ts.run_all(df, tenor="y10", maturity=10.0)
    ret = to_period(out["results"]["Market gap"]["net"])
    bench = to_period(out["results"]["Long duration (benchmark)"]["net"])
    t = df.index[-1]
    gap = out["signals"]["market_gap"].loc[t]
    pos = out["positions"]["Market gap"].loc[t]
    return {
        "returns": ret, "benchmark": bench, "benchmark_name": "Long 10y Treasury",
        "positions": to_period(out["positions"]["Market gap"]),
        "turnover": to_period(out["results"]["Market gap"]["turnover"]), "cost_bp": 1.0,
        "signal": {
            "as_of": str(t), "position": num(pos),
            "headline": f"{'Long' if pos > 0 else 'Short'} 10y Treasuries ({pos:+.2f})" if abs(pos) > 0.01 else "Flat",
            "metrics": {"Fed funds (%)": num(df.loc[t, "fedfunds"]), "Taylor rate (%)": num(out["taylor"].loc[t]),
                        "10y yield (%)": num(df.loc[t, "y10"]), "Market gap (pp)": num(gap)},
            "comment": ("Treasuries price more tightening than the rule implies: long duration."
                        if gap > 0 else "Treasuries price less tightening than the rule implies: short duration."),
        },
    }


def fx_carry():
    """G10 FX carry + value + momentum (replaces the old carry + momentum-filter book)."""
    import fx_cvm as fx
    spot, rates, cpi, _ = fx.load_data(verbose=False)
    out = fx.run_all(spot, rates, cpi)
    NEW, CARRY = "Carry + Value + Momentum (new)", "Carry"
    ret = to_period(out["results"][NEW]["net"])
    bench = to_period(out["results"][CARRY]["net"])
    cur = fx.current_positions(out)
    t = pd.Period(cur.attrs["as_of"], "M")
    book = []
    for ccy, row in cur.iterrows():
        book.append({"ccy": ccy, "carry_pct": num(rates.loc[t, ccy]), "carry_diff_pp": num(row["Carry (pp)"]),
                     "value_pct": num(row["Value (real FX gap, %)"]), "momentum_pct": num(row["Momentum 12m (%)"]),
                     "score": num(row["Composite z"]), "weight": num(row["Weight next month"]),
                     "countries": CCY_COUNTRIES.get(ccy, [])})
    longs = [b["ccy"] for b in book if (b["weight"] or 0) > 0]
    shorts = [b["ccy"] for b in book if (b["weight"] or 0) < 0]
    return {
        "returns": ret, "benchmark": bench, "benchmark_name": "Plain carry",
        "turnover": to_period(out["results"][NEW]["turnover"]), "cost_bp": 3.0,
        "fx_book": book, "_fx_data": (spot, rates, out["xr"]),
        "signal": {
            "as_of": cur.attrs.get("as_of"), "position": num(sum(abs(b["weight"] or 0) for b in book)),
            "headline": (" / ".join(x for x in [f"Long {', '.join(longs)}" if longs else "",
                                                f"short {', '.join(shorts)}" if shorts else ""] if x) + " vs USD")
                        if (longs or shorts) else "Flat",
            "metrics": {b["ccy"]: b["weight"] for b in book},
            "comment": "Top-3 vs bottom-3 G10 currencies ranked on an equal-weighted z-score of carry, real-exchange-rate value and 12-month momentum.",
        },
    }


def mortgage_spread():
    import mortgage_spread as ms
    df, _ = ms.load_main()
    rets, beta, hedged, sig = ms.run_strategies(df)
    ret = to_period(rets["Beta-hedged, timed"] / 100.0)     # library works in percent
    bench = to_period(rets["Simple spread"] / 100.0)
    t = sig["position"].last_valid_index()
    pos, z, carry = sig.loc[t, "position"], sig.loc[t, "zscore"], hedged["carry"].loc[t]
    return {
        "returns": ret, "benchmark": bench, "benchmark_name": "Unhedged mortgage-government spread",
        "positions": to_period(sig["position"]),
        "turnover": to_period(sig["position"].diff().abs().shift(1)), "cost_bp": ms.COST_BP,
        "signal": {
            "as_of": str(t), "position": num(pos),
            "headline": f"Long Danish mortgage bonds vs beta-hedged government ({pos:.2f}x)",
            "metrics": {"Hedged carry (bp)": num(carry * 100, 0), "Carry z-score": num(z),
                        "Hedge ratio (beta)": num(beta.loc[t])},
            "comment": ("Mortgage bonds cheap vs history: above-normal size." if z > 0
                        else "Mortgage bonds rich vs history: reduced size."),
        },
    }


def fed_ecb_strategies():
    import fed_ecb as fe
    df = fe.load_data(verbose=False)
    out = fe.run_all(df)
    sig, rets = out["signals"], out["returns"]
    t = sig["divergence"].last_valid_index()
    cb = {}
    for c, name, bank in [("us", "United States", "Federal Reserve"), ("ea", "Euro area", "ECB")]:
        cb[c] = {"name": name, "bank": bank, "as_of": str(t),
                 "policy_rate": num(df.loc[t, f"{c}_policy"]), "y2": num(df.loc[t, f"{c}_y2"]),
                 "taylor": num(sig.loc[t, f"{c}_taylor"]), "market_gap": num(sig.loc[t, f"{c}_market_gap"]),
                 "policy_gap": num(sig.loc[t, f"{c}_policy_gap"]),
                 "rule": {"infl": num(df.loc[t, f"{c}_infl"]), "unrate": num(df.loc[t, f"{c}_unrate"]),
                          "ustar": num(df.loc[t, "us_nrou" if c == "us" else "ea_ustar"]),
                          "r_star": fe.R_STAR[c], "elb": fe.ELB[c], "pi_star": fe.PI_STAR,
                          "a_pi": 0.5, "a_gap": 0.5, "okun": 2.0,
                          "infl_name": "Core PCE inflation" if c == "us" else "Core HICP inflation",
                          "ustar_name": "CBO natural rate" if c == "us" else "10-year average unemployment"},
                 "history": {"dates": [str(i) for i in sig.index],
                             "taylor": [num(v) for v in sig[f"{c}_taylor"]],
                             "taylor_raw": [num(v) for v in sig[f"{c}_taylor_raw"]],
                             "policy": [num(v) for v in df[f"{c}_policy"].reindex(sig.index)],
                             "y2": [num(v) for v in df[f"{c}_y2"].reindex(sig.index)]}}
    ea_gap, d = sig.loc[t, "ea_market_gap"], sig.loc[t, "divergence"]
    ea_pos_s, d_pos_s = fe.position(sig["ea_market_gap"]), fe.position(sig["divergence"])
    ea_pos, d_pos = ea_pos_s.loc[t], d_pos_s.loc[t]
    euro = {
        "returns": to_period(rets["EUR 2y: market gap"]),
        "benchmark": to_period(rets["EUR 2y: long (benchmark)"]), "benchmark_name": "Long EUR 2y",
        "positions": to_period(ea_pos_s),
        "turnover": to_period(ea_pos_s.diff().abs().shift(1)), "cost_bp": 1.0,
        "signal": {"as_of": str(t), "position": num(ea_pos),
                   "headline": f"{'Long' if ea_pos > 0 else 'Short'} EUR 2y ({ea_pos:+.2f})",
                   "metrics": {"ECB rate (%)": cb["ea"]["policy_rate"], "EUR 2y (%)": cb["ea"]["y2"],
                               "Taylor rate (%)": cb["ea"]["taylor"], "Market gap (pp)": num(ea_gap)},
                   "comment": ("Market prices more ECB tightening than the rule implies." if ea_gap > 0
                               else "Market prices less ECB tightening than the rule implies.")},
    }
    div = {
        "returns": to_period(rets["Divergence: US vs EUR 2y spread"]),
        "benchmark": None, "benchmark_name": None,
        "positions": to_period(d_pos_s),
        "turnover": to_period(d_pos_s.diff().abs().shift(1)), "cost_bp": 1.0,
        "signal": {"as_of": str(t), "position": num(d_pos),
                   "headline": (f"Long US 2y vs EUR 2y ({d_pos:+.2f})" if d_pos > 0 else f"Long EUR 2y vs US 2y ({d_pos:+.2f})"),
                   "metrics": {"US gap (pp)": cb["us"]["market_gap"], "Euro gap (pp)": cb["ea"]["market_gap"],
                               "Divergence (pp)": num(d)},
                   "comment": ("US pricing is more hawkish than US fundamentals, relative to the euro area."
                               if d > 0 else "Euro pricing is more hawkish than euro fundamentals, relative to the US.")},
    }
    return euro, div, cb, {"value": num(d), "position": num(d_pos)}


def macro_momentum():
    """G10 macro momentum: bonds, equities and FX positioned on 12-month trends in fundamentals."""
    import macro_momentum as mm
    data = mm.load_data(verbose=False)
    out = mm.build(data["panels"])
    ret = out["comp"]["Macro momentum (all)"].dropna()
    # aggregate notional turnover and its average cost (costs differ by asset class)
    n, lev = len(out["weights"]), out["agg_lev"].reindex(ret.index).ffill().fillna(1.0)
    to, cost = 0.0, 0.0
    for (asset, _, _), w in out["weights"].items():
        t = w.diff().abs().sum(axis=1).reindex(ret.index).fillna(0.0) / n * lev
        to, cost = to + t, cost + t * mm.COST_BP[asset]
    eff_bp = float(cost.sum() / to.sum()) if float(to.sum()) > 0 else 2.0
    pos = mm.current_positions(out)
    names = {"Bonds": "10y", "Equities": "equities", "FX": "vs USD"}

    def top(asset):
        v = pos[asset].dropna()
        if v.empty:
            return None, None
        k = v.abs().idxmax()
        return k, float(v[k])

    trades = {a: top(a) for a in ["Bonds", "Equities", "FX"]}
    label = lambda a: (f"{'Long' if trades[a][1] > 0 else 'Short'} {trades[a][0]} {names[a]} ({trades[a][1]:+.2f})"
                       if trades[a][0] else "–")
    net_eq = float(np.clip(pos["Equities"].sum(), -1, 1))
    snap = mm.signal_snapshot(out)
    return {
        "returns": to_period(ret), "benchmark": None, "benchmark_name": None,
        "turnover": to_period(to), "cost_bp": eff_bp,
        "signal": {
            "as_of": pos.attrs["as_of"], "position": num(net_eq),
            "headline": "; ".join(label(a) for a in ["Bonds", "Equities", "FX"]),
            "metrics": {"Net 10y bonds (notional)": num(pos["Bonds"].sum()), "Net equities": num(pos["Equities"].sum()),
                        "Largest bond trade": label("Bonds"), "Largest equity trade": label("Equities"),
                        "Largest FX trade": label("FX")},
            "comment": "24 books (3 asset classes × 4 macro themes × long-short/directional) at 10% vol each; bar = net equity exposure.",
        },
        "macro_snapshot": {c: {k: num(v) for k, v in row.items()} for c, row in snap.iterrows()},
    }


def krone_monitor():
    import dkk_peg as dk
    df = dk.load_data(verbose=False)
    emp = dk.pressure_index(df)
    r = dk.current_reading(df, emp)
    e = float(emp["emp"].iloc[-1])
    return {"name": "Denmark", "bank": "Danmarks Nationalbank", "as_of": r["as_of"],
            "policy_rate": num(r["Nationalbank rate (%)"]), "spread_vs_ecb": num(r["policy spread (pp)"]),
            "eurdkk": num(r["EUR/DKK"], 4), "deviation_pct": num(r["deviation from central rate (%)"], 3),
            "interventions_bn": num(r["interventions this month (DKK bn)"], 1), "emp": num(e),
            "reading": ("Appreciation pressure: a unilateral cut becomes more likely." if e > 1
                        else "Depreciation pressure: a unilateral hike becomes more likely." if e < -1
                        else "No significant pressure on the peg."),
            "history": {"dates": [str(i) for i in emp.index], "emp": [num(v) for v in emp["emp"]]}}


STRATEGY_META = [
    ("taylor_us", "US Taylor-rule duration", "Rates", "Taylor-rule-duration-strategy",
     "10-year Treasury duration timed by the gap between yields and a Taylor rule."),
    ("euro_taylor", "Euro Taylor-rule duration", "Rates", "fed-ecb-policy-divergence-strategy",
     "Euro-area 2-year duration timed by an ELB-constrained Taylor-rule gap."),
    ("macro_mom", "G10 macro momentum", "Multi-asset", "g10-macro-momentum",
     "G10 bonds, equities and currencies positioned on 12-month trends in growth, inflation, competitiveness, policy and risk sentiment."),
    ("mortgage", "Danish mortgage carry", "Rates RV", "Danish-mbs-rate-neutral-carry",
     "Beta-hedged Danish covered bonds vs government bonds, sized by the carry z-score."),
    ("fx_carry", "G10 FX carry + value + momentum", "FX", "g10-fx-carry-value-momentum",
     "Top-3 vs bottom-3 G10 currencies ranked on carry, value and momentum."),
]


# --------------------------------------------------------------------------
# track record: ex-ante signals logged at each run, never rewritten
# --------------------------------------------------------------------------

def update_track_record(signals: dict, today: str) -> dict:
    tr = json.loads(TRACK_JSON.read_text()) if TRACK_JSON.exists() else {"live_since": today, "log": []}
    seen = {(e["strategy"], e["signal_month"]) for e in tr["log"]}
    for sid, s in signals.items():
        key = (sid, s.get("as_of"))
        if s.get("as_of") and key not in seen:
            tr["log"].append({"logged_on": today, "strategy": sid, "signal_month": s["as_of"],
                              "position": s.get("position"), "headline": s.get("headline")})
    TRACK_JSON.write_text(json.dumps(tr, indent=1))
    return tr



# --------------------------------------------------------------------------
# traditional assets: is the portfolio just disguised beta?
# --------------------------------------------------------------------------

def traditional_assets() -> pd.DataFrame:
    """Monthly returns of equities (NASDAQ Composite), 10y Treasuries and the broad dollar, from FRED."""
    import fed_ecb as fe
    eq = fe.fetch_fred("NASDAQCOM").resample("ME").last()
    y10 = fe.fetch_fred("DGS10").resample("ME").mean()
    usd = fe.fetch_fred("DTWEXBGS").resample("ME").last()
    out = pd.DataFrame({
        "Equities (NASDAQ)": np.log(eq).diff(),
        # 10y Treasury total return, duration approximation (D = 8.5)
        "US 10y Treasuries": y10.shift(1) / 1200 - 8.5 * y10.diff() / 100,
        "US dollar (broad index)": np.log(usd).diff(),
    })
    out.index = out.index.to_period("M")
    return out


def asset_correlations(panel_raw: dict, port: pd.Series, assets: pd.DataFrame) -> dict:
    rows = []
    for name, r in list(panel_raw.items()) + [("Equal-risk portfolio", port)]:
        df = pd.concat([r.rename("s"), assets], axis=1).dropna()
        row = {"name": name, "months": int(len(df))}
        for a in assets.columns:
            row[a] = num(df["s"].corr(df[a])) if len(df) > 24 else None
        rows.append(row)
    df = pd.concat([port.rename("p"), assets["Equities (NASDAQ)"].rename("e")], axis=1).dropna()
    beta = np.cov(df["p"], df["e"])[0, 1] / df["e"].var() if len(df) > 24 else np.nan
    # portfolio in the 10 worst equity months
    worst = df.nsmallest(10, "e")
    return {"assets": list(assets.columns), "rows": rows, "portfolio_equity_beta": num(beta, 3),
            "worst_equity_months": [{"month": str(i), "equities_pct": num(v["e"] * 100, 1),
                                     "portfolio_pct": num(v["p"] * 100, 2)} for i, v in worst.iterrows()]}



# --------------------------------------------------------------------------
# factor attribution: how much of each strategy is known risk premia, how much is alpha
# --------------------------------------------------------------------------

FACTOR_NAMES = ["Equities", "Bonds", "US dollar", "FX carry", "FX trend"]


def build_factors(assets: pd.DataFrame, fx_data) -> pd.DataFrame:
    """Five standard factors, monthly returns (decimal).
    Equities = NASDAQ, Bonds = 10y Treasury total return, US dollar = long USD vs the G10 basket,
    FX carry = long top-3 / short bottom-3 G10 carry (no filter), FX trend = 12-month time-series momentum."""
    import fx_cvm as fx
    spot, rates, xr = fx_data
    carry = fx.carry_signal(rates)[spot.columns]
    mom = fx.momentum_signal(xr, 12)
    trend_w = np.sign(mom).div(mom.notna().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    f = pd.DataFrame({
        "Equities": assets["Equities (NASDAQ)"],
        "Bonds": assets["US 10y Treasuries"],
        "US dollar": -xr.mean(axis=1),
        "FX carry": fx.backtest(fx.rank_weights(carry, 3), xr, cost_bps=0.0)["gross"],
        "FX trend": fx.backtest(trend_w, xr, cost_bps=0.0)["gross"],
    })
    if not isinstance(f.index, pd.PeriodIndex):
        f.index = pd.DatetimeIndex(f.index).to_period("M")
    return f.dropna()


def factor_regression(r: pd.Series, F: pd.DataFrame) -> dict | None:
    import statsmodels.api as sm
    df = pd.concat([r.rename("r"), F], axis=1).dropna()
    if len(df) < 60:
        return None
    X = sm.add_constant(df[FACTOR_NAMES])
    m = sm.OLS(df["r"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    resid_vol = m.resid.std() * np.sqrt(12)
    mean_ann = df["r"].mean() * 12 * 100
    contrib = {k: num(m.params[k] * df[k].mean() * 12 * 100, 3) for k in FACTOR_NAMES}
    alpha_ann = m.params["const"] * 12 * 100
    return {
        "alpha_ann_pct": num(alpha_ann, 2), "t_alpha": num(m.tvalues["const"]),
        "betas": {k: num(m.params[k]) for k in FACTOR_NAMES},
        "t_betas": {k: num(m.tvalues[k]) for k in FACTOR_NAMES},
        "r2": num(m.rsquared), "info_ratio": num(alpha_ann / 100 / resid_vol if resid_vol > 0 else np.nan),
        "mean_ann_pct": num(mean_ann, 2), "contrib_pct": contrib,
        "alpha_share_pct": num(alpha_ann / mean_ann * 100 if mean_ann else np.nan, 0),
        "months": int(len(df)), "start": str(df.index[0]), "end": str(df.index[-1]),
    }


def factor_attribution(results: dict, strategies: list, port: pd.Series, assets: pd.DataFrame) -> dict | None:
    fx_data = results.get("fx_carry", {}).get("_fx_data")
    if fx_data is None:
        return None
    F = build_factors(assets, fx_data)
    rows = []
    for s in strategies:
        reg = factor_regression(ex_ante(results[s["id"]]["returns"]), F)
        if reg:
            rows.append({"id": s["id"], "name": s["name"], **reg})
    reg = factor_regression(port, F)
    if reg:
        rows.append({"id": "portfolio", "name": "Equal-risk portfolio", **reg})
    fstats = {k: {"ann_return_pct": num(F[k].mean() * 12 * 100), "ann_vol_pct": num(F[k].std() * np.sqrt(12) * 100)}
              for k in FACTOR_NAMES}
    return {"factors": FACTOR_NAMES, "rows": rows, "factor_stats": fstats,
            "sample": f"{F.index[0]}–{F.index[-1]}"}

# --------------------------------------------------------------------------
# upcoming catalysts
# --------------------------------------------------------------------------

FOMC_DECISIONS = ["2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17"]
ECB_DECISIONS = ["2026-12-17", "2027-02-04", "2027-03-18", "2027-04-29", "2027-06-10", "2027-07-22", "2027-09-09", "2027-10-28"]
FRED_RELEASES = {   # FRED release id -> (name, why it matters for the signals)
    50: ("US Employment Situation", "Unemployment rate enters the output-gap term of the US Taylor rule: −0.1pp unemployment ≈ +0.1pp on the rule rate."),
    54: ("US Personal Income & Outlays (core PCE)", "Core PCE is the inflation term of the US Taylor rule: +0.1pp core PCE ≈ +0.15pp on the rule rate."),
    10: ("US CPI", "Leading indicator for core PCE; moves 2-year yields and the US market gap on the day."),
}


def upcoming_events(today: str, n: int = 10) -> list:
    ev = [{"date": d, "event": "FOMC rate decision", "bank": "Fed",
           "impact": "Changes the Fed policy rate (policy gap) and repricing of the 2-year yield (market gap); "
                     "drives the US duration signal and the US legs of macro momentum."} for d in FOMC_DECISIONS]
    ev += [{"date": d, "event": "ECB monetary policy decision", "bank": "ECB",
            "impact": "Moves the euro policy rate and 2-year yields (euro gap, divergence); Danmarks Nationalbank "
                      "normally adjusts its rate the same day to keep the krone peg."} for d in ECB_DECISIONS]
    key = (__import__("os").environ.get("FRED_API_KEY") or "").strip()
    if key:
        import urllib.request
        for rid, (name, why) in FRED_RELEASES.items():
            try:
                url = (f"https://api.stlouisfed.org/fred/release/dates?release_id={rid}&api_key={key}&file_type=json"
                       f"&include_release_dates_with_no_data=true&realtime_start={today}&sort_order=asc&limit=6")
                with urllib.request.urlopen(url, timeout=30) as resp:
                    dates = [d["date"] for d in json.loads(resp.read())["release_dates"]]
                ev += [{"date": d, "event": name, "bank": "Data", "impact": why} for d in dates]
            except Exception as e:
                print("release dates failed:", rid, e)
    ev = sorted([e for e in ev if e["date"] >= today], key=lambda e: e["date"])
    seen, out = set(), []
    for e in ev:
        if (e["date"], e["event"]) not in seen:
            seen.add((e["date"], e["event"])); out.append(e)
    return out[:n]


# --------------------------------------------------------------------------
# weekly commentary (rule-based, generated from the numbers)
# --------------------------------------------------------------------------

def _pos_word(p):
    if p is None:
        return "n/a"
    return "flat" if abs(p) < 0.05 else ("long" if p > 0 else "short")


def weekly_commentary(strategies, cb, divergence, portfolio, previous) -> dict:
    prev = {s["id"]: s["signal"] for s in (previous or {}).get("strategies", [])}
    lines = []
    us, ea, dk = cb.get("us"), cb.get("ea"), cb.get("dk")
    if us and ea:
        lines.append(
            f"Policy pricing: the US 2-year yield ({us['y2']:.2f}%) sits {abs(us['market_gap']):.2f}pp "
            f"{'above' if us['market_gap'] > 0 else 'below'} the Taylor rule ({us['taylor']:.2f}%), while the euro "
            f"2-year ({ea['y2']:.2f}%) is {abs(ea['market_gap']):.2f}pp {'above' if ea['market_gap'] > 0 else 'below'} "
            f"its rule ({ea['taylor']:.2f}%). The gap difference (US − euro) is {divergence['value']:+.2f}pp: the "
            f"{'US' if divergence['value'] > 0 else 'euro'} curve prices its central bank more hawkishly relative to fundamentals.")
    if dk:
        lines.append(f"Krone peg: exchange-market pressure is {dk['emp']:+.2f} with EUR/DKK at {dk['eurdkk']:.4f}. "
                     f"{dk['reading']}")
    changes = []
    for s in strategies:
        p_now, p_old = s["signal"].get("position"), prev.get(s["id"], {}).get("position")
        if p_old is None or p_now is None:
            continue
        if _pos_word(p_now) != _pos_word(p_old):
            changes.append(f"{s['name']} moved from {_pos_word(p_old)} ({p_old:+.2f}) to {_pos_word(p_now)} ({p_now:+.2f})")
        elif abs(p_now - p_old) >= 0.15:
            changes.append(f"{s['name']} {'increased' if abs(p_now) > abs(p_old) else 'reduced'} its position "
                           f"to {p_now:+.2f} (from {p_old:+.2f})")
    lines.append(("Position changes since the last update: " + "; ".join(changes) + ".") if changes
                 else "No material position changes since the last update.")
    if portfolio:
        d, c = portfolio["series"]["dates"], portfolio["series"]["cum"]
        last = c[-1] - c[-2] if len(c) > 1 else None
        ytd_base = next((c[i - 1] for i in range(1, len(d)) if d[i].startswith(d[-1][:4]) and not d[i - 1].startswith(d[-1][:4])), None)
        ytd = c[-1] - ytd_base if ytd_base is not None else None
        lines.append(f"Portfolio: {last:+.2f}% in {d[-1]}" + (f", {ytd:+.2f}% year to date" if ytd is not None else "")
                     + f" (at {TARGET_VOL * 100:.0f}% volatility).")
    return {"date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "lines": lines}


def update_commentary_archive(entry: dict) -> list:
    path = DOCS / "commentary.json"
    arch = json.loads(path.read_text()) if path.exists() else []
    arch = [a for a in arch if a["date"] != entry["date"]] + [entry]
    arch = arch[-52:]
    path.write_text(json.dumps(arch, indent=1))
    return arch


# --------------------------------------------------------------------------
# one-page PDF factsheet
# --------------------------------------------------------------------------

def make_factsheet(data: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from textwrap import fill
    S, P = data["strategies"], data["portfolio"]
    colors = ["#2c7be5", "#e8622a", "#00a888", "#d28e05", "#d6457f"]
    ink, muted = "#191919", "#666666"
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.965, "Macro Strategy Monitor", fontsize=18, weight="bold", color=ink)
        fig.text(0.06, 0.945, f"Mattia Mariani · systematic rates & FX strategies · data as of {data['generated_at'][:10]}",
                 fontsize=9, color=muted)
        fig.text(0.94, 0.965, "gabsmm18.github.io/Macro-Strategy-Monitor", fontsize=8, color=muted, ha="right")
        kp = [("Portfolio Sharpe", f"{P['stats']['sharpe']:.2f}"), ("Sortino", f"{P['stats']['sortino']:.2f}"),
              ("Max drawdown", f"{P['stats']['max_dd_pct']:.1f}%"), ("Avg strategy Sharpe", f"{P['avg_single_sharpe']:.2f}"),
              ("Equity beta", f"{(data.get('traditional') or {}).get('portfolio_equity_beta', float('nan')):.2f}")]
        for i, (l, v) in enumerate(kp):
            x = 0.06 + i * 0.178
            fig.text(x, 0.905, v, fontsize=15, weight="bold", color=ink)
            fig.text(x, 0.89, l, fontsize=7.5, color=muted)
        ax = fig.add_axes([0.08, 0.63, 0.86, 0.23])
        for k, s in enumerate(S):
            ax.plot(pd.PeriodIndex(s["series"]["dates"], freq="M").to_timestamp(), s["series"]["cum"],
                    color=colors[k % 5], lw=1, label=s["name"])
        ax.plot(pd.PeriodIndex(P["series"]["dates"], freq="M").to_timestamp(), P["series"]["cum"], color=ink, lw=2.2,
                label="Equal-risk portfolio")
        ax.set_title(f"Cumulative excess return, % (each strategy at {data['target_vol_pct']:.0f}% ex-ante volatility)",
                     fontsize=9, loc="left", color=ink)
        ax.tick_params(labelsize=7); ax.grid(alpha=0.25); ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        cols = ["Strategy", "Sample", "Sharpe", "Sortino", "Max DD", "Skew", "Signal"]
        rows = [[s["name"], f"{s['stats']['start'][:4]}–{s['stats']['end'][:4]}", f"{s['stats']['sharpe']:.2f}",
                 f"{s['stats']['sortino']:.2f}", f"{s['stats']['max_dd_pct']:.1f}%", f"{s['stats']['skew']:+.2f}",
                 (s["signal"]["headline"][:1].upper() + s["signal"]["headline"][1:])[:42]] for s in S]
        rows.append(["Equal-risk portfolio", f"{P['stats']['start'][:4]}–{P['stats']['end'][:4]}", f"{P['stats']['sharpe']:.2f}",
                     f"{P['stats']['sortino']:.2f}", f"{P['stats']['max_dd_pct']:.1f}%", f"{P['stats']['skew']:+.2f}", ""])
        tax = fig.add_axes([0.06, 0.42, 0.88, 0.17]); tax.axis("off")
        tab = tax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="left",
                        colWidths=[0.24, 0.1, 0.07, 0.07, 0.08, 0.06, 0.38])
        tab.auto_set_font_size(False); tab.set_fontsize(7)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("#dddddd"); cell.set_height(0.11)
            if r == 0:
                cell.set_text_props(weight="bold", color=muted)
        y = 0.39
        fig.text(0.06, y, "This week", fontsize=11, weight="bold", color=ink); y -= 0.022
        for line in (data.get("commentary") or {}).get("lines", []):
            txt = fill(line, 115)
            fig.text(0.06, y, txt, fontsize=7.8, color=ink, va="top", linespacing=1.5)
            y -= 0.0145 * (txt.count("\n") + 1) + 0.01
        y -= 0.01
        fig.text(0.06, y, "Upcoming catalysts", fontsize=11, weight="bold", color=ink); y -= 0.022
        for e in data.get("events", [])[:6]:
            fig.text(0.06, y, e["date"], fontsize=7.8, color=muted, va="top", family="monospace")
            fig.text(0.17, y, e["event"], fontsize=7.8, color=ink, va="top", weight="bold")
            y -= 0.017
        fig.text(0.06, 0.025, "Research project. Backtests are hypothetical, net of transaction costs and free of look-ahead bias. "
                 "Code: github.com/gabsmm18", fontsize=6.5, color=muted)
        pdf.savefig(fig); plt.close(fig)

# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    DOCS.mkdir(exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    results, errors, cb, divergence = {}, {}, {}, None

    def safe(name, fn):
        try:
            return fn()
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            return None

    if (r := safe("taylor_us", taylor_us)):
        results["taylor_us"] = r
    if (r := safe("fx_carry", fx_carry)):
        results["fx_carry"] = r
    if (r := safe("mortgage", mortgage_spread)):
        results["mortgage"] = r
    if (r := safe("fed_ecb", fed_ecb_strategies)):
        results["euro_taylor"], _, cb, divergence = r      # divergence kept as an indicator, no longer traded
    if (r := safe("macro_mom", macro_momentum)):
        results["macro_mom"] = r
    if (r := safe("krone", krone_monitor)):
        cb["dk"] = r

    previous = json.loads(DATA_JSON.read_text()) if DATA_JSON.exists() else None

    strategies, panel_raw = [], {}
    for sid, name, asset, repo, desc in STRATEGY_META:
        if sid not in results:
            continue
        res = results[sid]
        r = res["returns"].dropna()
        panel_raw[name] = r
        sc = ex_ante(r)
        entry = {
            "id": sid, "name": name, "asset_class": asset, "repo": GITHUB + repo, "description": desc,
            "stats": stats(r), "stats_vol_targeted": stats(sc), "signal": res["signal"],
            "series": {"dates": [str(i) for i in sc.index], "cum": [num(v * 100) for v in sc.cumsum()]},
            "episodes": {k: num(sc.loc[a:b].sum() * 100) if len(sc.loc[a:b]) else None
                         for k, (a, b) in EPISODES.items()},
            "cost_sensitivity": {str(c): stats(with_cost(r, res.get("turnover"), res.get("cost_bp", 1.0), c))["sharpe"]
                                 for c in COST_LEVELS},
            "base_cost_bp": res.get("cost_bp"),
        }
        if res.get("benchmark") is not None:
            b = res["benchmark"].reindex(r.index).dropna()
            entry["benchmark"] = {"name": res["benchmark_name"], "stats": stats(b)}
        if res.get("positions") is not None:
            ps = res["positions"].dropna().iloc[-180:]
            entry["positions"] = {"dates": [str(i) for i in ps.index], "values": [num(v) for v in ps]}
        if "fx_book" in res:
            entry["fx_book"] = res["fx_book"]
        if "macro_snapshot" in res:
            entry["macro_snapshot"] = res["macro_snapshot"]
        strategies.append(entry)

    # equal-risk portfolio: every strategy vol-targeted ex ante, then averaged
    portfolio, corr, port = None, None, None
    if strategies:
        panel = pd.DataFrame({s["id"]: ex_ante(results[s["id"]]["returns"]) for s in strategies})
        port = panel.mean(axis=1, skipna=True).loc[panel.count(axis=1) >= 2]
        ex_post = pd.DataFrame({s["id"]: scaled(results[s["id"]]["returns"].dropna()) for s in strategies})
        ex_post = ex_post.mean(axis=1, skipna=True).loc[ex_post.count(axis=1) >= 2]
        cost_port = {}
        for c in COST_LEVELS:
            pc = pd.DataFrame({s["id"]: ex_ante(with_cost(results[s["id"]]["returns"].dropna(), results[s["id"]].get("turnover"),
                                                          results[s["id"]].get("cost_bp", 1.0), c)) for s in strategies})
            cost_port[str(c)] = stats(pc.mean(axis=1, skipna=True).loc[pc.count(axis=1) >= 2])["sharpe"]
        portfolio = {"stats": stats(port),
                     "series": {"dates": [str(i) for i in port.index], "cum": [num(v * 100) for v in port.cumsum()]},
                     "episodes": {k: num(port.loc[a:b].sum() * 100) for k, (a, b) in EPISODES.items()},
                     "avg_single_sharpe": num(np.mean([s["stats"]["sharpe"] for s in strategies])),
                     "ex_post_sharpe": stats(ex_post)["sharpe"], "cost_sensitivity": cost_port,
                     "vol_window": VOL_WINDOW}
        c = panel.corr()
        corr = {"ids": list(c.columns), "names": [s["name"] for s in strategies],
                "matrix": [[num(v) for v in row] for row in c.values]}

    traditional, attribution = None, None
    if port is not None:
        try:
            assets = traditional_assets()
            traditional = asset_correlations(panel_raw, port, assets)
            attribution = safe("attribution", lambda: factor_attribution(results, strategies, port, assets))
        except Exception as e:
            errors["traditional_assets"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()

    update_track_record({s["id"]: s["signal"] for s in strategies}, today)   # kept in the background
    events = safe("events", lambda: upcoming_events(today)) or []
    commentary = weekly_commentary(strategies, cb, divergence, portfolio, previous) if strategies else None
    archive = update_commentary_archive(commentary) if commentary else []

    data = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "target_vol_pct": TARGET_VOL * 100,
        "strategies": strategies, "portfolio": portfolio, "correlation": corr,
        "central_banks": cb, "euro_area_codes": EURO_AREA, "divergence": divergence,
        "traditional": traditional, "attribution": attribution, "events": events, "commentary": commentary,
        "commentary_archive": list(reversed(archive[:-1]))[:12],
        "cost_levels": COST_LEVELS, "errors": errors,
    }
    DATA_JSON.write_text(json.dumps(data, separators=(",", ":")))
    if strategies and portfolio:
        safe("factsheet", lambda: make_factsheet(data, DOCS / "factsheet.pdf"))
        if "factsheet" in errors:
            data["errors"] = errors
            DATA_JSON.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {DATA_JSON} with {len(strategies)} strategies; errors: {list(errors) or 'none'}")


if __name__ == "__main__":
    main()
