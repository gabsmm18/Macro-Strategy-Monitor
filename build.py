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
    return {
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


def scaled(r: pd.Series) -> pd.Series:
    """Rescale to 5% annual volatility (ex post, for comparability only)."""
    return r * TARGET_VOL / (r.std() * np.sqrt(12))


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
    import fx_carry as fx
    spot, rates = fx.load_data(verbose=False)
    out = fx.run_all(spot, rates)
    ret = to_period(out["results"]["Carry + Mom filter"]["net"])
    bench = to_period(out["results"]["Carry"]["net"])
    cur = fx.current_targets(spot, rates)
    book = []
    for ccy, row in cur.iterrows():
        book.append({"ccy": ccy, "carry_pct": num(row["carry_%"]), "momentum_pct": num(row["momentum_%"]),
                     "carry_weight": num(row["carry_weight"]), "weight": num(row["final_weight"]),
                     "countries": CCY_COUNTRIES.get(ccy, [])})
    longs = [b["ccy"] for b in book if (b["weight"] or 0) > 0]
    shorts = [b["ccy"] for b in book if (b["weight"] or 0) < 0]
    return {
        "returns": ret, "benchmark": bench, "benchmark_name": "Plain carry (no filter)",
        "fx_book": book,
        "signal": {
            "as_of": cur.attrs.get("as_of"), "position": num(sum(abs(b["weight"] or 0) for b in book)),
            "headline": (" / ".join(x for x in [f"Long {', '.join(longs)}" if longs else "",
                                                f"short {', '.join(shorts)}" if shorts else ""] if x) + " vs USD")
                        if (longs or shorts) else "Flat",
            "metrics": {b["ccy"]: b["weight"] for b in book},
            "comment": "Top-3 vs bottom-3 G10 carry, each leg kept only if its 3-month momentum agrees.",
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
        "signal": {"as_of": str(t), "position": num(d_pos),
                   "headline": (f"Long US 2y vs EUR 2y ({d_pos:+.2f})" if d_pos > 0 else f"Long EUR 2y vs US 2y ({d_pos:+.2f})"),
                   "metrics": {"US gap (pp)": cb["us"]["market_gap"], "Euro gap (pp)": cb["ea"]["market_gap"],
                               "Divergence (pp)": num(d)},
                   "comment": ("US pricing is more hawkish than US fundamentals, relative to the euro area."
                               if d > 0 else "Euro pricing is more hawkish than euro fundamentals, relative to the US.")},
    }
    return euro, div, cb, {"value": num(d), "position": num(d_pos)}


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
    ("divergence", "Fed–ECB divergence spread", "Rates RV", "fed-ecb-policy-divergence-strategy",
     "US vs euro 2-year spread driven by the difference between the two Taylor gaps."),
    ("mortgage", "Danish mortgage carry", "Rates RV", "Danish-mbs-rate-neutral-carry",
     "Beta-hedged Danish covered bonds vs government bonds, sized by the carry z-score."),
    ("fx_carry", "G10 FX carry + momentum", "FX", "FX-carry-crash-insurance",
     "Top-3 vs bottom-3 G10 carry with a momentum crash filter."),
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
        results["euro_taylor"], results["divergence"], cb, divergence = r
    if (r := safe("krone", krone_monitor)):
        cb["dk"] = r

    strategies = []
    for sid, name, asset, repo, desc in STRATEGY_META:
        if sid not in results:
            continue
        res = results[sid]
        r = res["returns"].dropna()
        sc = scaled(r)
        entry = {
            "id": sid, "name": name, "asset_class": asset, "repo": GITHUB + repo, "description": desc,
            "stats": stats(r), "signal": res["signal"],
            "series": {"dates": [str(i) for i in sc.index], "cum": [num(v * 100) for v in sc.cumsum()]},
            "episodes": {k: num(scaled(r).loc[a:b].sum() * 100) if len(r.loc[a:b]) else None
                         for k, (a, b) in EPISODES.items()},
        }
        if res.get("benchmark") is not None:
            b = res["benchmark"].reindex(r.index).dropna()
            entry["benchmark"] = {"name": res["benchmark_name"], "stats": stats(b),
                                  "cum": [num(v * 100) for v in scaled(b).reindex(r.index).fillna(0).cumsum()]}
        if res.get("positions") is not None:
            ps = res["positions"].dropna().iloc[-180:]
            entry["positions"] = {"dates": [str(i) for i in ps.index], "values": [num(v) for v in ps]}
        if "fx_book" in res:
            entry["fx_book"] = res["fx_book"]
        strategies.append(entry)

    # equal-risk portfolio of all strategies (each at 5% vol)
    portfolio, corr = None, None
    if strategies:
        panel = pd.DataFrame({s["id"]: scaled(results[s["id"]]["returns"].dropna()) for s in strategies})
        port = panel.mean(axis=1, skipna=True).loc[panel.count(axis=1) >= 2]
        portfolio = {"stats": stats(port),
                     "series": {"dates": [str(i) for i in port.index], "cum": [num(v * 100) for v in port.cumsum()]},
                     "episodes": {k: num(port.loc[a:b].sum() * 100) for k, (a, b) in EPISODES.items()},
                     "avg_single_sharpe": num(np.mean([s["stats"]["sharpe"] for s in strategies]))}
        c = panel.corr()
        corr = {"ids": list(c.columns), "names": [s["name"] for s in strategies],
                "matrix": [[num(v) for v in row] for row in c.values]}

    track = update_track_record({s["id"]: s["signal"] for s in strategies}, today)
    live = {}
    for s in strategies:
        r = results[s["id"]]["returns"]
        start = pd.Period(track["live_since"][:7], "M")
        lr = r.loc[r.index > start]
        live[s["id"]] = {"months": int(len(lr)), "cum_pct": num(lr.sum() * 100) if len(lr) else None}

    data = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "target_vol_pct": TARGET_VOL * 100,
        "strategies": strategies, "portfolio": portfolio, "correlation": corr,
        "central_banks": cb, "euro_area_codes": EURO_AREA, "divergence": divergence,
        "track_record": {"live_since": track["live_since"], "log": track["log"][-60:], "live": live},
        "errors": errors,
    }
    DATA_JSON.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {DATA_JSON} with {len(strategies)} strategies; errors: {list(errors) or 'none'}")


if __name__ == "__main__":
    main()
