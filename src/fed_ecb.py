"""
Fed vs ECB: Taylor-rule gaps and monetary policy divergence.

Idea
----
A Taylor rule gives a benchmark for where a central bank's policy rate "should" be, given
inflation and slack. When the 2-year yield sits above that benchmark, the market prices a path
of rates that fundamentals do not justify, and yields tend to fall (and vice versa).

The project applies this to both the Fed and the ECB, and trades the DIFFERENCE between them:
if US rates are high relative to the US Taylor rule while euro rates are low relative to the
euro-area rule, the US-euro 2-year spread should narrow and the euro should strengthen.

Conventions
-----------
* Rates in percent per annum, monthly frequency (pandas Period 'M').
* Signal at end of month t -> return of month t+1.
* Macro data lagged one month for publication delays.
* Gap = rate - Taylor rate. Positive gap = rates too high for fundamentals -> expect them to fall.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd
import statsmodels.api as sm

# --------------------------------------------------------------------------
# 1. Data sources
# --------------------------------------------------------------------------

FRED_SERIES = {
    "us_core_pce": "PCEPILFE",   # core PCE price index
    "us_unrate":   "UNRATE",     # US unemployment rate
    "us_nrou":     "NROU",       # CBO natural rate of unemployment (quarterly)
    "us_policy":   "FEDFUNDS",   # effective fed funds rate
    "us_y2":       "DGS2",       # 2-year Treasury yield
    "us_cash":     "DTB3",       # 3-month T-bill (funding)
    "ea_dfr":      "ECBDFR",     # ECB deposit facility rate
    "eurusd":      "DEXUSEU",    # USD per EUR
}
FRED_FALLBACK_EA_UNRATE = "LRHUTTTTEZM156S"   # OECD harmonised unemployment, euro area

ECB_SERIES = {
    # Since February 2026 the ECB publishes the HICP (ECOICOP v2, 2025=100) in the new "HICP" dataset;
    # the old "ICP" dataset stopped being updated. New key first, old key as fallback.
    "ea_core_hicp": [("HICP", "M.U2.N.XEF000.4D0.ANR"),          # HICP excl. energy, food, alcohol, tobacco (y/y %)
                     ("ICP", "M.U2.N.XEF000.4.ANR")],
    "ea_hicp":      [("HICP", "M.U2.N.000000.4D0.ANR"),          # headline HICP (fallback)
                     ("ICP", "M.U2.N.000000.4.ANR")],
    "ea_unrate":    [("LFSI", "M.I9.S.UNEHRT.TOTAL0.15_74.T"),
                     ("LFSI", "M.I8.S.UNEHRT.TOTAL0.15_74.T"),
                     ("LFSI", "M.U2.S.UNEHRT.TOTAL0.15_74.T")],
    "ea_y2":        [("YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y")],  # AAA euro-area govt curve, 2y spot
}

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations?series_id={}&api_key={}&file_type=json"
ECB_URL = "https://data-api.ecb.europa.eu/service/data/{}/{}?format=csvdata"

# Effective lower bounds used to constrain the Taylor rate (a rule cannot ask for less than this)
ELB = {"us": 0.125, "ea": -0.5}
# Neutral real rates (r*) and inflation targets
R_STAR = {"us": 0.5, "ea": 0.0}
PI_STAR = 2.0
U_STAR_WINDOW = 120   # months of past unemployment used as the euro-area u* proxy


CACHE_DIR = "data_cache"   # downloaded series are saved here, so a re-run does not download again


def _http_get(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def _retry(fn, retries: int = 4):
    last = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(str(last))


def _cached(name: str, download):
    """Read a series from the local cache, or download it once and save it."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, name.replace("/", "_") + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].rename(name)
    t0 = time.time()
    s = download().rename(name)
    s.to_frame().to_csv(path)
    print(f"  downloaded {name:<45} {len(s):>6} obs  ({time.time() - t0:.0f}s)")
    return s


def _fred_api(series_id: str, key: str) -> pd.Series:
    obs = json.loads(_http_get(FRED_API_URL.format(series_id, key)))["observations"]
    return pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})


def _fred_csv(series_id: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(_http_get(FRED_CSV_URL.format(series_id))), index_col=0, parse_dates=True)
    return df.iloc[:, 0]


def fetch_fred(series_id: str) -> pd.Series:
    """FRED series: official API first (needs FRED_API_KEY), public CSV as fallback, cached on disk."""
    key = (os.environ.get("FRED_API_KEY") or "").strip()

    def download():
        errors = []
        sources = ([("API", lambda: _fred_api(series_id, key))] if key else []) + [("CSV", lambda: _fred_csv(series_id))]
        for label, get in sources:
            try:
                s = _retry(get, retries=3)
                return pd.to_numeric(s.replace(".", np.nan), errors="coerce").dropna().sort_index()
            except Exception as e:
                errors.append(f"{label}: {e}")
        raise RuntimeError(f"FRED {series_id} failed -> " + " | ".join(errors))
    return _cached(series_id, download)


def fetch_ecb(flow: str, key: str) -> pd.Series:
    """One series from the ECB Data Portal API (no key needed), cached on disk."""
    def download():
        def go():
            df = pd.read_csv(io.StringIO(_http_get(ECB_URL.format(flow, key), timeout=60)))
            s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                          index=pd.to_datetime(df["TIME_PERIOD"]))
            return s.dropna().sort_index()
        return _retry(go, retries=3)
    return _cached(f"{flow}.{key}", download)


def fetch_ecb_first(candidates, max_age_months: int = 6) -> pd.Series:
    """Try several ECB keys in order; return the first that downloads and is still being updated.
    A discontinued series (last value older than max_age_months) is used only if nothing fresher exists."""
    errors, stale = [], None
    cutoff = pd.Timestamp.today() - pd.DateOffset(months=max_age_months)
    for flow, key in candidates:
        try:
            s = fetch_ecb(flow, key)
        except Exception as e:
            errors.append(f"{flow}.{key}: {e}")
            continue
        if len(s) and s.index[-1] >= cutoff:
            return s
        if len(s) and stale is None:
            stale = s
            print(f"  note: {flow}.{key} ends {s.index[-1]:%Y-%m} (no longer updated), trying next key")
    if stale is not None:
        return stale
    raise RuntimeError("; ".join(errors))


def monthly(s: pd.Series, how: str = "last") -> pd.Series:
    g = s.groupby(s.index.to_period("M"))
    return g.last() if how == "last" else g.mean()


def ecb_policy_rate(dfr: pd.Series) -> pd.Series:
    """
    ECB policy rate. Since October 2008 the deposit facility rate (DFR) steers money-market rates;
    before that the main refinancing rate (MRO) did, and it sat 1 point above the DFR.
    """
    pol = dfr.copy()
    pol[pol.index < pd.Timestamp("2008-10-15")] += 1.0
    return pol


def load_data(fred=fetch_fred, ecb_first=fetch_ecb_first, verbose: bool = True) -> pd.DataFrame:
    raw = {k: fred(v) for k, v in FRED_SERIES.items()}

    try:
        core = ecb_first(ECB_SERIES["ea_core_hicp"]); infl_label = "core HICP"
    except Exception:
        core = ecb_first(ECB_SERIES["ea_hicp"]); infl_label = "headline HICP (core not available)"
    try:
        ea_u = ecb_first(ECB_SERIES["ea_unrate"]); u_label = "ECB/Eurostat"
    except Exception:
        ea_u = fred(FRED_FALLBACK_EA_UNRATE); u_label = "OECD via FRED"
    ea_y2 = ecb_first(ECB_SERIES["ea_y2"])

    df = pd.DataFrame({
        "us_infl": monthly(raw["us_core_pce"]).pct_change(12) * 100,
        "us_unrate": monthly(raw["us_unrate"]),
        "us_policy": monthly(raw["us_policy"]),
        "us_y2": monthly(raw["us_y2"]),
        "us_cash": monthly(raw["us_cash"]),
        "ea_infl": monthly(core),
        "ea_unrate": monthly(ea_u),
        "ea_policy": monthly(ecb_policy_rate(raw["ea_dfr"])),
        "ea_y2": monthly(ea_y2),
        "eurusd": monthly(raw["eurusd"]),
    })
    nrou = raw["us_nrou"].copy(); nrou.index = nrou.index.to_period("M")
    df["us_nrou"] = nrou.reindex(df.index.union(nrou.index)).ffill().reindex(df.index)
    df["ea_ustar"] = df["ea_unrate"].rolling(U_STAR_WINDOW, min_periods=60).mean()
    df["ea_cash"] = df["ea_policy"]   # funding proxy for euro positions

    # publication lags: inflation and unemployment of month m known at end of m+1
    for c in ["us_infl", "us_unrate", "ea_infl", "ea_unrate", "ea_ustar"]:
        df[c] = df[c].shift(1)
    df = df.loc[df.index < pd.Timestamp.today().to_period("M")]
    macro = ["us_infl", "us_unrate", "us_nrou", "ea_infl", "ea_unrate", "ea_ustar"]
    df[macro] = df[macro].ffill(limit=2)
    df[["us_cash", "ea_policy", "ea_cash"]] = df[["us_cash", "ea_policy", "ea_cash"]].ffill(limit=1)

    if verbose:
        print(f"Euro-area inflation: {infl_label}; unemployment: {u_label}")
        print("Last observation per series:")
        print(df.apply(lambda c: c.last_valid_index()).to_string())
    return df


# --------------------------------------------------------------------------
# 2. Taylor rules and gaps
# --------------------------------------------------------------------------

def taylor_rate(infl: pd.Series, unrate: pd.Series, ustar: pd.Series, r_star: float,
                a_pi: float = 0.5, a_gap: float = 0.5, okun: float = 2.0) -> pd.Series:
    """Taylor (1993): i = r* + pi + a_pi (pi - pi*) + a_gap * gap, with gap = okun * (u* - u)."""
    gap = okun * (ustar - unrate)
    return r_star + infl + a_pi * (infl - PI_STAR) + a_gap * gap


def build_signals(df: pd.DataFrame, constrained: bool = True, a_gap: float = 0.5) -> pd.DataFrame:
    """
    Unconstrained and ELB-constrained Taylor rates for both economies, and the gaps.
    market gap = 2y yield - Taylor rate; policy gap = policy rate - Taylor rate.
    divergence = US market gap - euro-area market gap.
    """
    s = pd.DataFrame(index=df.index)
    s["us_taylor_raw"] = taylor_rate(df["us_infl"], df["us_unrate"], df["us_nrou"], R_STAR["us"], a_gap=a_gap)
    s["ea_taylor_raw"] = taylor_rate(df["ea_infl"], df["ea_unrate"], df["ea_ustar"], R_STAR["ea"], a_gap=a_gap)
    for c in ["us", "ea"]:
        raw = s[f"{c}_taylor_raw"]
        s[f"{c}_taylor"] = raw.clip(lower=ELB[c]) if constrained else raw
        s[f"{c}_policy_gap"] = df[f"{c}_policy"] - s[f"{c}_taylor"]
        s[f"{c}_market_gap"] = df[f"{c}_y2"] - s[f"{c}_taylor"]
    s["divergence"] = s["us_market_gap"] - s["ea_market_gap"]
    return s


# --------------------------------------------------------------------------
# 3. Returns
# --------------------------------------------------------------------------

def par_bond_price(coupon, yld, maturity: float):
    c, y = np.asarray(coupon, float), np.asarray(yld, float)
    n = 2 * maturity
    h = np.where(np.abs(y / 2) < 1e-10, 1e-10, y / 2)
    disc = (1 + h) ** (-n)
    return c / 2 * (1 - disc) / h + disc


def bond_excess(y_pct: pd.Series, cash_pct: pd.Series, maturity: float = 2.0) -> pd.Series:
    """
    Monthly excess return (decimal) of a constant-maturity bond bought at par at end of month t
    and revalued at the yield of end of month t+1, funded at the cash rate of month t.
    """
    y, y_prev = y_pct / 100, y_pct.shift(1) / 100
    price = pd.Series(par_bond_price(y_prev.values, y.values, maturity), index=y_pct.index)
    return price - 1 + y_prev / 12 - cash_pct.shift(1) / 100 / 12


def fx_excess(eurusd: pd.Series, ea_cash: pd.Series, us_cash: pd.Series) -> pd.Series:
    """Excess return of long EUR vs USD: spot change plus the interest-rate differential (carry)."""
    return np.log(eurusd).diff() + (ea_cash.shift(1) - us_cash.shift(1)) / 100 / 12


# --------------------------------------------------------------------------
# 4. Positions, backtest, statistics
# --------------------------------------------------------------------------

def position(signal: pd.Series, scale: float = 2.0) -> pd.Series:
    """Continuous position in [-1, 1]; a gap of `scale` percentage points gives a full position."""
    return (signal / scale).clip(-1, 1)


def backtest(pos: pd.Series, ret: pd.Series, cost_bp: float = 1.0) -> pd.Series:
    w = pos.reindex(ret.index)
    turnover = w.diff().abs()
    return (w.shift(1) * ret - turnover.shift(1) * cost_bp / 10_000).dropna()


def perf_stats(r: pd.Series) -> pd.Series:
    r = r.dropna()
    cum = r.cumsum()
    ann_ret, ann_vol = r.mean() * 12, r.std() * np.sqrt(12)
    return pd.Series({
        "Ann. return (%)": ann_ret * 100,
        "Ann. vol (%)": ann_vol * 100,
        "Sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "Max drawdown (%)": (cum - cum.cummax()).min() * 100,
        "Skewness": r.skew(),
        "Hit rate (%)": (r > 0).mean() * 100,
        "Months": len(r),
    })


def predictive_regression(signal: pd.Series, target: pd.Series, horizon: int) -> pd.Series:
    """target_{t+h} - target_t on signal_t, Newey-West errors with h lags."""
    dy = target.shift(-horizon) - target
    data = pd.concat([dy.rename("dy"), signal.rename("x")], axis=1).dropna()
    res = sm.OLS(data["dy"], sm.add_constant(data["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": horizon})
    return pd.Series({"beta": res.params["x"], "t-stat (NW)": res.tvalues["x"], "R2": res.rsquared, "N": int(res.nobs)})


def run_all(df: pd.DataFrame, constrained: bool = True, a_gap: float = 0.5, scale: float = 2.0,
            cost_bp: float = 1.0):
    sig = build_signals(df, constrained, a_gap)
    r_us = bond_excess(df["us_y2"], df["us_cash"])
    r_ea = bond_excess(df["ea_y2"], df["ea_cash"])
    r_fx = fx_excess(df["eurusd"], df["ea_cash"], df["us_cash"])

    strategies = {
        # euro-area 2-year duration
        "EUR 2y: long (benchmark)": backtest(pd.Series(1.0, index=df.index), r_ea, cost_bp),
        "EUR 2y: market gap": backtest(position(sig["ea_market_gap"], scale), r_ea, cost_bp),
        "EUR 2y: policy gap": backtest(position(sig["ea_policy_gap"], scale), r_ea, cost_bp),
        # US 2-year duration (same rule, for comparison)
        "USD 2y: market gap": backtest(position(sig["us_market_gap"], scale), r_us, cost_bp),
        # divergence trades
        "Divergence: US vs EUR 2y spread": backtest(position(sig["divergence"], scale), r_us - r_ea, cost_bp),
        "Divergence: EUR/USD": backtest(position(sig["divergence"], scale), r_fx, cost_bp),
    }
    rets = pd.DataFrame(strategies)
    start = sig[["ea_market_gap", "us_market_gap"]].dropna().index[0]
    rets = rets.loc[rets.index > start]
    return {"signals": sig, "returns": rets, "r_us": r_us, "r_ea": r_ea, "r_fx": r_fx}


EPISODES = {
    "Global financial crisis": ("2008-07", "2009-06"),
    "Euro debt crisis": ("2011-04", "2012-09"),
    "ECB negative rates and QE": ("2014-06", "2015-12"),
    "COVID-19": ("2020-02", "2020-12"),
    "2022 hiking cycle": ("2022-01", "2022-12"),
    "2024-25 easing": ("2024-06", "2025-06"),
}


def episode_table(rets: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, (a, b) in EPISODES.items():
        w = rets.loc[(rets.index >= pd.Period(a, "M")) & (rets.index <= pd.Period(b, "M"))]
        if len(w):
            rows[name] = w.sum() * 100
    return pd.DataFrame(rows).T
