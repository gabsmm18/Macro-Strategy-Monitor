"""
G10 FX Carry + Value + Momentum — core library.

Universe: G10 currencies vs USD (EUR, GBP, JPY, CHF, AUD, NZD, CAD, NOK, SEK).
Data: FRED — daily FX fixings (Fed H.10), OECD 3-month interbank rates, consumer price indices.

Conventions
-----------
* FX is expressed as USD per 1 unit of foreign currency (S): a rise = foreign currency appreciates.
* Monthly excess return of LONG foreign / SHORT USD in month t+1:
      xr_{t+1} = ln(S_{t+1}/S_t) + (i*_t - i_t)/12
* Three signals, all known at the end of month t:
      carry_t    = i*_t - i_t
      value_t    = -(q_t - mean of q over the previous 5 years),  q = ln S + ln P_US - ln P*   (real exchange rate)
      momentum_t = sum of xr over the previous 12 months
* Each signal is turned into a cross-sectional z-score; the composite is their average.
  Long the 3 currencies with the highest composite score, short the 3 lowest.
* CPI is lagged to its publication date (1 month for monthly series, 1 month after quarter-end for quarterly ones),
  so the value signal never uses a price index before it was released.
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 1. Data definitions
# --------------------------------------------------------------------------

FX_SERIES = {  # FRED id, True if quoted as foreign per USD (invert)
    "EUR": ("DEXUSEU", False), "GBP": ("DEXUSUK", False), "AUD": ("DEXUSAL", False),
    "NZD": ("DEXUSNZ", False), "JPY": ("DEXJPUS", True), "CHF": ("DEXSZUS", True),
    "CAD": ("DEXCAUS", True), "NOK": ("DEXNOUS", True), "SEK": ("DEXSDUS", True),
}
RATE_SERIES = {
    "USD": "IR3TIB01USM156N", "EUR": "IR3TIB01EZM156N", "GBP": "IR3TIB01GBM156N",
    "JPY": "IR3TIB01JPM156N", "CHF": "IR3TIB01CHM156N", "AUD": "IR3TIB01AUM156N",
    "NZD": "IR3TIB01NZM156N", "CAD": "IR3TIB01CAM156N", "NOK": "IR3TIB01NOM156N",
    "SEK": "IR3TIB01SEM156N",
}
# Consumer price index levels. Candidates in order of preference; the freshest one is used and
# older/longer series are spliced on to extend its history backwards.
#   ("oecd", ISO3, freq) -> OECD Data Explorer API, dataset DF_PRICES_ALL (CPI, index, total, not adjusted)
#   ("bis", ISO2, freq)  -> BIS long consumer price series (WS_LONG_CPI, index 2010 = 100)
#   ("fred", id)         -> FRED
CPI_SERIES = {
    "USD": [("fred", "CPIAUCNS"), ("oecd", "USA", "M")],
    "EUR": [("fred", "CP0000EZ19M086NEST"), ("oecd", "EA20", "M"), ("bis", "XM", "M")],
    "GBP": [("oecd", "GBR", "M"), ("bis", "GB", "M"), ("fred", "GBRCPIALLMINMEI")],
    "JPY": [("oecd", "JPN", "M"), ("bis", "JP", "M"), ("fred", "JPNCPIALLMINMEI")],
    "CHF": [("oecd", "CHE", "M"), ("bis", "CH", "M"), ("fred", "CHECPIALLMINMEI")],
    "AUD": [("oecd", "AUS", "Q"), ("bis", "AU", "Q"), ("fred", "AUSCPIALLQINMEI")],
    "NZD": [("oecd", "NZL", "Q"), ("bis", "NZ", "Q"), ("fred", "NZLCPIALLQINMEI")],
    "CAD": [("oecd", "CAN", "M"), ("bis", "CA", "M"), ("fred", "CANCPIALLMINMEI")],
    "NOK": [("oecd", "NOR", "M"), ("bis", "NO", "M"), ("fred", "NORCPIALLMINMEI")],
    "SEK": [("oecd", "SWE", "M"), ("bis", "SE", "M"), ("fred", "SWECPIALLMINMEI")],
}
# Short-rate proxies used only to extend a 3M interbank series that has stopped being updated
RATE_PROXIES = {"EUR": "ECBESTRVOLWGTTRMDMNRT", "GBP": "IUDSOIA"}

OECD_URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
            "{iso}.{freq}.N.CPI.IX._T.N._Z?startPeriod=1980&format=csvfilewithlabels")
BIS_URL = "https://stats.bis.org/api/v1/data/WS_LONG_CPI/{freq}.{iso}.628?format=csv"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations?series_id={}&api_key={}&file_type=json"
CACHE_DIR = "data_cache"


def _http_get(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def fetch_fred(series_id: str, retries: int = 3) -> pd.Series:
    """FRED series via the official API (FRED_API_KEY), CSV as fallback; cached on disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, series_id + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].rename(series_id)
    key = (os.environ.get("FRED_API_KEY") or "").strip()
    last = None
    for attempt in range(retries):
        try:
            if key:
                obs = json.loads(_http_get(FRED_API_URL.format(series_id, key)))["observations"]
                s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
            else:
                s = pd.read_csv(io.StringIO(_http_get(FRED_CSV_URL.format(series_id))), index_col=0, parse_dates=True).iloc[:, 0]
            s = pd.to_numeric(s.replace(".", np.nan), errors="coerce").dropna().sort_index().rename(series_id)
            s.to_frame().to_csv(path)
            return s
        except Exception as e:
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"FRED {series_id}: {last}")


def _cached_get(name, download):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, name.replace("/", "_") + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].rename(name)
    s = download().rename(name)
    s.to_frame().to_csv(path)
    return s


def _parse_periods(tp: pd.Series) -> pd.DatetimeIndex:
    tp = tp.astype(str).str.replace("-Q", "Q", regex=False)
    return pd.PeriodIndex(tp, freq="Q").to_timestamp() if tp.str.contains("Q").any() else pd.to_datetime(tp)


def fetch_oecd_cpi(iso, freq="M"):
    def dl():
        df = pd.read_csv(io.StringIO(_http_get(OECD_URL.format(iso=iso, freq=freq), timeout=60)))
        s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values, index=_parse_periods(df["TIME_PERIOD"]))
        return s.dropna().sort_index()
    return _cached_get(f"OECD_CPI_{iso}_{freq}", dl)


def fetch_bis_cpi(iso, freq="M"):
    def dl():
        df = pd.read_csv(io.StringIO(_http_get(BIS_URL.format(iso=iso, freq=freq), timeout=60)))
        s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values, index=_parse_periods(df["TIME_PERIOD"]))
        return s.dropna().sort_index()
    return _cached_get(f"BIS_CPI_{iso}_{freq}", dl)


def splice(primary: pd.Series, older: pd.Series) -> pd.Series:
    """Extend `primary` backwards with `older`, rescaled to match at the first common date."""
    common = primary.index.intersection(older.index)
    if len(common) == 0 or older.index[0] >= primary.index[0]:
        return primary
    t0 = common[0]
    ext = older.loc[older.index < primary.index[0]] * primary.loc[t0] / older.loc[t0]
    return pd.concat([ext, primary]).sort_index()


def _monthly_last(s):
    return s.groupby(s.index.to_period("M")).last()


def _monthly_period(s):
    out = s.copy(); out.index = out.index.to_period("M")
    return out.groupby(level=0).last()


def _cpi_candidate(spec, fetch, fetch_oecd, fetch_bis):
    src = spec[0]
    if src == "fred":
        return fetch(spec[1])
    if src == "oecd":
        return fetch_oecd(spec[1], spec[2])
    return fetch_bis(spec[1], spec[2])


def _to_monthly_lagged(s):
    """Monthly CPI lagged to its release: monthly +1 month, quarterly spread over the quarter and
    available one month after the quarter ends."""
    quarterly = len(s) > 8 and pd.Series(s.index).diff().dt.days.median() > 60
    m = _monthly_period(s)
    if quarterly:
        full = pd.period_range(m.index[0], m.index[-1] + 2, freq="M")
        m = m.reindex(full).ffill().shift(3)
    else:
        m = m.shift(1)
    return m.dropna(), quarterly


def load_cpi(fetch=fetch_fred, fetch_oecd=fetch_oecd_cpi, fetch_bis=fetch_bis_cpi, verbose=True):
    cpi, used = {}, {}
    for ccy, cands in CPI_SERIES.items():
        got = []
        for spec in cands:
            try:
                s = _cpi_candidate(spec, fetch, fetch_oecd, fetch_bis)
                if len(s) < 24:
                    raise ValueError("too short")
                m, q = _to_monthly_lagged(s)
                got.append((":".join(map(str, spec)), m, q))
            except Exception as e:
                if verbose:
                    print(f"  CPI {ccy}: {':'.join(map(str, spec))} unavailable ({str(e)[:80]})")
        if not got:
            raise RuntimeError(f"No CPI source available for {ccy}")
        got.sort(key=lambda g: (g[1].index[-1], -g[1].index[0].ordinal), reverse=True)
        name, base, q = got[0]
        for _, older, _ in got[1:]:
            base = splice(base, older)
        cpi[ccy] = base
        used[ccy] = {"source used": name, "frequency": "quarterly" if q else "monthly",
                     "first (after splicing)": str(base.index[0]), "last available (after lag)": str(base.index[-1])}
    return pd.DataFrame(cpi).sort_index(), pd.DataFrame(used).T


def load_data(fetch=fetch_fred, fetch_oecd=fetch_oecd_cpi, fetch_bis=fetch_bis_cpi, start="1995-01",
              max_ffill_months=4, cpi_ffill_months=6, verbose=True):
    spot, rates = {}, {}
    for ccy, (sid, inv) in FX_SERIES.items():
        s = fetch(sid)
        spot[ccy] = _monthly_last(1.0 / s if inv else s)
    for ccy, sid in RATE_SERIES.items():
        r = _monthly_period(fetch(sid))
        if ccy in RATE_PROXIES:   # extend a stale 3M series with an overnight rate + the last observed spread
            try:
                px = fetch(RATE_PROXIES[ccy])
                px = px.groupby(px.index.to_period("M")).mean()
                common = r.index.intersection(px.index)
                if len(common) and px.index[-1] > r.index[-1]:
                    spread = (r.loc[common] - px.loc[common]).iloc[-6:].mean()
                    tail = px.loc[px.index > r.index[-1]] + spread
                    r = pd.concat([r, tail])
                    if verbose:
                        print(f"  3M rate {ccy}: extended from {common[-1]} with {RATE_PROXIES[ccy]} + {spread:.2f}pp")
            except Exception as e:
                if verbose:
                    print(f"  3M rate {ccy}: proxy unavailable ({str(e)[:60]})")
        rates[ccy] = r
    spot = pd.DataFrame(spot).sort_index()
    spot = spot.loc[spot.index < pd.Timestamp.today().to_period("M")]   # drop the incomplete month
    rates = pd.DataFrame(rates).sort_index()
    cpi, cpi_info = load_cpi(fetch, fetch_oecd, fetch_bis, verbose=verbose)
    idx = spot.index
    rates = rates.reindex(idx.union(rates.index)).ffill(limit=max_ffill_months).reindex(idx)
    cpi = cpi.reindex(idx.union(cpi.index)).ffill(limit=cpi_ffill_months).reindex(idx)
    sp = pd.Period(start, "M")
    if verbose:
        print("Last observation used:")
        print(pd.DataFrame({"FX": spot.apply(lambda c: c.last_valid_index()),
                            "3M rate": rates.apply(lambda c: c.last_valid_index()),
                            "CPI": cpi.apply(lambda c: c.last_valid_index())}).to_string())
    return spot.loc[spot.index >= sp], rates.loc[rates.index >= sp], cpi.loc[cpi.index >= sp], cpi_info


# --------------------------------------------------------------------------
# 2. Returns and signals
# --------------------------------------------------------------------------

def carry_signal(rates):
    ccys = [c for c in rates.columns if c != "USD"]
    return rates[ccys].sub(rates["USD"], axis=0)


def excess_returns(spot, rates):
    carry = carry_signal(rates)[spot.columns]
    return np.log(spot).diff() + carry.shift(1) / 1200.0


def real_exchange_rate(spot, cpi):
    """q = ln S + ln P_US - ln P*  (higher = foreign currency more expensive in real terms)."""
    ccys = spot.columns
    return np.log(spot) + np.log(cpi["USD"]).values[:, None] - np.log(cpi[ccys])


def value_signal(spot, cpi, window=60, min_periods=36):
    q = real_exchange_rate(spot, cpi)
    return -(q - q.rolling(window, min_periods=min_periods).mean())


def momentum_signal(xr, lookback=12):
    return xr.rolling(lookback, min_periods=lookback).sum()


def zscore(df):
    """Cross-sectional z-score each month."""
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def composite(signals: dict, weights: dict | None = None):
    weights = weights or {k: 1.0 for k in signals}
    zs = {k: zscore(v) for k, v in signals.items()}
    tot = sum(weights.values())
    out = sum(zs[k] * weights[k] for k in signals) / tot
    # require every signal to be available for a currency to be ranked
    mask = pd.concat([z.notna() for z in zs.values()]).groupby(level=0).all()
    return out.where(mask.reindex_like(out).fillna(False))


# --------------------------------------------------------------------------
# 3. Portfolios and backtest
# --------------------------------------------------------------------------

def rank_weights(score, n=3):
    w = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    for t, row in score.iterrows():
        row = row.dropna()
        if len(row) < 2 * n:
            continue
        r = row.sort_values()
        w.loc[t, r.index[-n:]] = 1.0 / n
        w.loc[t, r.index[:n]] = -1.0 / n
    return w


def momentum_filter(w, mom):
    mom = mom.reindex_like(w)
    return w.where(((w > 0) & (mom > 0)) | ((w < 0) & (mom < 0)), 0.0)


def backtest(weights, xr, cost_bps=3.0):
    w = weights.reindex(xr.index).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * xr.fillna(0.0)).sum(axis=1)
    turnover = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1).shift(1).fillna(0.0)
    cost = turnover * cost_bps / 10_000
    return pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover})


def perf_stats(r):
    r = r.dropna(); r = r[r.ne(0).cummax()]
    cum = r.cumsum(); dd = cum - cum.cummax()
    vol = r.std() * np.sqrt(12)
    down = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(12)
    return pd.Series({
        "Ann. return %": r.mean() * 1200, "Ann. vol %": vol * 100,
        "Sharpe": r.mean() * 12 / vol if vol > 0 else np.nan,
        "Sortino": r.mean() * 12 / down if down > 0 else np.nan,
        "Max DD %": dd.min() * 100, "Skew": r.skew(), "Worst month %": r.min() * 100,
        "Hit rate %": (r > 0).mean() * 100, "Turnover / yr": np.nan, "Months": len(r),
        "Start": str(r.index[0]), "End": str(r.index[-1]),
    })


def run_all(spot, rates, cpi, n=3, value_window=60, mom_lookback=12, filter_lookback=3,
            cost_bps=3.0, signal_weights=None, start_eval="2000-01"):
    xr = excess_returns(spot, rates)
    carry = carry_signal(rates)[spot.columns]
    value = value_signal(spot, cpi, window=value_window)
    mom = momentum_signal(xr, mom_lookback)
    mom_filter = momentum_signal(xr, filter_lookback)
    comp = composite({"carry": carry, "value": value, "momentum": mom}, signal_weights)
    W = {
        "Carry": rank_weights(carry, n),
        "Value": rank_weights(value, n),
        "Momentum (12m, cross-section)": rank_weights(mom, n),
    }
    W["Carry + momentum filter (old strategy)"] = momentum_filter(W["Carry"], mom_filter)
    W["Carry + Value + Momentum (new)"] = rank_weights(comp, n)
    sp = pd.Period(start_eval, "M")
    res = {}
    for k, w in W.items():
        bt = backtest(w, xr, cost_bps)
        res[k] = bt.loc[bt.index >= sp]
    return {"xr": xr, "carry": carry, "value": value, "mom": mom, "composite": comp,
            "weights": W, "results": res}


def stats_table(res):
    rows = {}
    for k, bt in res.items():
        s = perf_stats(bt["net"])
        s["Turnover / yr"] = bt["turnover"].mean() * 12
        rows[k] = s
    return pd.DataFrame(rows).T


EPISODES = {
    "GFC carry crash (Aug–Dec 2008)": ("2008-08", "2008-12"),
    "Euro debt crisis (May 2010–Jun 2012)": ("2010-05", "2012-06"),
    "Taper tantrum (May–Aug 2013)": ("2013-05", "2013-08"),
    "SNB floor removal / oil crash (Dec 2014–Mar 2015)": ("2014-12", "2015-03"),
    "COVID shock (Feb–Apr 2020)": ("2020-02", "2020-04"),
    "Fed hiking cycle (2022)": ("2022-01", "2022-12"),
}


def episode_table(res):
    out = {}
    for k, bt in res.items():
        out[k] = {e: bt["net"].loc[a:b].sum() * 100 for e, (a, b) in EPISODES.items()}
    return pd.DataFrame(out)


def factor_regression(new, carry_factor, mom_factor, value_factor, lags=6):
    import statsmodels.api as sm
    df = pd.concat({"new": new, "Carry factor": carry_factor, "Momentum factor": mom_factor,
                    "Value factor": value_factor}, axis=1).dropna()
    df = df[df["new"].ne(0).cummax()]
    m = sm.OLS(df["new"], sm.add_constant(df.drop(columns="new"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    tab = pd.DataFrame({"coef": m.params, "t-stat": m.tvalues})
    tab.loc["const", "coef"] *= 1200   # alpha in % per year
    tab = tab.rename(index={"const": "Alpha (% per year)"})
    return tab, m.rsquared, int(m.nobs)


def current_positions(out):
    ok = out["composite"].notna().sum(axis=1) >= 6
    t = ok[ok].index[-1]
    df = pd.DataFrame({
        "Carry (pp)": out["carry"].loc[t],
        "Value (real FX gap, %)": out["value"].loc[t] * 100,
        "Momentum 12m (%)": out["mom"].loc[t] * 100,
        "Composite z": out["composite"].loc[t],
        "Weight next month": out["weights"]["Carry + Value + Momentum (new)"].loc[t],
    }).sort_values("Composite z", ascending=False)
    df.attrs["as_of"] = str(t)
    return df


def drawdown(r):
    cum = r.fillna(0).cumsum()
    return cum - cum.cummax()


def coverage(out):
    """Number of currencies with all three signals available, per month."""
    return out["composite"].notna().sum(axis=1)
