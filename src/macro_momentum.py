"""
Macro Momentum: a systematic global macro strategy on G10 bonds, equities and currencies.

Positions follow 12-month trends in macroeconomic fundamentals (growth, inflation, international
competitiveness, monetary policy, risk sentiment), following Brooks (2017), "A Half Century of
Macro Momentum", AQR.

Data (all free):
  FRED                 daily FX fixings, 3M interbank rates, US 10y yield, overnight rates
  OECD Data Explorer   10y government bond yields, 3M rates, share price indices (DF_FINMARK),
                       composite leading indicators (DF_CLI), CPI (DF_PRICES_ALL)
  BIS                  long consumer price series
Author: Mattia Mariani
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
# 0. Universe and data sources
# --------------------------------------------------------------------------

CCYS = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD", "NOK", "SEK"]
FX_CCYS = [c for c in CCYS if c != "USD"]

# Market for each currency: ISO3 used for bonds/equities, ISO3 candidates for macro data, FRED 2-letter code
MARKETS = {
    "USD": {"iso": "USA", "macro": ["USA"], "fred": "US", "name": "United States"},
    "EUR": {"iso": "DEU", "macro": ["EA20", "DEU"], "fred": "DE", "name": "Euro area (Germany for bonds/equities)"},
    "GBP": {"iso": "GBR", "macro": ["GBR"], "fred": "GB", "name": "United Kingdom"},
    "JPY": {"iso": "JPN", "macro": ["JPN"], "fred": "JP", "name": "Japan"},
    "CHF": {"iso": "CHE", "macro": ["CHE"], "fred": "CH", "name": "Switzerland"},
    "AUD": {"iso": "AUS", "macro": ["AUS"], "fred": "AU", "name": "Australia"},
    "NZD": {"iso": "NZL", "macro": ["NZL"], "fred": "NZ", "name": "New Zealand"},
    "CAD": {"iso": "CAN", "macro": ["CAN"], "fred": "CA", "name": "Canada"},
    "NOK": {"iso": "NOR", "macro": ["NOR"], "fred": "NO", "name": "Norway"},
    "SEK": {"iso": "SWE", "macro": ["SWE"], "fred": "SE", "name": "Sweden"},
}

FX_SERIES = {  # FRED id, True if quoted as foreign currency per USD (invert)
    "EUR": ("DEXUSEU", False), "GBP": ("DEXUSUK", False), "AUD": ("DEXUSAL", False),
    "NZD": ("DEXUSNZ", False), "JPY": ("DEXJPUS", True), "CHF": ("DEXSZUS", True),
    "CAD": ("DEXCAUS", True), "NOK": ("DEXNOUS", True), "SEK": ("DEXSDUS", True),
}
DEM_PER_EUR = 1.95583           # euro conversion rate, used to extend EUR before 1999 with the Deutsche mark

# CPI candidates (same logic as my FX carry + value + momentum project)
CPI_SERIES = {
    "USD": [("fred", "CPIAUCNS"), ("oecd", "USA", "M")],
    "EUR": [("fred", "CP0000EZ19M086NEST"), ("oecd", "EA20", "M"), ("bis", "XM", "M"), ("bis", "DE", "M")],
    "GBP": [("oecd", "GBR", "M"), ("bis", "GB", "M")],
    "JPY": [("oecd", "JPN", "M"), ("bis", "JP", "M")],
    "CHF": [("oecd", "CHE", "M"), ("bis", "CH", "M")],
    "AUD": [("oecd", "AUS", "Q"), ("bis", "AU", "Q")],
    "NZD": [("oecd", "NZL", "Q"), ("bis", "NZ", "Q")],
    "CAD": [("oecd", "CAN", "M"), ("bis", "CA", "M")],
    "NOK": [("oecd", "NOR", "M"), ("bis", "NO", "M")],
    "SEK": [("oecd", "SWE", "M"), ("bis", "SE", "M")],
}

OECD_BASE = "https://sdmx.oecd.org/public/rest/data/"
FINMARK_FLOW = "OECD.SDD.STES,DSD_STES@DF_FINMARK"    # dims: REF_AREA.FREQ.MEASURE.UNIT.ACTIVITY.ADJ.TRANSF.HORIZ.METHOD
CLI_FLOW = "OECD.SDD.STES,DSD_STES@DF_CLI"            # dims: REF_AREA.FREQ.MEASURE.UNIT.ACTIVITY.ADJ.TRANSF.HORIZ.METHOD
CPI_URL = (OECD_BASE + "OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
           "{iso}.{freq}.N.CPI.IX._T.N._Z?startPeriod=1975&format=csvfilewithlabels")
BIS_URL = "https://stats.bis.org/api/v1/data/WS_LONG_CPI/{freq}.{iso}.628?format=csv"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations?series_id={}&api_key={}&file_type=json"
CACHE_DIR = "data_cache"

# FRED fallbacks (OECD Main Economic Indicators, some no longer updated) and fresh US series
FRED_FALLBACK = {
    "IRLT": lambda c: (["GS10"] if c == "US" else []) + [f"IRLTLT01{c}M156N"],
    "IR3TIB": lambda c: [f"IR3TIB01{'EZ' if c == 'DE' else c}M156N"],
    "SHARE": lambda c: [f"SPASTT01{c}M661N"],
    "CLI": lambda c: [f"{ {'US':'USA','DE':'DEU','GB':'GBR','JP':'JPN','CH':'CHE','AU':'AUS','NZ':'NZL','CA':'CAN','NO':'NOR','SE':'SWE'}[c]}LOLITOAASTSAM"],
}
RATE_PROXIES = {"EUR": "ECBESTRVOLWGTTRMDMNRT", "GBP": "IUDSOIA", "USD": "DFF"}

# --------------------------------------------------------------------------
# 1. Download helpers (cached on disk)
# --------------------------------------------------------------------------


def _http_get(url: str, timeout: int = 60, retries: int = 4) -> str:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except Exception as e:           # OECD answers 429 when queried too fast: wait and retry
            last = e
            if "404" in str(e) or "400" in str(e):
                break
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(str(last)[:120])


def _cache_path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name.replace("/", "_").replace("+", "_") + ".csv")


def fetch_fred(series_id: str) -> pd.Series:
    path = _cache_path(series_id)
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].rename(series_id)
    key = (os.environ.get("FRED_API_KEY") or "").strip()
    if key:
        obs = json.loads(_http_get(FRED_API_URL.format(series_id, key)))["observations"]
        s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
    else:
        s = pd.read_csv(io.StringIO(_http_get(FRED_CSV_URL.format(series_id))), index_col=0, parse_dates=True).iloc[:, 0]
    s = pd.to_numeric(s.replace(".", np.nan), errors="coerce").dropna().sort_index().rename(series_id)
    s.to_frame().to_csv(path)
    return s


def _parse_periods(tp: pd.Series) -> pd.DatetimeIndex:
    tp = tp.astype(str).str.replace("-Q", "Q", regex=False)
    return pd.PeriodIndex(tp, freq="Q").to_timestamp() if tp.str.contains("Q").any() else pd.to_datetime(tp)


def fetch_oecd_table(flow: str, key: str, start: int = 1970) -> pd.DataFrame:
    """Raw OECD SDMX query (several countries/measures in one request), cached as a long table."""
    path = _cache_path(f"OECD_{flow.split('@')[-1]}_{key}")
    if os.path.exists(path):
        return pd.read_csv(path)
    url = f"{OECD_BASE}{flow}/{key}?startPeriod={start}&format=csvfilewithlabels"
    df = pd.read_csv(io.StringIO(_http_get(url, timeout=120)))
    keep = [c for c in df.columns if c.isupper() or c in ("TIME_PERIOD", "OBS_VALUE")]
    df = df[keep]
    df.to_csv(path, index=False)
    return df


SDMX_DIMS = ["REF_AREA", "FREQ", "MEASURE", "UNIT_MEASURE", "ACTIVITY", "ADJUSTMENT", "TRANSFORMATION",
             "TIME_HORIZ", "METHODOLOGY", "TRANSFORMATION_TYPE", "PRICE_BASE"]


def oecd_series(table: pd.DataFrame, area: str, measure: str) -> pd.Series | None:
    """Pick, for one country and measure, the monthly series that is most recent and longest."""
    t = table[(table["REF_AREA"] == area) & (table["MEASURE"] == measure)]
    if "FREQ" in t:
        t = t[t["FREQ"] == "M"]
    if t.empty:
        return None
    dims = [c for c in SDMX_DIMS if c in t.columns and t[c].nunique() > 1]
    best, best_key = None, None
    for _, g in (t.groupby(dims) if dims else [(None, t)]):
        s = pd.Series(pd.to_numeric(g["OBS_VALUE"], errors="coerce").values, index=_parse_periods(g["TIME_PERIOD"]))
        s = s.dropna().sort_index()
        if s.empty:
            continue
        k = (s.index[-1], len(s))
        if best_key is None or k > best_key:
            best, best_key = s, k
    return best


def fetch_oecd_cpi(iso, freq="M"):
    path = _cache_path(f"OECD_CPI_{iso}_{freq}")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    df = pd.read_csv(io.StringIO(_http_get(CPI_URL.format(iso=iso, freq=freq))))
    s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values, index=_parse_periods(df["TIME_PERIOD"])).dropna().sort_index()
    s.to_frame().to_csv(path)
    return s


def fetch_bis_cpi(iso, freq="M"):
    path = _cache_path(f"BIS_CPI_{iso}_{freq}")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    df = pd.read_csv(io.StringIO(_http_get(BIS_URL.format(iso=iso, freq=freq))))
    s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values, index=_parse_periods(df["TIME_PERIOD"])).dropna().sort_index()
    s.to_frame().to_csv(path)
    return s


# --------------------------------------------------------------------------
# 2. Monthly panels
# --------------------------------------------------------------------------


def monthly(s: pd.Series, how="mean") -> pd.Series:
    s = s.dropna()
    g = s.groupby(s.index.to_period("M"))
    return g.mean() if how == "mean" else g.last()


def splice(primary: pd.Series, older: pd.Series, ratio=False) -> pd.Series:
    """Extend `primary` backwards with `older` (levels matched by ratio, or by difference for rates)."""
    if older is None or older.empty or primary.empty or older.index[0] >= primary.index[0]:
        return primary
    common = primary.index.intersection(older.index)
    if len(common):
        t0 = common[0]
        adj = older * (primary.loc[t0] / older.loc[t0]) if ratio else older + (primary.loc[t0] - older.loc[t0])
    else:
        adj = older
    return pd.concat([adj[adj.index < primary.index[0]], primary]).sort_index()


def best_of(cands: list, ratio: bool) -> tuple[pd.Series | None, str]:
    """Freshest candidate first, then splice the others backwards."""
    got = [(n, s) for n, s in cands if s is not None and len(s.dropna()) > 24]
    if not got:
        return None, "missing"
    got.sort(key=lambda x: (x[1].index[-1], -x[1].index[0].ordinal), reverse=True)
    name, base = got[0]
    for _, s in got[1:]:
        base = splice(base, s, ratio)
    return base, name


def load_fx(fetch=fetch_fred) -> pd.DataFrame:
    out = {}
    for ccy, (sid, inv) in FX_SERIES.items():
        s = monthly(fetch(sid), "last")
        out[ccy] = 1.0 / s if inv else s
    try:                                   # EUR before 1999 = Deutsche mark at the official conversion rate
        dem = monthly(fetch("DEXGEUS"), "last")
        out["EUR"] = splice(out["EUR"], DEM_PER_EUR / dem, ratio=True)
    except Exception as e:
        print("  DEM history unavailable:", str(e)[:60])
    return pd.DataFrame(out).sort_index()


def load_cpi(fetch=fetch_fred, fetch_oecd=fetch_oecd_cpi, fetch_bis=fetch_bis_cpi, verbose=True):
    """CPI lagged to its release: monthly +1 month, quarterly once the quarter is published."""
    cpi, used = {}, {}
    for ccy, cands in CPI_SERIES.items():
        got = []
        for spec in cands:
            try:
                raw = fetch(spec[1]) if spec[0] == "fred" else (fetch_oecd if spec[0] == "oecd" else fetch_bis)(spec[1], spec[2])
                quarterly = pd.Series(raw.index).diff().dt.days.median() > 60
                m = monthly(raw, "last")
                if quarterly:
                    m = m.reindex(pd.period_range(m.index[0], m.index[-1] + 2, freq="M")).ffill().shift(3)
                else:
                    m = m.shift(1)
                got.append((":".join(map(str, spec)), m.dropna()))
            except Exception as e:
                if verbose:
                    print(f"  CPI {ccy}: {':'.join(map(str, spec))} unavailable ({str(e)[:60]})")
        s, name = best_of(got, ratio=True)
        cpi[ccy], used[ccy] = s, name
    return pd.DataFrame(cpi).sort_index(), used


def load_data(fetch=fetch_fred, fetch_table=fetch_oecd_table, fetch_oecd=fetch_oecd_cpi, fetch_bis=fetch_bis_cpi,
              verbose=True) -> dict:
    """All panels needed by the strategy, monthly (PeriodIndex), columns = currencies."""
    isos = sorted({m["iso"] for m in MARKETS.values()} | {a for m in MARKETS.values() for a in m["macro"]})
    say = print if verbose else (lambda *a, **k: None)

    def multi(flow, rest, label):
        """One request for all countries; if the OECD rejects it, one request per country."""
        try:
            return fetch_table(flow, f"{'+'.join(isos)}.{rest}")
        except Exception as e:
            say(f"  {label}: combined request failed ({str(e)[:60]}), trying country by country")
        parts = []
        for iso in isos:
            try:
                parts.append(fetch_table(flow, f"{iso}.{rest}"))
            except Exception as e:
                say(f"  {label} {iso}: unavailable ({str(e)[:50]})")
            time.sleep(1.5)
        return pd.concat(parts, ignore_index=True) if parts else None

    say("Downloading OECD financial market data (10y yields, 3M rates, share prices)…")
    fin = multi(FINMARK_FLOW, "M.IRLT+IR3TIB+SHARE......", "OECD DF_FINMARK")
    say("Downloading OECD composite leading indicators…")
    cli_t = multi(CLI_FLOW, "M.LI...AA...H", "OECD DF_CLI")

    panels, sources = {}, {}
    for measure, how, ratio in [("IRLT", "mean", False), ("IR3TIB", "mean", False), ("SHARE", "mean", True), ("CLI", "mean", True)]:
        panel, src = {}, {}
        for ccy, m in MARKETS.items():
            areas = m["macro"] if measure in ("CLI", "IR3TIB") else [m["iso"]]
            cands = []
            table = cli_t if measure == "CLI" else fin
            oecd_measure = "LI" if measure == "CLI" else measure
            if table is not None:
                for a in areas:
                    s = oecd_series(table, a, oecd_measure)
                    if s is not None:
                        cands.append((f"oecd:{a}", monthly(s)))
            for sid in FRED_FALLBACK[measure](m["fred"]):
                try:
                    cands.append((f"fred:{sid}", monthly(fetch(sid), how)))
                except Exception:
                    pass
            s, name = best_of(cands, ratio)
            if measure == "IR3TIB" and s is not None and ccy in RATE_PROXIES:
                try:                         # extend a stale 3M rate with the overnight rate + recent spread
                    px = monthly(fetch(RATE_PROXIES[ccy]))
                    if px.index[-1] > s.index[-1]:
                        common = s.index.intersection(px.index)
                        spread = (s.loc[common] - px.loc[common]).iloc[-6:].mean() if len(common) else 0.0
                        s = pd.concat([s, px[px.index > s.index[-1]] + spread])
                        name += f" + {RATE_PROXIES[ccy]}"
                except Exception:
                    pass
            panel[ccy], src[ccy] = s, name
        panels[measure] = pd.DataFrame({k: v for k, v in panel.items() if v is not None}).reindex(columns=CCYS).sort_index()
        sources[measure] = src

    say("Downloading FX and CPI…")
    panels["SPOT"] = load_fx(fetch)
    panels["CPI"], sources["CPI"] = load_cpi(fetch, fetch_oecd, fetch_bis, verbose)
    idx = pd.period_range("1980-01", max(p.dropna(how="all").index[-1] for p in panels.values()), freq="M")
    for k in panels:
        panels[k] = panels[k].reindex(idx).ffill(limit=3)
    info = pd.DataFrame({
        k: {c: f"{sources[k].get(c, '')} → {panels[k][c].last_valid_index()}" if c in panels[k] else "" for c in CCYS}
        for k in ["IRLT", "IR3TIB", "SHARE", "CLI", "CPI"]})
    info.columns = ["10y yield", "3M rate", "Share prices", "Leading indicator", "CPI"]
    return {"panels": panels, "info": info}


# --------------------------------------------------------------------------
# 3. Asset returns (monthly, excess of local cash, in decimals)
# --------------------------------------------------------------------------

BOND_DURATION = 7.5          # modified duration of a 10-year bond


def asset_returns(P: dict) -> dict:
    y, r3, sh, spot = P["IRLT"], P["IR3TIB"], P["SHARE"], P["SPOT"]
    bonds = y.shift(1) / 1200 - BOND_DURATION * y.diff() / 100 - r3.shift(1) / 1200
    equities = np.log(sh).diff() - r3.shift(1) / 1200
    carry = r3[FX_CCYS].sub(r3["USD"], axis=0)
    fx = np.log(spot[FX_CCYS]).diff() + carry.shift(1) / 1200
    return {"Bonds": bonds, "Equities": equities, "FX": fx}


# Yields and share prices are monthly averages: the return from average(t) to average(t+1) starts in the
# middle of month t, i.e. before a signal dated end-t is known. Positions in these markets therefore earn
# the return of month t+2 (a one-month skip); FX uses month-end fixings and earns month t+1.
HOLD_LAG = {"Bonds": 2, "Equities": 2, "FX": 1}

# --------------------------------------------------------------------------
# 4. Macro signals: 12-month changes in fundamentals
# --------------------------------------------------------------------------

THEMES = ["Growth", "Inflation", "Trade", "Monetary policy", "Risk sentiment"]
# +1: a rising measure is bullish for the asset; -1 bearish (Brooks 2017, Exhibit 1)
SIGNS = {
    "Equities": {"Growth": 1, "Inflation": -1, "Trade": 1, "Monetary policy": -1, "Risk sentiment": 1},
    "FX":       {"Growth": 1, "Inflation": 1, "Trade": -1, "Monetary policy": 1, "Risk sentiment": 1},
    "Bonds":    {"Growth": -1, "Inflation": -1, "Trade": -1, "Monetary policy": -1, "Risk sentiment": -1},
}
THEME_GROUPS = {"Business cycle": ["Growth", "Inflation"], "Trade": ["Trade"],
                "Monetary policy": ["Monetary policy"], "Risk sentiment": ["Risk sentiment"]}


def macro_signals(P: dict, R: dict, lookback: int = 12) -> dict:
    """Raw 1-year changes in fundamentals, dated when they are known (end of month)."""
    cli, cpi, r3, spot = P["CLI"], P["CPI"], P["IR3TIB"], P["SPOT"]
    infl = 100 * (np.log(cpi) - np.log(cpi.shift(12)))            # CPI already lagged to release
    growth = (cli - cli.shift(lookback)).shift(1)                   # CLI published ~1 month later
    inflation = infl - infl.shift(lookback)
    fx_all = np.log(spot.reindex(columns=CCYS).assign(USD=1.0))     # USD per unit, USD = 1
    chg = fx_all - fx_all.shift(lookback)
    trade = -(chg.sub(chg.mean(axis=1), axis=0))                     # depreciation vs an equal-weighted G10 basket
    monetary = r3 - r3.shift(lookback)
    eq = R["Equities"]
    risk = eq.rolling(lookback, min_periods=lookback).sum()
    return {"Growth": growth, "Inflation": inflation, "Trade": trade, "Monetary policy": monetary,
            "Risk sentiment": risk}


# --------------------------------------------------------------------------
# 5. Portfolio construction
# --------------------------------------------------------------------------

TARGET_VOL = 0.10
COST_BP = {"Bonds": 1.0, "Equities": 2.0, "FX": 3.0}   # per unit of notional turnover


def rank_weights(sig: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    """Long-short: cross-sectional ranks, demeaned, scaled so longs = +1 and shorts = -1."""
    rk = sig.rank(axis=1)
    w = rk.sub(rk.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1) / 2, axis=0)
    w = w.fillna(0.0)
    w.loc[sig.notna().sum(axis=1) < min_n] = 0.0
    return w


def directional_weights(sig: pd.DataFrame, asset_vol: pd.DataFrame) -> pd.DataFrame:
    """Directional: sign of the trend, each market sized to the same volatility."""
    d = np.sign(sig)
    w = d / asset_vol
    n = d.notna().sum(axis=1).replace(0, np.nan)
    return w.div(n, axis=0).fillna(0.0)


def vol_scale(w: pd.DataFrame, ret: pd.DataFrame, lag: int, window: int = 36, cost_bp: float = 0.0):
    """Scale a weight matrix to TARGET_VOL ex ante (trailing volatility of its own unscaled returns)."""
    raw = (w.shift(lag) * ret).sum(axis=1, min_count=1).fillna(0.0)
    raw = raw.where(w.shift(lag).abs().sum(axis=1) > 0)
    vol = raw.rolling(window, min_periods=24).std() * np.sqrt(12)
    lev = (TARGET_VOL / vol).clip(upper=20).reindex(w.index).ffill()
    ws = w.mul(lev, axis=0).fillna(0.0)
    gross = (ws.shift(lag) * ret).sum(axis=1, min_count=1)
    turnover = ws.diff().abs().sum(axis=1)
    cost = (turnover * cost_bp / 1e4).shift(lag)
    net = (gross - cost).where(ws.shift(lag).abs().sum(axis=1) > 0)
    return net, ws


def build(P: dict, lookback: int = 12, start_eval: str = "1990-01", cost_mult: float = 1.0,
          themes: list | None = None, kinds=("Long-short", "Directional")) -> dict:
    R = asset_returns(P)
    S = macro_signals(P, R, lookback)
    themes = themes or list(THEME_GROUPS)
    sub, weights = {}, {}
    for asset, ret in R.items():
        lag, cost = HOLD_LAG[asset], COST_BP[asset] * cost_mult
        cols = ret.columns
        avol = (ret.rolling(36, min_periods=24).std() * np.sqrt(12)).where(lambda v: v > 0)
        for group in themes:
            for kind in kinds:
                parts = []
                for th in THEME_GROUPS[group]:
                    sig = S[th].reindex(columns=cols) * SIGNS[asset][th]
                    if asset == "FX" and kind == "Directional":
                        # a currency trade is always relative to the dollar
                        base = S[th]["USD"] * SIGNS[asset][th]
                        sig = sig.sub(base, axis=0)
                    if asset == "Equities" and kind == "Directional" and th == "Risk sentiment":
                        # equities rise on average: compare the trend with its expanding mean
                        sig = sig - sig.expanding(60).mean()
                    w = rank_weights(sig) if kind == "Long-short" else directional_weights(sig, avol)
                    parts.append(w)
                w = sum(parts) / len(parts)
                r, ws = vol_scale(w, ret, lag, cost_bp=cost)
                sub[(asset, group, kind)] = r
                weights[(asset, group, kind)] = ws
    sp = pd.Period(start_eval, "M")
    sub = {k: v[v.index >= sp] for k, v in sub.items()}
    comp = {}
    df = pd.DataFrame(sub)

    def composite(cols):
        r = df[cols].mean(axis=1)
        vol = r.rolling(36, min_periods=24).std().shift(1) * np.sqrt(12)
        lev = (TARGET_VOL / vol).clip(upper=3).fillna(1.0)
        return r * lev, lev

    agg, agg_lev = composite(list(df.columns))
    comp["Macro momentum (all)"] = agg
    for asset in R:
        comp[asset] = composite([c for c in df.columns if c[0] == asset])[0]
    for group in themes:
        comp[group] = composite([c for c in df.columns if c[1] == group])[0]
    for kind in kinds:
        comp[kind] = composite([c for c in df.columns if c[2] == kind])[0]
    return {"R": R, "S": S, "sub": df, "comp": pd.DataFrame(comp), "weights": weights, "agg_lev": agg_lev}


# --------------------------------------------------------------------------
# 6. Evaluation
# --------------------------------------------------------------------------


def perf_stats(r: pd.Series) -> pd.Series:
    r = r.dropna()
    r = r[r.ne(0).cummax()]
    if len(r) < 24:
        return pd.Series(dtype=float)
    cum = r.cumsum(); dd = cum - cum.cummax()
    vol = r.std() * np.sqrt(12)
    down = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(12)
    import statsmodels.api as sm
    t = sm.OLS(r.values, np.ones(len(r))).fit(cov_type="HAC", cov_kwds={"maxlags": 6}).tvalues[0]
    return pd.Series({
        "Ann. return %": r.mean() * 1200, "Ann. vol %": vol * 100, "Sharpe": r.mean() * 12 / vol,
        "t-stat (NW)": t, "Sortino": r.mean() * 12 / down, "Max DD %": dd.min() * 100,
        "Calmar": r.mean() * 12 / abs(dd.min()) if dd.min() < 0 else np.nan,
        "Skew": r.skew(), "Worst month %": r.min() * 100, "Hit rate %": (r > 0).mean() * 100, "Months": len(r),
    })


def stats_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({c: perf_stats(df[c]) for c in df.columns}).T


def fx_carry_factor(P: dict, R: dict) -> pd.Series:
    r3 = P["IR3TIB"]
    carry = r3[FX_CCYS].sub(r3["USD"], axis=0)
    w = rank_weights(carry)
    return (w.shift(1) * R["FX"]).sum(axis=1, min_count=1)


def crisis_smile(mm: pd.Series, eq: pd.Series, n: int = 10) -> pd.DataFrame:
    """Quarterly returns of the strategy in the worst and best quarters for US equities."""
    df = pd.concat({"Macro momentum": mm, "US equities": eq}, axis=1).dropna()
    q = df.groupby(df.index.asfreq("Q")).sum() * 100
    worst = q.nsmallest(n, "US equities")
    best = q.nlargest(n, "US equities")
    return pd.DataFrame({
        "US equities, worst 10 quarters": worst.mean(), "US equities, best 10 quarters": best.mean(),
        "All quarters": q.mean()}).T, q


def current_positions(out: dict) -> pd.DataFrame:
    """Aggregate target weights (notional, at the portfolio's 10% vol target) by asset class and market."""
    W = out["weights"]
    t = max(w.index[-1] for w in W.values())
    lev = out["agg_lev"].iloc[-1] if len(out["agg_lev"]) else 1.0
    n = len(W)
    rows = {}
    for asset in ["Bonds", "Equities", "FX"]:
        tot = sum(w.loc[t] for (a, g, k), w in W.items() if a == asset) / n * lev
        rows[asset] = tot
    df = pd.DataFrame(rows).reindex(CCYS)
    df.attrs["as_of"] = str(t)
    return df


def signal_snapshot(out: dict) -> pd.DataFrame:
    """Latest 12-month changes in each theme, standardised across countries (z-scores)."""
    S = out["S"]
    snap = {}
    for th, s in S.items():
        last = s.dropna(how="all").iloc[-1]
        snap[th] = (last - last.mean()) / last.std()
    df = pd.DataFrame(snap).reindex(CCYS)
    df.attrs["as_of"] = {th: str(s.dropna(how="all").index[-1]) for th, s in S.items()}
    return df


def raw_snapshot(out: dict) -> pd.DataFrame:
    S = out["S"]
    units = {"Growth": "CLI pts", "Inflation": "pp", "Trade": "% depr.", "Monetary policy": "pp", "Risk sentiment": "%"}
    df = {}
    for th, s in S.items():
        last = s.dropna(how="all").iloc[-1]
        df[f"{th} ({units[th]})"] = last * (100 if th in ("Trade", "Risk sentiment") else 1)
    return pd.DataFrame(df).reindex(CCYS)
