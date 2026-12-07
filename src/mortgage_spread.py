"""
Danish Mortgage Spread: harvesting a fixed-income risk premium.

Question
--------
Danish mortgage (covered) bonds yield more than Danish government bonds. Is that spread a risk
premium worth holding, when does it fail, and can its level be used to time the position?

Trade
-----
Long Danish mortgage bonds, short Danish government bonds, both financed in repo.

* Simple spread:  short 1 unit of government duration per unit of mortgage duration.
* Beta-hedged:    short beta units, where beta is the sensitivity of mortgage yields to government
                  yields estimated on the previous 60 months only. Mortgage yields move about 0.6
                  for every 1.0 move in government yields, so the simple spread is not rate-neutral.

Monthly excess return, % of notional (D = spread duration, c = 3-month DKK money-market rate):

    carry_t   = m_t - beta_t * g_t - (1 - beta_t) * c_t
    r_{t+1}   = carry_t / 12 - D * (dm_{t+1} - beta_t * dg_{t+1})

With beta = 1 this reduces to the simple spread: (m - g)/12 - D * d(m - g).

Data
----
Statistics Denmark Statbank API (no key):
* MPK3 (Interest rates, by type), monthly to date: mortgage yield, 10-year government yield,
  3-month DKK interbank rate.
* DNRENTM, monthly 1987-2012: 30-year callable mortgage bonds and 10-year government bonds (robustness).
"""

from __future__ import annotations

import io
import json
import time
import urllib.request

import numpy as np
import pandas as pd
import statsmodels.api as sm

STATBANK_INFO = "https://api.statbank.dk/v1/tableinfo/{table}?lang=en&format=JSON"
STATBANK_DATA = "https://api.statbank.dk/v1/data/{table}/CSV?lang=en&valuePresentation=Code&{query}"

# Main data: MPK3
MAIN_TABLE, MAIN_VARIABLE = "MPK3", "TYPE"
MORTGAGE_TYPE = "5500701001"     # Unit mortgage bonds (redemption yield)
GOVERNMENT_TYPE = "5500701004"   # 10-year central government bond (redemption yield)
# Short (funding) rate, in order of preference; later series only fill dates the earlier ones miss:
# 3-month DKK interbank rate (to 2019), CIBOR 3m, Nationalbank certificate-of-deposit rate (2009-),
# Nationalbank discount rate (fills the years before 1992).
SHORT_RATE_TYPES = ["5500603001", "6059", "5500602021", "5500601001"]

# Robustness data: DNRENTM, 1987-2012
ROB_TABLE = "DNRENTM"
ROB_MORTGAGE, ROB_GOVERNMENT = "CRO30Y", "CSO10Y"   # 30-year callable mortgage, 10-year government

SPREAD_DURATION = 5.0      # assumed spread duration (years)
BETA_WINDOW = 60           # months used to estimate the hedge ratio
BETA_MIN_OBS = 36
ZSCORE_MIN_OBS = 36        # months of history before the timing signal is used
COST_BP = 1.0              # transaction cost per unit of position change, basis points

STRESS_EPISODES = {
    "ERM crisis": ("1992-09", "1993-08"),
    "1994 bond market rout": ("1994-02", "1994-11"),
    "Russia / LTCM": ("1998-08", "1998-10"),
    "Global financial crisis": ("2008-09", "2009-03"),
    "Euro debt crisis": ("2011-07", "2012-06"),
    "Krone peg defence": ("2015-01", "2015-03"),
    "COVID-19 shock": ("2020-02", "2020-04"),
    "2022 rate shock": ("2022-01", "2022-12"),
}


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 90) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def _retry(fn, retries: int = 3):
    last = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:          # network hiccups on the free API
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(str(last))


def table_info(table: str) -> dict:
    return _retry(lambda: json.loads(_http_get(STATBANK_INFO.format(table=table))))


def list_values(table: str, variable: str) -> pd.DataFrame:
    """All codes and labels of one variable of a Statbank table."""
    for var in table_info(table)["variables"]:
        if var["id"].upper() == variable.upper():
            return pd.DataFrame(var["values"])[["id", "text"]]
    raise KeyError(f"{variable} not found in {table}")


def _parse_time(t: pd.Series) -> pd.DatetimeIndex:
    t = t.astype(str)
    if t.str.contains("D").any():                                     # daily: 2015M01D15
        return pd.to_datetime(t.str.replace("M", "-").str.replace("D", "-"), format="%Y-%m-%d")
    return pd.to_datetime(t.str.replace("M", "-") + "-01", format="%Y-%m-%d")   # monthly: 2015M01


def fetch_statbank(table: str, **filters) -> pd.Series:
    """One series from Statbank. Variables not given in `filters` take their first value."""
    info = table_info(table)
    query = []
    for var in info["variables"]:
        vid = var["id"]
        if vid.lower() in ("tid", "time"):
            continue
        code = filters.get(vid, filters.get(vid.upper(), var["values"][0]["id"]))
        query.append(f"{vid}={code}")
    query.append("Tid=*")

    def go():
        raw = _http_get(STATBANK_DATA.format(table=table, query="&".join(query)))
        df = pd.read_csv(io.StringIO(raw), sep=";", dtype=str)
        val = pd.to_numeric(df["INDHOLD"].str.replace(",", "."), errors="coerce")
        return pd.Series(val.values, index=_parse_time(df["TID"])).dropna().sort_index()
    return _retry(go)


def to_monthly(s: pd.Series) -> pd.Series:
    """Month-end value, monthly PeriodIndex."""
    return s.groupby(s.index.to_period("M")).last()


def load_main() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mortgage, government and short-rate series from MPK3, plus a coverage table."""
    labels = list_values(MAIN_TABLE, MAIN_VARIABLE).set_index("id")["text"]
    get = lambda code: to_monthly(fetch_statbank(MAIN_TABLE, **{MAIN_VARIABLE: code}))
    mort, gov = get(MORTGAGE_TYPE), get(GOVERNMENT_TYPE)
    short, parts = None, [("Mortgage", MORTGAGE_TYPE, mort), ("Government", GOVERNMENT_TYPE, gov)]
    for code in SHORT_RATE_TYPES:
        try:
            s = get(code)
        except Exception:
            continue
        if s.empty:
            continue
        parts.append(("Short rate", code, s))
        short = s if short is None else short.combine_first(s)
    rows = [{"leg": name, "code": code, "label": labels.get(code, ""), "first": str(s.index[0]),
             "last": str(s.index[-1]), "obs": len(s)} for name, code, s in parts]
    return build_frame(mort, gov, short), pd.DataFrame(rows)


def load_robustness() -> pd.DataFrame:
    get = lambda code: to_monthly(fetch_statbank(ROB_TABLE, INSTRUMENT=code, LAND="DK", OPGOER="E"))
    return build_frame(get(ROB_MORTGAGE), get(ROB_GOVERNMENT), None)


# --------------------------------------------------------------------------
# 2. Spread, hedge ratio, returns, signal
# --------------------------------------------------------------------------

def build_frame(mort: pd.Series, gov: pd.Series, short: pd.Series | None) -> pd.DataFrame:
    df = pd.concat({"mortgage": mort, "government": gov}, axis=1).dropna()
    # forward-fill at most 3 months so that a discontinued series cannot freeze the funding rate
    df["short"] = short.reindex(df.index).ffill(limit=3) if short is not None else df["government"]
    df["spread"] = df["mortgage"] - df["government"]
    df["d_mort"] = df["mortgage"].diff()
    df["d_gov"] = df["government"].diff()
    df["d_spread"] = df["spread"].diff()
    return df


def rolling_beta(df: pd.DataFrame, window: int = BETA_WINDOW, min_obs: int = BETA_MIN_OBS) -> pd.Series:
    """Slope of monthly mortgage-yield changes on government-yield changes, data up to t only."""
    cov = df["d_mort"].rolling(window, min_obs).cov(df["d_gov"])
    var = df["d_gov"].rolling(window, min_obs).var()
    return (cov / var).rename("beta")


def strategy_returns(df: pd.DataFrame, beta: pd.Series | float, duration: float = SPREAD_DURATION) -> pd.DataFrame:
    """
    Carry known at end of month t and the return earned over month t+1 by a position opened at t.
    beta = 1 gives the simple spread.
    """
    b = beta if isinstance(beta, pd.Series) else pd.Series(float(beta), index=df.index)
    carry = df["mortgage"] - b * df["government"] - (1 - b) * df["short"]
    price = -duration * (df["d_mort"] - b.shift(1) * df["d_gov"])
    ret = carry.shift(1) / 12.0 + price
    return pd.DataFrame({"carry": carry, "return": ret})


def expanding_zscore(x: pd.Series, min_obs: int = ZSCORE_MIN_OBS) -> pd.Series:
    """Z-score using only data available at each date (no look-ahead)."""
    return (x - x.expanding(min_obs).mean()) / x.expanding(min_obs).std()


def timed_position(carry: pd.Series) -> pd.DataFrame:
    """Size = 1 + z-score of the carry, bounded in [0, 2]: larger when mortgage bonds are cheap."""
    z = expanding_zscore(carry.dropna())
    return pd.DataFrame({"zscore": z, "position": (1.0 + z).clip(0.0, 2.0)})


def apply_position(ret: pd.Series, pos: pd.Series, cost_bp: float = COST_BP) -> pd.Series:
    """Position decided at t earns the return of t+1, net of turnover costs."""
    pos = pos.reindex(ret.index)
    turnover = pos.diff().abs().fillna(0.0)
    return pos.shift(1) * ret - turnover.shift(1).fillna(0.0) * cost_bp / 100.0


def run_strategies(df: pd.DataFrame, duration: float = SPREAD_DURATION, window: int = BETA_WINDOW):
    """Three strategies on a common sample: simple static, beta-hedged static, beta-hedged timed."""
    beta = rolling_beta(df, window)
    simple = strategy_returns(df, 1.0, duration)
    hedged = strategy_returns(df, beta, duration)
    sig = timed_position(hedged["carry"])
    out = pd.DataFrame({
        "Simple spread": simple["return"],
        "Beta-hedged": hedged["return"],
        "Beta-hedged, timed": apply_position(hedged["return"], sig["position"]),
    })
    start = sig["position"].first_valid_index()
    out = out.loc[out.index > start].dropna()
    return out, beta, hedged, sig


def scale_to_vol(r: pd.Series, target: float = 5.0) -> pd.Series:
    """Rescale to a common annual volatility, for chart comparison only (ex post)."""
    return r * target / (r.std() * np.sqrt(12))


# --------------------------------------------------------------------------
# 3. Statistics
# --------------------------------------------------------------------------

def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r / 100).cumprod()
    return float((wealth / wealth.cummax() - 1).min() * 100)


def perf_stats(r: pd.Series) -> pd.Series:
    ann_ret, ann_vol = r.mean() * 12, r.std() * np.sqrt(12)
    return pd.Series({
        "Ann. return (%)": ann_ret,
        "Ann. volatility (%)": ann_vol,
        "Sharpe ratio": ann_ret / ann_vol,
        "Skewness": r.skew(),
        "Max drawdown (%)": max_drawdown(r),
        "Hit rate (%)": (r > 0).mean() * 100,
        "Worst month (%)": r.min(),
        "Corr. with d(10y yield)": np.nan,
    })


def stats_table(rets: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    t = rets.apply(perf_stats)
    t.loc["Corr. with d(10y yield)"] = rets.corrwith(df["d_gov"].reindex(rets.index))
    return t


def rate_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """d_mortgage = a + beta * d_government, full sample, Newey-West errors."""
    data = df[["d_mort", "d_gov"]].dropna()
    res = sm.OLS(data["d_mort"], sm.add_constant(data["d_gov"])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return pd.DataFrame({"coef": res.params, "t-stat (NW)": res.tvalues}).rename(index={"d_gov": "beta"})


def convexity_regression(df: pd.DataFrame, beta: pd.Series | float = 1.0) -> pd.DataFrame:
    """
    d_hedged_spread = a + b * d_gov + c * |d_gov|, where d_hedged_spread = d_mort - beta_{t-1} * d_gov.
    Callable bonds are short an option: large rate moves in either direction should widen the hedged
    spread, which shows up as c > 0 (negative convexity).
    """
    b = beta.shift(1) if isinstance(beta, pd.Series) else beta
    y = (df["d_mort"] - b * df["d_gov"]).rename("y")
    data = pd.concat([y, df["d_gov"]], axis=1).dropna()
    X = sm.add_constant(pd.DataFrame({"d_gov": data["d_gov"], "|d_gov|": data["d_gov"].abs()}))
    res = sm.OLS(data["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return pd.DataFrame({"coef": res.params, "t-stat (NW)": res.tvalues})


def mean_reversion(x: pd.Series, horizons=(1, 3, 6, 12)) -> pd.DataFrame:
    """Change over the next h months regressed on today's deviation from the sample mean (diagnostic)."""
    x = x.dropna()
    dev = x - x.mean()
    rows = {}
    for h in horizons:
        data = pd.concat([x.shift(-h) - x, dev], axis=1).dropna()
        res = sm.OLS(data.iloc[:, 0], sm.add_constant(data.iloc[:, 1])).fit(
            cov_type="HAC", cov_kwds={"maxlags": h})
        rows[f"{h}m"] = {"slope": res.params.iloc[1], "t-stat (NW)": res.tvalues.iloc[1], "R2": res.rsquared}
    return pd.DataFrame(rows).T


def half_life(x: pd.Series) -> float:
    """Half-life in months from an AR(1) on the level."""
    data = pd.concat([x, x.shift(1)], axis=1).dropna()
    phi = sm.OLS(data.iloc[:, 0], sm.add_constant(data.iloc[:, 1])).fit().params.iloc[1]
    return float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.nan


def stress_table(rets: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, (a, b) in STRESS_EPISODES.items():
        a, b = pd.Period(a, "M"), pd.Period(b, "M")
        win = rets.loc[(rets.index >= a) & (rets.index <= b)]
        if win.empty or b > df.index[-1]:
            continue
        row = {c: ((1 + win[c] / 100).prod() - 1) * 100 for c in rets.columns}
        before = df.loc[df.index < a]
        row["d(10y yield) bp"] = (df.loc[b, "government"] - before["government"].iloc[-1]) * 100
        row["d(spread) bp"] = (df.loc[b, "spread"] - before["spread"].iloc[-1]) * 100
        rows[name] = row
    return pd.DataFrame(rows).T
