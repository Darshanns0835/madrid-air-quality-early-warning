"""
v6 LEAK-FREE feature pipeline. Reuses the v4 builder for the base features and adds past-only feature blocks.

What is (and is not) allowed as an input at prediction time t for a forecast of NO2 at t+h
  ALLOWED : NO2 / weather / traffic values at times <= t (lags, rolling windows, same-hour values of past days),
            city-wide aggregates at time <= t, calendar information of the TARGET hour (hour, weekday, holiday: known in
            advance), station statistics fitted on TRAINING rows only.
  FORBIDDEN: any weather/traffic/NO2 value measured after t. The old 'weather_fcst' group (fc_* and x_fc_* columns)
            was the weather MEASURED at t+h (g[c].shift(-h)) and is therefore removed. No archived weather FORECASTS
            exist in this project, so none are used or simulated.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as cfg  # noqa: E402,F401
from v5_common import v4  # noqa: E402

FORBIDDEN_PREFIXES = ("fc_", "x_fc_")
LEAKFREE_SETS = ("no_exog", "weather", "traffic", "weather_traffic")
IMPUTE_UNTIL = pd.Timestamp("2019-02-28 23:00")     # last-resort fill constants come from Jan-Feb 2019 only
HOT = 80.0


def load_pool(years, stations=None):
    """Load only the requested years. Dev stages call load_pool([2019]) so the 2022 file is never read."""
    parts = []
    for y in years:
        d, _ = v4.load_panel(y)
        parts.append(d)
    P = pd.concat(parts, ignore_index=True).sort_values(["year", "station", "ts"]).reset_index(drop=True)
    ref = (P.year == 2019) & (P.ts <= IMPUTE_UNTIL)
    for c in v4.WEATHER + v4.TRAFFIC:
        P[c] = P[c].fillna(P.groupby(["year", "ts"])[c].transform("median")).fillna(P.loc[ref, c].median())
    if stations is not None:
        P = P[P.station < stations].reset_index(drop=True)
    return P


def assert_leak_free(X):
    bad = [c for c in X.columns if c.startswith(FORBIDDEN_PREFIXES)]
    if bad:
        raise ValueError(f"future-looking columns present: {bad}")


def get_xy(P, h, fs="weather_traffic"):
    """Base features exactly as in v4 (identical rows for every variant), restricted to leak-free groups."""
    if fs not in LEAKFREE_SETS:
        raise ValueError(f"input group '{fs}' is not leak-free (allowed: {LEAKFREE_SETS})")
    Xb, y, meta = v4.build(P, h, fs)
    assert_leak_free(Xb)
    return Xb, y, meta


def _roll(g, col, w, fn):
    return g[col].transform(lambda s: getattr(s.rolling(w, min_periods=max(2, w // 2)), fn)())


def block_features(P, h):
    """All extension blocks, computed once. Every column uses data at or before time t (calendar: target hour)."""
    P = P.copy()
    key = ["year", "station"]
    P["NO2f"] = P.groupby(key)["NO2"].transform(lambda s: s.ffill(limit=3))
    g = P.groupby(key)
    sh = 24 - h if h < 24 else 0                     # shift that reaches the TARGET hour of the previous day
    F, B = {}, {}

    def add(block, name, s):
        F[name] = s
        B.setdefault(block, []).append(name)

    # ---- history of NO2 (past only)
    for l in (4, 5, 8, 9, 10, 18, 36, 48, 72):
        add("hist_ext", f"x_NO2_lag{l}", g["NO2f"].shift(l))
    for w in (12, 48):
        add("hist_ext", f"x_NO2_roll{w}", _roll(g, "NO2f", w, "mean"))
    for w in (6, 12, 24, 48):
        add("hist_ext", f"x_NO2_std{w}", _roll(g, "NO2f", w, "std"))
    for w in (3, 6, 24):
        add("hist_ext", f"x_NO2_max{w}", _roll(g, "NO2f", w, "max"))
    for w in (6, 24):
        add("hist_ext", f"x_NO2_min{w}", _roll(g, "NO2f", w, "min"))
    days = pd.concat([g["NO2f"].shift(sh + 24 * k) for k in range(7)], axis=1)      # same target hour, previous 1..7 days
    add("hist_ext", "x_samehour_mean7d", days.mean(axis=1))
    add("hist_ext", "x_samehour_std7d", days.std(axis=1))
    add("hist_ext", "x_samehour_max7d", days.max(axis=1))
    add("hist_ext", "x_samehour_min7d", days.min(axis=1))
    add("hist_ext", "x_samehour_lastweek", days.iloc[:, 6])
    win = pd.concat([g["NO2f"].shift(sh + k) for k in range(6)], axis=1)            # 6 h ending at the target hour yesterday
    add("hist_ext", "x_yday_win6_mean", win.mean(axis=1))
    add("hist_ext", "x_yday_win6_max", win.max(axis=1))
    add("hist_ext", "x_NO2_diff1", P["NO2f"] - g["NO2f"].shift(1))
    add("hist_ext", "x_NO2_diff3", P["NO2f"] - g["NO2f"].shift(3))
    add("hist_ext", "x_NO2_minus_roll24", P["NO2f"] - _roll(g, "NO2f", 24, "mean"))
    city = P.groupby(["year", "ts"])["NO2f"].mean()
    mi = pd.MultiIndex.from_frame(P[["year", "ts"]])
    add("hist_ext", "x_city_roll6", city.groupby(level=0).transform(lambda s: s.rolling(6, min_periods=3).mean()).reindex(mi).values)
    add("hist_ext", "x_city_roll24", city.groupby(level=0).transform(lambda s: s.rolling(24, min_periods=12).mean()).reindex(mi).values)

    # ---- observed weather at t (direction, dew point)
    rad = np.deg2rad(P["windDir"])
    add("wx_obs", "x_wdir_sin", np.sin(rad))
    add("wx_obs", "x_wdir_cos", np.cos(rad))
    rh = P["Humidity"].clip(1, 100)
    gam = np.log(rh / 100.0) + 17.625 * P["Temp"] / (243.04 + P["Temp"])
    dew = 243.04 * gam / (17.625 - gam)
    add("wx_obs", "x_dewpoint", dew)
    add("wx_obs", "x_temp_dew_spread", P["Temp"] - dew)

    # ---- weather history (past only)
    for w in (3, 6, 24):
        add("wx_hist", f"x_wind_roll{w}", _roll(g, "windSpeed", w, "mean"))
    for w in (6, 24):
        add("wx_hist", f"x_temp_roll{w}", _roll(g, "Temp", w, "mean"))
    add("wx_hist", "x_temp_range24", _roll(g, "Temp", 24, "max") - _roll(g, "Temp", 24, "min"))
    for k in (3, 6, 12, 24):
        add("wx_hist", f"x_pres_d{k}", P["Pressure"] - g["Pressure"].shift(k))
    add("wx_hist", "x_hum_d6", P["Humidity"] - g["Humidity"].shift(6))
    P["calm"] = (P["windSpeed"] < 1.0).astype(float)
    g = P.groupby(key)
    add("wx_hist", "x_calm_hours24", g["calm"].transform(lambda s: s.rolling(24, min_periods=12).sum()))

    # ---- weather interactions (observed values only)
    stag = 1.0 / (P["windSpeed"] + 0.5)
    tgt_hour = (P["ts"] + pd.Timedelta(hours=h)).dt.hour.values
    rush = (((tgt_hour >= 7) & (tgt_hour <= 9)) | ((tgt_hour >= 19) & (tgt_hour <= 22))).astype(float)
    add("wx_inter", "x_stagnation", stag)
    add("wx_inter", "x_cold_calm", (15.0 - P["Temp"]).clip(lower=0) * stag)
    add("wx_inter", "x_pres_anom", P["Pressure"] - _roll(g, "Pressure", 168, "mean"))
    add("wx_inter", "x_stag_x_NO2", stag * P["NO2f"])
    add("wx_inter", "x_wind_x_NO2", P["windSpeed"] * P["NO2f"])
    add("wx_inter", "x_wind_x_rush", P["windSpeed"] * rush)

    # ---- traffic extension (past only)
    add("traffic_ext", "x_tr_roll3", _roll(g, "intensidad", 3, "mean"))
    add("traffic_ext", "x_tr_roll24", _roll(g, "intensidad", 24, "mean"))
    add("traffic_ext", "x_tr_yday_samehour", g["intensidad"].shift(sh))
    add("traffic_ext", "x_tr_diff1", P["intensidad"] - g["intensidad"].shift(1))
    tcity = P.groupby(["year", "ts"])["intensidad"].mean()
    add("traffic_ext", "x_tr_city_roll3", tcity.groupby(level=0).transform(lambda s: s.rolling(3, min_periods=2).mean()).reindex(mi).values)
    D = pd.DataFrame(F, index=P.index)
    assert_leak_free(D)
    return D, B


def station_prior(Xbase, meta, train_mask):
    """Station statistics fitted on the TRAINING rows only (NO2 at time t of those rows), mapped to all rows."""
    tr = pd.DataFrame({"s": meta.station.values[train_mask], "v": Xbase["NO2_lag0"].values[train_mask]})
    st = tr.groupby("s")["v"].agg(x_st_mean="mean", x_st_std="std", x_st_p90=lambda s: s.quantile(0.9),
                                  x_st_hot80=lambda s: (s > HOT).mean())
    out = st.reindex(meta.station.values)
    out.index = Xbase.index
    return out

