"""Shared helpers for the v5 improvement experiments. The existing v4 pipeline is imported, never modified.

Leakage-safety rules used here
  * every extended feature uses only data at or before time t (calendar of the target hour is allowed);
  * the training set is PURGED: rows whose target time reaches into the validation period are removed;
  * imputation fallbacks and station priors use TRAINING-period statistics only;
  * forecast-weather features ("fc_*") are the weather MEASURED at t+h, i.e. an ORACLE forecast - they are
    not available at prediction time and must be reported as an upper bound.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as cfg  # noqa: E402

_spec = importlib.util.spec_from_file_location("v4", HERE / "stage2_station_pipeline_v4.py")
v4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v4)

TRAIN_END = pd.Timestamp("2019-04-30 23:00")
VAL_START = pd.Timestamp("2019-05-01")


def load_all_v5():
    """Like v4.load_all, but the last-resort fill uses the TRAINING-period median (not all years)."""
    parts, no_tr = [], {}
    for y in v4.FILES:
        d, nt = v4.load_panel(y)
        parts.append(d)
        no_tr[y] = nt
    P = pd.concat(parts, ignore_index=True).sort_values(["year", "station", "ts"]).reset_index(drop=True)
    train_rows = (P.year == 2019) & (P.ts <= TRAIN_END)
    for c in v4.WEATHER + v4.TRAFFIC:
        P[c] = P[c].fillna(P.groupby(["year", "ts"])[c].transform("median")).fillna(P.loc[train_rows, c].median())
    return P, no_tr


def split_v5(meta, h, purge=True):
    """Chronological masks. With purge=True the training rows whose TARGET time is >= validation start are dropped."""
    cut = TRAIN_END - (pd.Timedelta(hours=h) if purge else pd.Timedelta(0))
    tr = (meta.year == 2019) & (meta.ts <= cut)
    va = (meta.year == 2019) & (meta.ts >= VAL_START)
    te = meta.year == 2022
    return tr.values, va.values, te.values


def ext_features(P, h, fs):
    """Extra inputs, all computed from data available at time t. Index = P.index (NaN allowed; trees handle NaN)."""
    P = P.copy()
    key = ["year", "station"]
    P["NO2f"] = P.groupby(key)["NO2"].transform(lambda s: s.ffill(limit=3))
    g = P.groupby(key)
    F = {}
    for l in (4, 5, 8, 9, 10, 18, 36, 48, 72):
        F[f"x_NO2_lag{l}"] = g["NO2f"].shift(l)
    sh = 24 - h if h < 24 else 0                      # shift that reaches the target hour of the previous day
    days = pd.concat([g["NO2f"].shift(sh + 24 * k) for k in range(7)], axis=1)   # same target hour, previous 1..7 days
    F["x_samehour_mean7d"] = days.mean(axis=1)
    F["x_samehour_std7d"] = days.std(axis=1)
    F["x_samehour_max7d"] = days.max(axis=1)
    F["x_samehour_lastweek"] = days.iloc[:, 6]
    for w in (3, 6, 24):
        F[f"x_NO2_max{w}"] = g["NO2f"].transform(lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).max())
    for w in (6, 24):
        F[f"x_NO2_min{w}"] = g["NO2f"].transform(lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).min())
        F[f"x_NO2_std{w}"] = g["NO2f"].transform(lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).std())
    F["x_NO2_diff1"] = P["NO2f"] - g["NO2f"].shift(1)
    F["x_NO2_diff3"] = P["NO2f"] - g["NO2f"].shift(3)
    F["x_NO2_minus_roll24"] = P["NO2f"] - g["NO2f"].transform(lambda s: s.rolling(24, min_periods=12).mean())
    # smoothed city context (past only)
    city = P.groupby(["year", "ts"])["NO2f"].mean()
    cs = city.groupby(level=0).transform(lambda s: s.rolling(6, min_periods=3).mean())
    cd = city.groupby(level=0).transform(lambda s: s.rolling(24, min_periods=12).mean())
    mi = pd.MultiIndex.from_frame(P[["year", "ts"]])
    F["x_city_roll6"] = cs.reindex(mi).values
    F["x_city_roll24"] = cd.reindex(mi).values
    # station prior from TRAINING rows only
    tr_rows = (P.year == 2019) & (P.ts <= TRAIN_END)
    st = P[tr_rows].groupby("station")["NO2"].agg(["mean", lambda s: s.quantile(0.9)])
    st.columns = ["m", "p"]
    F["x_station_mean_train"] = P["station"].map(st["m"]).values
    F["x_station_p90_train"] = P["station"].map(st["p"]).values
    # temporal / seasonal features of the target hour
    tgt = P["ts"] + pd.Timedelta(hours=h)
    hr = tgt.dt.hour.values
    F["x_hour2_sin"] = np.sin(4 * np.pi * hr / 24)
    F["x_hour2_cos"] = np.cos(4 * np.pi * hr / 24)
    F["x_rush_am"] = ((hr >= 7) & (hr <= 9)).astype(int)
    F["x_rush_pm"] = ((hr >= 19) & (hr <= 22)).astype(int)
    F["x_dow_sin"] = np.sin(2 * np.pi * tgt.dt.dayofweek.values / 7)
    F["x_dow_cos"] = np.cos(2 * np.pi * tgt.dt.dayofweek.values / 7)
    # weather tendencies (observed up to t) and, for the oracle group, forecast minus now
    if fs in v4.HAS_WX:
        for c in ("windSpeed", "Pressure", "Temp"):
            F[f"x_wx_{c}_d3"] = P[c] - g[c].shift(3)
        F["x_wx_Pressure_d6"] = P["Pressure"] - g["Pressure"].shift(6)
    if fs == "weather_fcst":
        for c in ("windSpeed", "Pressure", "Temp"):
            F[f"x_fc_{c}_delta"] = g[c].shift(-h) - P[c]
    return pd.DataFrame(F, index=P.index)


def build_base_and_ext(P, h, fs):
    """Base features exactly as in v4 (same rows!) plus the extended block. Returns Xb, Xe, y, meta."""
    Xb, y, meta = v4.build(P, h, fs)
    Xe = ext_features(P, h, fs).loc[Xb.index]
    return Xb, Xe, y, meta


def day_bootstrap(preds, y, days, B=2000, seed=cfg.SEED):
    """Day-block bootstrap (resample whole days) for RMSE, MAE, R2. preds: dict name -> prediction array.
    Same resamples for every model, so differences between models are paired."""
    y = np.asarray(y, dtype=float)
    d = pd.factorize(np.asarray(days))[0]
    nd = d.max() + 1
    cnt = np.bincount(d, minlength=nd).astype(float)
    sst = np.bincount(d, weights=(y - y.mean()) ** 2, minlength=nd)
    idx = np.random.default_rng(seed).integers(0, nd, size=(B, nd))
    out = {}
    for name, p in preds.items():
        e = np.asarray(p, dtype=float) - y
        sse = np.bincount(d, weights=e ** 2, minlength=nd)
        sae = np.bincount(d, weights=np.abs(e), minlength=nd)
        n = cnt[idx].sum(1)
        out[name] = {"RMSE": np.sqrt(sse[idx].sum(1) / n), "MAE": sae[idx].sum(1) / n,
                     "R2": 1 - sse[idx].sum(1) / sst[idx].sum(1)}
    return out


def ci(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))

