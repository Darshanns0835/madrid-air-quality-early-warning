"""Feature engineering. Every feature is something known at forecast time (end of day t)
when predicting the pollutant on day t+HORIZON, so there is no leakage.

feature_set:
  pollutant    : pollutant lags/rolling means + calendar of the target day
  weather_obs  : + observed weather up to day t
  weather_fcst : + weather of the TARGET day t+h (stands in for a weather forecast;
                 this assumes a perfect forecast -> state it as a limitation in the paper)
"""
import numpy as np
import pandas as pd
import config as cfg

FEATURE_SETS = ["pollutant", "weather_obs", "weather_fcst"]


def holiday_flag(dates):
    """1 on Spanish/Madrid public holidays. Uses the `holidays` package if installed."""
    try:
        import holidays
        h = holidays.Spain(subdiv="MD", years=range(dates.min().year, dates.max().year + 1))
        return pd.Series([d.date() in h for d in dates], index=dates).astype(int)
    except Exception:
        fixed = {(1, 1), (1, 6), (5, 1), (5, 2), (5, 15), (8, 15), (10, 12),
                 (11, 1), (12, 6), (12, 8), (12, 25)}
        return pd.Series([(d.month, d.day) in fixed for d in dates], index=dates).astype(int)


def build_features(df, horizon=cfg.HORIZON, feature_set="pollutant", target=cfg.TARGET):
    pol = [c for c in cfg.POLLUTANTS if c in df.columns]
    wx = [c for c in cfg.WEATHER_COLS if c in df.columns]
    F = {}
    for c in pol:
        for l in cfg.LAGS:
            F[f"{c}_lag{l}"] = df[c].shift(l)
        for w in cfg.ROLL:
            F[f"{c}_roll{w}"] = df[c].rolling(w).mean()

    # calendar of the TARGET day (known in advance)
    tgt = df.index + pd.Timedelta(days=horizon)
    F["cal_dow"] = tgt.dayofweek.values
    F["cal_weekend"] = (tgt.dayofweek.values >= 5).astype(int)
    doy = tgt.dayofyear.values
    F["cal_sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    F["cal_cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    F["cal_holiday"] = holiday_flag(tgt).values
    F["cal_lockdown"] = ((tgt >= pd.Timestamp(cfg.LOCKDOWN[0])) &
                         (tgt <= pd.Timestamp(cfg.LOCKDOWN[1]))).astype(int)

    if feature_set in ("weather_obs", "weather_fcst"):
        if not wx:
            raise ValueError("No weather columns in the data; run download_weather.py first.")
        for c in wx:
            F[f"wx_{c}"] = df[c]
        for c in ("precip_sum", "wind_speed_mean", "temp_mean"):
            if c in wx:
                F[f"wx_{c}_roll3"] = df[c].rolling(3).mean()
    if feature_set == "weather_fcst":
        for c in wx:
            F[f"fc_{c}"] = df[c].shift(-horizon)

    X = pd.DataFrame(F, index=df.index)
    y = df[target].shift(-horizon).rename("y")
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X[ok], y[ok]
    static_cols = [c for c in X.columns if c.startswith(("cal_", "fc_"))]
    return X, y, static_cols


def sequence_columns(df, feature_set):
    cols = [c for c in cfg.POLLUTANTS if c in df.columns]
    if feature_set in ("weather_obs", "weather_fcst"):
        cols += [c for c in cfg.WEATHER_COLS if c in df.columns]
    return cols


def chrono_split(index):
    """Boolean masks for train / validation / test (chronological)."""
    tr = index <= pd.Timestamp(cfg.TRAIN_END)
    va = (index > pd.Timestamp(cfg.TRAIN_END)) & (index <= pd.Timestamp(cfg.VAL_END))
    te = index > pd.Timestamp(cfg.VAL_END)
    return tr, va, te
