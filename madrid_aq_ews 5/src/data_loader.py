"""Load the Kaggle air-quality file and the weather file, and merge them on the date."""
from pathlib import Path
import pandas as pd
import config as cfg

DROP_EMPTY = ["aerosol_optical_depth", "uv_index"]   # 100% empty in the Kaggle file


def load_air(path=cfg.AIR_FILE):
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    df = df.drop(columns=[c for c in DROP_EMPTY if c in df.columns])
    return df.asfreq("D")            # guarantees one row per day


def load_weather(path=cfg.WEATHER_FILE):
    path = Path(path)
    if not path.exists():
        print(f"[warn] {path.name} not found -> running pollutant-only experiments. "
              f"Run src/download_weather.py first to enable the weather experiments.")
        return None
    w = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index().asfreq("D")
    return w.interpolate(limit=3)    # fill tiny gaps only


def merge(air, wx):
    if wx is None:
        return air
    df = air.join(wx, how="left")
    missing = int(df[[c for c in cfg.WEATHER_COLS if c in df.columns]].isna().any(axis=1).sum())
    print(f"[info] merged air + weather: {len(df)} days, {missing} days with missing weather")
    return df
