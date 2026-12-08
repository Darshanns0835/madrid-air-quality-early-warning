"""ONLY for checking that the code runs when you have no internet / no real weather yet.
Creates a FAKE weather_madrid_daily.csv. Never use its results in your paper."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("weather_madrid_daily.csv")
air = pd.read_csv(Path(__file__).resolve().parent.parent / "data/raw/air_quality_historical.csv",
                  parse_dates=["date"])
rng = np.random.default_rng(0)
d = air["date"]; n = len(d); doy = d.dt.dayofyear.values
temp = 15 - 9 * np.cos(2 * np.pi * (doy - 15) / 365.25) + rng.normal(0, 3, n)
wind = np.clip(3 + rng.normal(0, 1.2, n) - 0.5 * (air["pm2_5"].values > 15), 0.3, None)  # fake link
ang = rng.uniform(0, 2 * np.pi, n)
w = pd.DataFrame({"date": d, "temp_mean": temp, "temp_max": temp + 5, "temp_min": temp - 5,
    "humidity_mean": np.clip(60 + rng.normal(0, 15, n), 10, 100), "pressure_mean": 940 + rng.normal(0, 5, n),
    "precip_sum": np.clip(rng.exponential(0.8, n) - 0.6, 0, None), "wind_speed_mean": wind,
    "wind_speed_max": wind * 2, "wind_u_mean": -wind * np.sin(ang), "wind_v_mean": -wind * np.cos(ang),
    "radiation_sum": np.clip(5000 + 4000 * np.cos(2 * np.pi * (doy - 172) / 365.25), 0, None),
    "cloud_mean": np.clip(rng.normal(40, 25, n), 0, 100)})
w.to_csv(out, index=False); print("wrote FAKE weather to", out)
