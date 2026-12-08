"""
download_weather.py  --  Madrid weather for the air-quality early-warning project

Source : Open-Meteo Historical Weather API (ERA5 reanalysis), free, no API key.
Output : weather_madrid_hourly.csv  (hourly, kept for the later station/hourly stage)
         weather_madrid_daily.csv   (daily aggregates, joins with your Kaggle dataset)

Run once on your own machine / Google Colab (needs internet):
    pip install requests pandas
    python download_weather.py
Then upload weather_madrid_daily.csv (and the hourly file) back to the chat.
"""
import time
import numpy as np
import pandas as pd
import requests

LAT, LON = 40.4165, -3.70256          # Madrid (same as city_info.csv)
START, END = "2013-01-01", "2026-02-18"  # same range as the Kaggle dataset
URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
    "cloud_cover",
]


def fetch_year_chunk(start, end, retries=4):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY),
        "timezone": "Europe/Madrid",
        "wind_speed_unit": "ms",
    }
    for attempt in range(retries):
        r = requests.get(URL, params=params, timeout=60)
        if r.status_code == 200:
            h = r.json()["hourly"]
            return pd.DataFrame(h)
        print(f"  HTTP {r.status_code} for {start}..{end}, retry {attempt + 1}/{retries}")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {start}..{end}: {r.text[:200]}")


def main():
    years = range(pd.Timestamp(START).year, pd.Timestamp(END).year + 1)
    parts = []
    for y in years:
        s = max(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(START)).strftime("%Y-%m-%d")
        e = min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp(END)).strftime("%Y-%m-%d")
        print(f"Downloading {s} .. {e}")
        parts.append(fetch_year_chunk(s, e))
        time.sleep(1)  # be polite to the free API

    hourly = pd.concat(parts, ignore_index=True)
    hourly["time"] = pd.to_datetime(hourly["time"])
    hourly = hourly.drop_duplicates("time").sort_values("time")
    hourly.to_csv("weather_madrid_hourly.csv", index=False)
    print("Hourly rows:", len(hourly))

    # ---- daily aggregation ----
    d = hourly.set_index("time")
    # wind direction must be averaged as a vector, not as a plain number (359 deg and 1 deg are neighbours)
    rad = np.deg2rad(d["wind_direction_10m"])
    d["wind_u"] = -d["wind_speed_10m"] * np.sin(rad)
    d["wind_v"] = -d["wind_speed_10m"] * np.cos(rad)

    daily = pd.DataFrame({
        "temp_mean": d["temperature_2m"].resample("D").mean(),
        "temp_max": d["temperature_2m"].resample("D").max(),
        "temp_min": d["temperature_2m"].resample("D").min(),
        "humidity_mean": d["relative_humidity_2m"].resample("D").mean(),
        "pressure_mean": d["surface_pressure"].resample("D").mean(),
        "precip_sum": d["precipitation"].resample("D").sum(),
        "wind_speed_mean": d["wind_speed_10m"].resample("D").mean(),
        "wind_speed_max": d["wind_speed_10m"].resample("D").max(),
        "wind_u_mean": d["wind_u"].resample("D").mean(),
        "wind_v_mean": d["wind_v"].resample("D").mean(),
        "radiation_sum": d["shortwave_radiation"].resample("D").sum(),
        "cloud_mean": d["cloud_cover"].resample("D").mean(),
    })
    daily.index.name = "date"
    daily.reset_index().to_csv("weather_madrid_daily.csv", index=False)
    print("Daily rows:", len(daily))
    print(daily.describe().T[["count", "mean", "min", "max"]])
    print("Done. Upload weather_madrid_daily.csv and weather_madrid_hourly.csv.")


if __name__ == "__main__":
    main()
