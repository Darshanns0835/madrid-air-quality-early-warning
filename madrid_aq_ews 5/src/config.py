"""Central settings. Change values here, not inside the other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"

AIR_FILE = DATA_RAW / "air_quality_historical.csv"
WEATHER_FILE = DATA_RAW / "weather_madrid_daily.csv"

SEED = 42

# ---- prediction task ----
TARGET = "pm2_5"            # pollutant to forecast (try "nitrogen_dioxide" too)
HORIZON = 1                 # days ahead (1, 2 or 3)
ALERT_THRESHOLD = 15.0      # ug/m3, WHO 2021 24-hour PM2.5 guideline -> "exceedance day"
                            # (for NO2 use 25.0, the WHO 2021 24-hour guideline)

# ---- chronological split (never random for time series) ----
TRAIN_END = "2022-12-31"    # train: 2013 - 2022
VAL_END = "2023-12-31"      # validation: 2023 ; test: 2024 onwards

# ---- features ----
# CO, SO2 and dust are left out on purpose: they are missing for 2013-2015/2017.
# AQI columns are left out on purpose: they are computed from the pollutants (leakage).
POLLUTANTS = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone"]
LAGS = [0, 1, 2, 3, 7]
ROLL = [3, 7, 14, 30]
WEATHER_COLS = [
    "temp_mean", "temp_max", "temp_min", "humidity_mean", "pressure_mean",
    "precip_sum", "wind_speed_mean", "wind_speed_max", "wind_u_mean",
    "wind_v_mean", "radiation_sum", "cloud_mean",
]
# Spain state of alarm (COVID-19). Verify dates before publishing.
LOCKDOWN = ("2020-03-14", "2020-06-21")

# ---- LSTM ----
SEQ_LEN = 14                # days of history fed to the LSTM
