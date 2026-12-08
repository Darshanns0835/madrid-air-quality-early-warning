"""
Stage 2 (spatial hotspots) -- TEMPLATE for the Madrid open-data station files.

!!  I could not download the real station files, so this module is written against the
!!  documented layout of datos.madrid.es "Calidad del aire. Datos horarios desde 2001"
!!  and tested ONLY on synthetic data. Check it against your real files and adjust
!!  the column names in the CONFIG block below if they differ.

Expected hourly file (one row per station x pollutant x day, wide hours):
    ESTACION; MAGNITUD; ANO; MES; DIA; H01; V01; H02; V02; ... H24; V24
    MAGNITUD codes used here: 8 = NO2, 9 = PM2.5, 10 = PM10, 14 = O3
    V = validity flag ('V' = valid)
Station coordinates: a small CSV you prepare with columns  station, lat, lon
    (take them from the portal's "Calidad del aire: Estaciones de control" file).

Usage:
    python src/stage2_hotspots.py --hourly data/raw/stations/*.csv --coords data/raw/station_coords.csv \
                                  --magnitude 9 --threshold 15

What it produces (outputs/stage2/):
    station_daily.csv         daily mean per station
    station_summary.csv       mean, p95, exceedance rate per station + KMeans cluster (profile groups)
    hotspot_days.csv          for each day: stations above threshold + DBSCAN spatial clusters
    hotspot_map.png           map of stations sized by exceedance rate
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

# ---------------- CONFIG: adapt if your files use other names ----------------
COL_STATION, COL_MAG = "ESTACION", "MAGNITUD"
COL_Y, COL_M, COL_D = "ANO", "MES", "DIA"
HOUR_COLS = [f"H{h:02d}" for h in range(1, 25)]
VALID_COLS = [f"V{h:02d}" for h in range(1, 25)]
# ------------------------------------------------------------------------------


def load_hourly_wide(files, magnitude):
    """Read wide hourly files -> daily mean per station for one pollutant (valid hours only)."""
    parts = []
    for f in files:
        d = pd.read_csv(f, sep=None, engine="python")
        d.columns = [c.strip().upper() for c in d.columns]
        d = d[d[COL_MAG] == magnitude]
        if d.empty:
            continue
        H = d[HOUR_COLS].apply(pd.to_numeric, errors="coerce")
        V = d[VALID_COLS].apply(lambda s: s.astype(str).str.strip().eq("V"))
        H = H.where(V.values)                       # keep validated hours only
        daily = pd.DataFrame({
            "station": d[COL_STATION].values,
            "date": pd.to_datetime(dict(year=d[COL_Y], month=d[COL_M], day=d[COL_D])).values,
            "value": H.mean(axis=1, skipna=True).values,
            "valid_hours": H.notna().sum(axis=1).values})
        parts.append(daily[daily.valid_hours >= 18])  # require >=18 valid hours for a daily mean
    if not parts:
        raise ValueError("No rows found for that MAGNITUD code - check the code and file format.")
    return pd.concat(parts).drop(columns="valid_hours").sort_values(["station", "date"])


def station_summary(daily, coords, thr, k=3):
    g = daily.groupby("station")["value"]
    s = pd.DataFrame({"mean": g.mean(), "p95": g.quantile(0.95),
                      "exceed_rate": g.apply(lambda v: (v > thr).mean()),
                      "n_days": g.count()})
    s = s.join(coords.set_index("station"), how="left")
    Z = StandardScaler().fit_transform(s[["mean", "p95", "exceed_rate"]])
    k = min(k, len(s))
    s["profile_cluster"] = KMeans(n_clusters=k, n_init=10, random_state=cfg.SEED).fit_predict(Z)
    return s


def daily_hotspots(daily, coords, thr, eps_km=3.0, min_samples=2):
    """For each day, find spatial clusters of stations exceeding the threshold (DBSCAN, haversine)."""
    c = coords.set_index("station")
    rows = []
    for date, day in daily[daily.value > thr].groupby("date"):
        st = day.station.values
        st = [s for s in st if s in c.index]
        if not st:
            continue
        xy = np.radians(c.loc[st, ["lat", "lon"]].values)
        lab = DBSCAN(eps=eps_km / 6371.0, min_samples=min_samples, metric="haversine").fit_predict(xy)
        for s, l in zip(st, lab):
            rows.append({"date": date, "station": s, "spatial_cluster": int(l)})  # -1 = isolated
    return pd.DataFrame(rows)


def plot_map(summary, path, title):
    s = summary.dropna(subset=["lat", "lon"])
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(s.lon, s.lat, s=200 + 3000 * s.exceed_rate, c=s.exceed_rate, cmap="Reds",
                    edgecolor="k", alpha=0.8)
    for st, r in s.iterrows():
        ax.annotate(str(st)[-3:], (r.lon, r.lat), ha="center", va="center", fontsize=7)
    plt.colorbar(sc, label="Share of days above threshold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly", nargs="+", required=True, help="hourly CSV files (globs allowed)")
    ap.add_argument("--coords", required=True)
    ap.add_argument("--magnitude", type=int, default=9, help="9=PM2.5, 8=NO2, 10=PM10, 14=O3")
    ap.add_argument("--threshold", type=float, default=cfg.ALERT_THRESHOLD)
    args = ap.parse_args()
    files = [f for pat in args.hourly for f in glob.glob(pat)]
    out = cfg.OUT / "stage2"
    out.mkdir(parents=True, exist_ok=True)
    coords = pd.read_csv(args.coords)
    daily = load_hourly_wide(files, args.magnitude)
    daily.to_csv(out / "station_daily.csv", index=False)
    summ = station_summary(daily, coords, args.threshold)
    summ.to_csv(out / "station_summary.csv")
    hs = daily_hotspots(daily, coords, args.threshold)
    hs.to_csv(out / "hotspot_days.csv", index=False)
    plot_map(summ, out / "hotspot_map.png", f"Exceedance rate per station (>{args.threshold:g} ug/m3)")
    print(f"stations: {daily.station.nunique()}  station-days: {len(daily)}  hotspot rows: {len(hs)}")
    print(summ.sort_values("exceed_rate", ascending=False).head(10).round(3))


if __name__ == "__main__":
    main()
