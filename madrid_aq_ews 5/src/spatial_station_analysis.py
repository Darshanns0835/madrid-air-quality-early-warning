"""
Comprehensive Spatial & Station-Wise Pollution Analysis for Madrid Air-Quality Monitoring Network (24 Stations).

Deliverables produced:
  1. Station-wise pollution metrics (Mean, Max, Min, P95, Hotspot Rates >80 and >100 ug/m3).
  2. Spatial Clustering (K-Means & DBSCAN with Haversine distance).
  3. Station-wise model performance & error analysis (RMSE, MAE, R2, Recall, Precision).
  4. Spatiotemporal patterns (Diurnal, weekly, monthly, and distance-decay correlation).
  5. Interactive Leaflet.js Madrid Map with custom cards and risk-tiered markers.
  6. Publication-quality visualisations (300 DPI).
"""

import os
import sys
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from scipy.spatial.distance import cdist
from scipy.optimize import curve_fit
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config as cfg
from stage2_station_pipeline_v4 import load_all, build, split_masks, fit_models, gbm_regressor, make_classifiers, CalibratedClassifier

OUT_DIR = ROOT / "outputs" / "spatial_analysis"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

HOT = 80.0
CRIT_HOT = 100.0


# --------------------------------------------------------------------------- Distance functions
def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance between two points on the earth in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2.0) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


# --------------------------------------------------------------------------- Main Analysis
def run_spatial_analysis():
    print("=" * 75)
    print("  EXPLAINABLE SPATIOTEMPORAL AIR-QUALITY SYSTEM: SPATIAL ANALYSIS")
    print("=" * 75)

    # 1. Load Data and Coordinates
    print("\n[Step 1/6] Loading 24-station dataset and station coordinates...")
    P, no_tr = load_all()
    coords_path = ROOT / "data" / "raw" / "zenodo" / "station_coords.csv"
    if not coords_path.exists():
        raise FileNotFoundError(f"Missing {coords_path}")
    coords_df = pd.read_csv(coords_path)
    print(f"Loaded {len(P)} hourly records across {len(coords_df)} stations.")

    # 2. Station-wise Pollution Summary
    print("\n[Step 2/6] Computing comprehensive station-wise pollution metrics...")
    summary_list = []
    for s_idx in range(len(coords_df)):
        sub = P[P.station == s_idx]["NO2"].dropna()
        sub_2019 = P[(P.station == s_idx) & (P.year == 2019)]["NO2"].dropna()
        sub_2022 = P[(P.station == s_idx) & (P.year == 2022)]["NO2"].dropna()
        
        info = coords_df.iloc[s_idx]
        mean_val = float(sub.mean())
        std_val = float(sub.std())
        min_val = float(sub.min())
        p25_val = float(sub.quantile(0.25))
        median_val = float(sub.median())
        p75_val = float(sub.quantile(0.75))
        p90_val = float(sub.quantile(0.90))
        p95_val = float(sub.quantile(0.95))
        max_val = float(sub.max())
        
        hotspot_hours = int((sub >= HOT).sum())
        hotspot_rate = float((sub >= HOT).mean() * 100)
        crit_hours = int((sub >= CRIT_HOT).sum())
        crit_rate = float((sub >= CRIT_HOT).mean() * 100)

        # Traffic intensity mean if sensor exists
        tr_mean = float(P[P.station == s_idx]["intensidad"].mean()) if s_idx not in no_tr.get(2019, []) else 0.0

        summary_list.append({
            "station": s_idx,
            "station_code": info["station_code"],
            "station_name": info["station_name"],
            "lat": info["lat"],
            "lon": info["lon"],
            "station_type": info["station_type"],
            "has_traffic_sensor": s_idx not in no_tr.get(2019, []),
            "traffic_mean": round(tr_mean, 1),
            "n_valid_hours": len(sub),
            "mean_NO2": round(mean_val, 2),
            "std_NO2": round(std_val, 2),
            "min_NO2": round(min_val, 1),
            "p25_NO2": round(p25_val, 1),
            "median_NO2": round(median_val, 1),
            "p75_NO2": round(p75_val, 1),
            "p90_NO2": round(p90_val, 1),
            "p95_NO2": round(p95_val, 1),
            "max_NO2": round(max_val, 1),
            "hotspot_hours_80": hotspot_hours,
            "hotspot_rate_pct": round(hotspot_rate, 2),
            "critical_hours_100": crit_hours,
            "critical_rate_pct": round(crit_rate, 2),
            "mean_2019": round(float(sub_2019.mean()), 2),
            "mean_2022": round(float(sub_2022.mean()), 2),
            "hotspot_rate_2019_pct": round(float((sub_2019 >= HOT).mean() * 100), 2),
            "hotspot_rate_2022_pct": round(float((sub_2022 >= HOT).mean() * 100), 2)
        })

    summary_df = pd.DataFrame(summary_list)
    summary_df.sort_values("mean_NO2", ascending=False).to_csv(OUT_DIR / "station_pollution_summary.csv", index=False)
    print("Saved station pollution summary.")

    # 3. Spatial Clustering (K-Means & DBSCAN)
    print("\n[Step 3/6] Performing Spatial & Profile Clustering (K-Means & DBSCAN)...")
    # A) Geographic + Profile features for KMeans
    feat_for_cluster = summary_df[["lat", "lon", "mean_NO2", "p95_NO2", "hotspot_rate_pct", "traffic_mean"]].copy()
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feat_for_cluster)
    
    # 4 Profile Clusters: High Traffic Blackspots, Central Urban Corridors, Moderate Urban Background, Clean Peripheral Belts
    k_clusters = 4
    kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=15)
    summary_df["kmeans_cluster"] = kmeans.fit_predict(scaled_features)

    # Name clusters based on average pollution
    cluster_order = summary_df.groupby("kmeans_cluster")["mean_NO2"].mean().sort_values(ascending=False).index
    cluster_names_map = {
        cluster_order[0]: "Severe Hotspot / High-Traffic Blackspots",
        cluster_order[1]: "Urban Dense Corridors",
        cluster_order[2]: "Moderate Urban Background",
        cluster_order[3]: "Clean Peripheral & Green Belts"
    }
    summary_df["cluster_label"] = summary_df["kmeans_cluster"].map(cluster_names_map)

    # B) Geographic DBSCAN (Haversine distance matrix)
    coords_rad = np.radians(summary_df[["lat", "lon"]].values)
    # eps = 3.5 km / 6371.0 = ~0.000549 radians, min_samples=2
    dbscan = DBSCAN(eps=3.5 / 6371.0, min_samples=2, metric="haversine")
    summary_df["dbscan_cluster"] = dbscan.fit_predict(coords_rad)

    cluster_comp = summary_df.groupby("cluster_label").agg(
        n_stations=("station", "count"),
        avg_mean_NO2=("mean_NO2", "mean"),
        avg_p95_NO2=("p95_NO2", "mean"),
        avg_hotspot_pct=("hotspot_rate_pct", "mean"),
        avg_traffic=("traffic_mean", "mean"),
        stations_list=("station_name", lambda s: ", ".join(s))
    ).round(2).reset_index()
    cluster_comp.to_csv(OUT_DIR / "cluster_comparison.csv", index=False)
    print("Saved spatial clustering results.")

    # 4. Spatiotemporal & Distance Decay Analysis
    print("\n[Step 4/6] Analyzing spatiotemporal dynamics & spatial correlation decay...")
    
    # Pivot NO2 time series: rows=timestamp, cols=station
    pivot_no2 = P.pivot(index="ts", columns="station", values="NO2").interpolate(method="time", limit=3)
    corr_matrix = pivot_no2.corr()
    corr_matrix.to_csv(OUT_DIR / "spatial_correlation_matrix.csv")

    # Pairwise distances vs correlations
    pairs = []
    n_st = len(coords_df)
    for i in range(n_st):
        for j in range(i + 1, n_st):
            dist = haversine_km(summary_df.loc[i, "lat"], summary_df.loc[i, "lon"],
                                summary_df.loc[j, "lat"], summary_df.loc[j, "lon"])
            c_val = corr_matrix.iloc[i, j]
            if not np.isnan(c_val):
                pairs.append({
                    "station_a": summary_df.loc[i, "station_name"],
                    "station_b": summary_df.loc[j, "station_name"],
                    "distance_km": round(dist, 2),
                    "pearson_correlation": round(c_val, 4)
                })
    pairs_df = pd.DataFrame(pairs)
    pairs_df.sort_values("distance_km").to_csv(OUT_DIR / "pairwise_distance_correlation.csv", index=False)

    # 5. Station-wise Model Performance Evaluation
    print("\n[Step 5/6] Evaluating station-wise model forecasting errors and hotspot detection...")
    # Build leak-free feature set and evaluate LightGBM predictions per station (h=6)
    X, y, meta = build(P, h=6, fs="weather_traffic")
    tr, va, te = split_masks(meta)
    
    # Train model on train+val to assess test period (2022) per station
    trva = tr | va
    print("  Fitting LightGBM regressor and calibrated classifier on development data...")
    gbm_reg = gbm_regressor(n_estimators=300, learning_rate=0.05, num_leaves=15).fit(X[trva], y[trva])
    
    # Also calibrated classifier for hotspot probability
    ya = (y > HOT).astype(int)
    clf_base = make_classifiers()[f"LightGBM classifier"]
    cal_clf = CalibratedClassifier(clf_base).fit(X[tr], ya[tr], X[va], ya[va])

    test_meta = meta[te].copy().reset_index(drop=True)
    y_test = y[te].values
    y_test_hot = ya[te].values
    preds_test = gbm_reg.predict(X[te])
    prob_test = cal_clf.proba(X[te])

    perf_records = []
    for s_idx in range(n_st):
        mask_s = (test_meta.station.values == s_idx)
        if mask_s.sum() == 0:
            continue
        y_true_s = y_test[mask_s]
        y_pred_s = preds_test[mask_s]
        hot_true_s = y_test_hot[mask_s]
        prob_s = prob_test[mask_s]

        rmse = float(np.sqrt(mean_squared_error(y_true_s, y_pred_s)))
        mae = float(mean_absolute_error(y_true_s, y_pred_s))
        r2 = float(r2_score(y_true_s, y_pred_s))
        bias = float(np.mean(y_pred_s - y_true_s))
        
        # Hotspot metrics at threshold 0.25 (tuned probability threshold)
        pred_hot_s = (prob_s >= 0.25).astype(int)
        tn, fp, fn, tp = confusion_matrix(hot_true_s, pred_hot_s, labels=[0, 1]).ravel()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        f2 = 5 * prec * rec / max(4 * prec + rec, 1e-9)

        perf_records.append({
            "station": s_idx,
            "station_name": coords_df.loc[s_idx, "station_name"],
            "station_type": coords_df.loc[s_idx, "station_type"],
            "lat": coords_df.loc[s_idx, "lat"],
            "lon": coords_df.loc[s_idx, "lon"],
            "test_mean_NO2": round(float(np.mean(y_true_s)), 2),
            "test_std_NO2": round(float(np.std(y_true_s)), 2),
            "test_hotspot_hours": int(hot_true_s.sum()),
            "RMSE": round(rmse, 2),
            "MAE": round(mae, 2),
            "R2": round(r2, 3),
            "Bias": round(bias, 2),
            "Precision": round(prec, 3),
            "Recall": round(rec, 3),
            "F1": round(f1, 3),
            "F2": round(f2, 3),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
        })

    perf_df = pd.DataFrame(perf_records)
    perf_df.sort_values("RMSE", ascending=False).to_csv(OUT_DIR / "station_model_performance.csv", index=False)
    print("Saved station model performance.")

    # Merge performance with summary for comprehensive master table
    master_df = summary_df.merge(perf_df[["station", "RMSE", "MAE", "R2", "Recall", "Precision", "F2"]], on="station")
    master_df.to_csv(OUT_DIR / "station_master_spatial_table.csv", index=False)

    # 6. Generate Publication-Quality Visualisations
    print("\n[Step 6/6] Generating publication-quality charts & interactive maps...")

    # Chart 1: Station Ranking by Mean NO2 and Hotspot Rate
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))
    sorted_means = summary_df.sort_values("mean_NO2", ascending=True)
    colors = [cm.RdYlGn_r((v - 15) / 40.0) for v in sorted_means["mean_NO2"]]
    
    ax1.barh(sorted_means["station_name"], sorted_means["mean_NO2"], color=colors, edgecolor="black", alpha=0.85)
    ax1.axvline(25.0, color="orange", ls="--", lw=1.5, label="WHO 2021 Guideline (25 µg/m³)")
    ax1.axvline(40.0, color="red", ls="--", lw=1.5, label="EU Annual Limit (40 µg/m³)")
    ax1.set_xlabel("Mean NO₂ Concentration (µg/m³)", fontsize=11, fontweight="bold")
    ax1.set_title("Station-wise Average NO₂ Exposure", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="x", linestyle=":", alpha=0.6)

    sorted_hotspots = summary_df.sort_values("hotspot_rate_pct", ascending=True)
    hot_colors = [cm.YlOrRd(v / 22.0) for v in sorted_hotspots["hotspot_rate_pct"]]
    ax2.barh(sorted_hotspots["station_name"], sorted_hotspots["hotspot_rate_pct"], color=hot_colors, edgecolor="black", alpha=0.85)
    ax2.set_xlabel("% Hours Exceeding Hotspot Threshold (> 80 µg/m³)", fontsize=11, fontweight="bold")
    ax2.set_title("Hotspot Frequency per Monitoring Station", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_station_pollution_ranking.png", dpi=300)
    plt.close(fig)
    print("  Saved fig1_station_pollution_ranking.png")

    # Chart 2: Spatial Clustering Visualization (Scatter in coordinate space)
    fig, ax = plt.subplots(figsize=(10, 8))
    cluster_palette = {
        "Severe Hotspot / High-Traffic Blackspots": "#d73027", # Deep red
        "Urban Dense Corridors": "#fc8d59",                   # Orange
        "Moderate Urban Background": "#fee08b",               # Yellow
        "Clean Peripheral & Green Belts": "#1a9850"            # Green
    }
    
    for c_label, group in summary_df.groupby("cluster_label"):
        ax.scatter(group["lon"], group["lat"],
                   s=group["hotspot_rate_pct"] * 35 + 80,
                   c=cluster_palette[c_label],
                   label=f"{c_label} (n={len(group)})",
                   edgecolor="black", lw=1.2, alpha=0.9, zorder=3)
        for _, r in group.iterrows():
            ax.annotate(r["station_name"], (r["lon"] + 0.003, r["lat"] + 0.002), fontsize=8, alpha=0.85)

    ax.set_xlabel("Longitude (°W)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Latitude (°N)", fontsize=11, fontweight="bold")
    ax.set_title("Madrid 24-Station Spatial & Profile Clusters (Bubble Size ∝ Hotspot %)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_spatial_clustering_kmeans_dbscan.png", dpi=300)
    plt.close(fig)
    print("  Saved fig2_spatial_clustering_kmeans_dbscan.png")

    # Chart 3: Diurnal & Weekly Temporal Pollution Dynamics
    P_temp = P.copy()
    P_temp["hour"] = P_temp["ts"].dt.hour
    P_temp["day_of_week"] = P_temp["ts"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    
    hourly_pivot = P_temp.groupby(["day_of_week", "hour"])["NO2"].mean().unstack()[range(24)].reindex(day_order)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    im = ax1.imshow(hourly_pivot, aspect="auto", cmap="YlOrRd", origin="upper")
    ax1.set_xticks(range(0, 24, 2))
    ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=45)
    ax1.set_yticks(range(7))
    ax1.set_yticklabels(day_order)
    ax1.set_title("Madrid City-Wide NO₂ Heatmap: Hour vs Day of Week", fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Mean NO₂ (µg/m³)")

    # Diurnal lines for Top 3 polluted vs Cleanest 3 stations
    top3_idx = summary_df.nlargest(3, "mean_NO2")["station"].values
    bot3_idx = summary_df.nsmallest(3, "mean_NO2")["station"].values
    
    for s_idx in top3_idx:
        st_name = summary_df.loc[summary_df.station == s_idx, "station_name"].values[0]
        st_hourly = P_temp[P_temp.station == s_idx].groupby("hour")["NO2"].mean()
        ax2.plot(st_hourly.index, st_hourly.values, lw=2.2, label=f"Hotspot: {st_name}")
        
    for s_idx in bot3_idx:
        st_name = summary_df.loc[summary_df.station == s_idx, "station_name"].values[0]
        st_hourly = P_temp[P_temp.station == s_idx].groupby("hour")["NO2"].mean()
        ax2.plot(st_hourly.index, st_hourly.values, lw=1.8, ls="--", label=f"Clean: {st_name}")

    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xlabel("Hour of Day", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean NO₂ (µg/m³)", fontsize=11, fontweight="bold")
    ax2.set_title("Rush-Hour Twin Peaks: Top Hotspots vs Background Clean Stations", fontsize=11, fontweight="bold")
    ax2.axvspan(7, 9, color="gray", alpha=0.15, label="Morning Rush (7-9h)")
    ax2.axvspan(19, 22, color="gray", alpha=0.15, label="Evening Rush (19-22h)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_diurnal_weekly_temporal_dynamics.png", dpi=300)
    plt.close(fig)
    print("  Saved fig3_diurnal_weekly_temporal_dynamics.png")

    # Chart 4: Distance Decay of Spatial Correlation
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(pairs_df["distance_km"], pairs_df["pearson_correlation"], color="#2b83ba", alpha=0.6, edgecolors="none", s=30)

    # Fit exponential decay: corr = a * exp(-b * dist) + c
    def decay_func(d, a, b, c):
        return a * np.exp(-b * d) + c

    popt, _ = curve_fit(decay_func, pairs_df["distance_km"], pairs_df["pearson_correlation"], p0=[0.4, 0.1, 0.5])
    d_grid = np.linspace(0, pairs_df["distance_km"].max(), 200)
    fit_corr = decay_func(d_grid, *popt)
    ax.plot(d_grid, fit_corr, color="#d7191c", lw=2.5, label=f"Fitted Spatial Decay: r = {popt[0]:.2f}·e^{{-{popt[1]:.3f}·d}} + {popt[2]:.2f}")

    ax.set_xlabel("Inter-Station Euclidean Distance (km)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Inter-Station NO₂ Pearson Correlation", fontsize=11, fontweight="bold")
    ax.set_title("Spatial Correlation Decay Across Madrid Air-Quality Network (276 Pairs)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_spatial_correlation_distance_decay.png", dpi=300)
    plt.close(fig)
    print("  Saved fig4_spatial_correlation_distance_decay.png")

    # Chart 5: Station-Wise Model Performance and Prediction Difficulty
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    sorted_perf = perf_df.sort_values("RMSE", ascending=True)
    rmse_colors = [cm.magma(v / (sorted_perf["RMSE"].max() * 1.2)) for v in sorted_perf["RMSE"]]
    ax1.barh(sorted_perf["station_name"], sorted_perf["RMSE"], color=rmse_colors, edgecolor="black", alpha=0.85)
    ax1.set_xlabel("Test RMSE (µg/m³) - 6h Ahead Forecast", fontsize=11, fontweight="bold")
    ax1.set_title("Forecasting Error by Station (Hardest to Easiest)", fontsize=12, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)

    # Scatter: Pollution Level vs Prediction Error (Heteroscedasticity)
    ax2.scatter(perf_df["test_mean_NO2"], perf_df["RMSE"], s=80, color="#d95f02", edgecolor="black", alpha=0.9)
    for _, r in perf_df.iterrows():
        if r["RMSE"] > 14.5 or r["test_mean_NO2"] > 35 or r["RMSE"] < 9.0:
            ax2.annotate(r["station_name"], (r["test_mean_NO2"] + 0.4, r["RMSE"] + 0.1), fontsize=8)

    # Linear fit line
    m_slope, b_intercept = np.polyfit(perf_df["test_mean_NO2"], perf_df["RMSE"], 1)
    x_vals = np.linspace(perf_df["test_mean_NO2"].min(), perf_df["test_mean_NO2"].max(), 50)
    corr_err = float(np.corrcoef(perf_df["test_mean_NO2"], perf_df["RMSE"])[0, 1])
    ax2.plot(x_vals, m_slope * x_vals + b_intercept, color="darkred", ls="--", lw=1.8,
             label=f"Trend: RMSE = {m_slope:.2f}·Mean + {b_intercept:.2f} (r = {corr_err:.2f})")

    ax2.set_xlabel("Station Mean NO₂ (µg/m³)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Station Forecasting RMSE (µg/m³)", fontsize=11, fontweight="bold")
    ax2.set_title("Pollution Level vs Prediction Error (High Exposure = High Variance)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_station_model_error_analysis.png", dpi=300)
    plt.close(fig)
    print("  Saved fig5_station_model_error_analysis.png")

    # 7. Generate Standalone Interactive Leaflet.js HTML Map
    print("\nGenerating Interactive Madrid Map (Leaflet.js standalone HTML)...")
    build_interactive_html_map(master_df, OUT_DIR / "madrid_interactive_pollution_map.html")
    print("  Saved madrid_interactive_pollution_map.html")

    print("\nAll spatial analysis tasks completed successfully.")
    return master_df, cluster_comp, pairs_df


def build_interactive_html_map(df, out_html_path):
    """Generates a zero-dependency, self-contained interactive Leaflet.js HTML map."""
    stations_data = []
    for _, r in df.iterrows():
        stations_data.append({
            "station": int(r["station"]),
            "code": int(r["station_code"]),
            "name": str(r["station_name"]),
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "type": str(r["station_type"]),
            "mean_NO2": float(r["mean_NO2"]),
            "max_NO2": float(r["max_NO2"]),
            "p95_NO2": float(r["p95_NO2"]),
            "hotspot_rate": float(r["hotspot_rate_pct"]),
            "hotspot_hours": int(r["hotspot_hours_80"]),
            "rmse": float(r["RMSE"]),
            "r2": float(r["R2"]),
            "cluster": str(r["cluster_label"])
        })

    json_str = json.dumps(stations_data, indent=2)

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <title>Madrid Urban Air-Quality Hotspot Prediction Map</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        body {{ margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
        #map {{ height: 100vh; width: 100vw; }}
        .info-panel {{
            position: absolute; top: 15px; right: 15px; z-index: 1000;
            background: white; padding: 15px 18px; border-radius: 8px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.25); max-width: 320px; font-size: 13px;
        }}
        .info-panel h3 {{ margin: 0 0 8px 0; font-size: 16px; color: #1a1a1a; }}
        .legend {{ line-height: 20px; color: #444; }}
        .legend-item {{ display: flex; align-items: center; margin-bottom: 4px; }}
        .legend-color {{ width: 14px; height: 14px; border-radius: 50%; margin-right: 8px; flex-shrink: 0; }}
        .popup-card {{ font-size: 13px; line-height: 1.5; min-width: 200px; }}
        .popup-card h4 {{ margin: 0 0 6px 0; color: #111; font-size: 15px; border-bottom: 1px solid #eee; padding-bottom: 4px; }}
        .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: bold; margin-bottom: 6px; }}
        .badge-hot {{ background: #ffcccc; color: #b30000; }}
        .badge-mod {{ background: #fff2cc; color: #b38600; }}
        .badge-clean {{ background: #d9f2d9; color: #008000; }}
        .metric-row {{ display: flex; justify-content: space-between; margin: 3px 0; }}
        .metric-label {{ color: #666; }}
        .metric-val {{ font-weight: bold; color: #222; }}
    </style>
</head>
<body>
    <div id="map"></div>
    <div class="info-panel">
        <h3>Madrid Air-Quality Hotspot Network</h3>
        <p style="margin: 0 0 10px 0; color: #666;">24 Monitoring Stations (NO₂ Early Warning System)</p>
        <div class="legend">
            <div class="legend-item"><div class="legend-color" style="background: #d73027;"></div><strong>Severe Hotspot (> 10% hours > 80 µg/m³)</strong></div>
            <div class="legend-item"><div class="legend-color" style="background: #fc8d59;"></div><strong>Urban Dense Corridor (5% - 10%)</strong></div>
            <div class="legend-item"><div class="legend-color" style="background: #fee08b;"></div><strong>Moderate Background (2% - 5%)</strong></div>
            <div class="legend-item"><div class="legend-color" style="background: #1a9850;"></div><strong>Clean Peripheral Belt (< 2%)</strong></div>
        </div>
        <hr style="border: none; border-top: 1px solid #ddd; margin: 10px 0;">
        <div style="font-size: 11px; color: #777;">
            Click on any station to view detailed historical NO₂ exposure, peak values, and 6h forecasting performance.
        </div>
    </div>

    <script>
        var stations = {json_str};

        var map = L.map('map').setView([40.435, -3.685], 12);
        L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
            attribution: '&copy; Esri, DeLorme, NAVTEQ',
            maxZoom: 16
        }}).addTo(map);
        L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
            attribution: '',
            maxZoom: 16
        }}).addTo(map);

        function getColor(hotspotRate) {{
            if (hotspotRate >= 10.0) return '#d73027'; // Red
            if (hotspotRate >= 5.0)  return '#fc8d59'; // Orange
            if (hotspotRate >= 2.0)  return '#fee08b'; // Yellow
            return '#1a9850';                         // Green
        }}

        function getRadius(hotspotRate) {{
            return Math.max(8, Math.min(22, 7 + hotspotRate * 0.9));
        }}

        stations.forEach(function(s) {{
            var color = getColor(s.hotspot_rate);
            var rad = getRadius(s.hotspot_rate);

            var badgeClass = s.hotspot_rate >= 10 ? 'badge-hot' : (s.hotspot_rate >= 4 ? 'badge-mod' : 'badge-clean');
            var badgeText = s.hotspot_rate >= 10 ? 'High Hotspot Risk' : (s.hotspot_rate >= 4 ? 'Moderate Risk' : 'Low Exposure');

            var popupContent = `
                <div class="popup-card">
                    <h4>${{s.name}} <span style="font-size:11px; color:#888;">(#${{s.code}})</span></h4>
                    <span class="badge ${{badgeClass}}">${{badgeText}}</span> · <span style="color:#666; font-size:11px;">${{s.type}}</span>
                    <div class="metric-row"><span class="metric-label">Mean NO₂:</span><span class="metric-val">${{s.mean_NO2.toFixed(1)}} µg/m³</span></div>
                    <div class="metric-row"><span class="metric-label">Peak NO₂ (Max):</span><span class="metric-val">${{s.max_NO2.toFixed(1)}} µg/m³</span></div>
                    <div class="metric-row"><span class="metric-label">95th Percentile:</span><span class="metric-val">${{s.p95_NO2.toFixed(1)}} µg/m³</span></div>
                    <div class="metric-row"><span class="metric-label">Hotspot Hours (>80):</span><span class="metric-val">${{s.hotspot_hours}} hrs (${{s.hotspot_rate.toFixed(1)}}%)</span></div>
                    <hr style="border:none; border-top:1px dashed #ddd; margin:6px 0;">
                    <div style="font-size:11px; font-weight:bold; color:#444; margin-bottom:3px;">Model Early-Warning Accuracy (6h Ahead):</div>
                    <div class="metric-row"><span class="metric-label">Test RMSE:</span><span class="metric-val">${{s.rmse.toFixed(2)}} µg/m³</span></div>
                    <div class="metric-row"><span class="metric-label">Test R² Score:</span><span class="metric-val">${{s.r2.toFixed(3)}}</span></div>
                    <div class="metric-row"><span class="metric-label">Spatial Cluster:</span><span class="metric-val" style="font-size:11px;">${{s.cluster}}</span></div>
                </div>
            `;

            var circle = L.circleMarker([s.lat, s.lon], {{
                radius: rad,
                fillColor: color,
                color: "#111",
                weight: 1.5,
                opacity: 0.9,
                fillOpacity: 0.85
            }}).addTo(map);

            circle.bindPopup(popupContent);
        }});
    </script>
</body>
</html>
"""
    out_html_path.write_text(html_content, encoding="utf-8")


if __name__ == "__main__":
    run_spatial_analysis()

