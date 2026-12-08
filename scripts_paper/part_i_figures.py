"""
Part I: High-Resolution (300 DPI) Publication Figures
Generates:
1. Fig_Spatial_Map_Clusters.png (Madrid 24 Monitoring Stations by Typology & Cluster)
2. Fig_Forecasting_Horizon_Comparison.png (Multi-Horizon Forecasting RMSE/R2 Progression)
3. Fig_Calibration_Reliability_Diagram.png (10-Bin Reliability Diagram: Uncalibrated vs Platt vs Isotonic)
4. Fig_Spatial_Distance_Decay.png (276 Dyads Distance vs Correlation with Basin Baseline Floor)
5. Fig_Threshold_Sensitivity.png (Operational Policy Sensitivity Sweep theta in 70-90 ug/m3)
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

ROOT = Path("/Users/darshanns/Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data")
MAD_DIR = ROOT / "madrid_aq_ews 5"
sys.path.insert(0, str(MAD_DIR / "src"))

FIG_DIRS = [ROOT / "PAPER_OUTPUTS" / "figures", MAD_DIR / "PAPER_OUTPUTS" / "figures"]
for d in FIG_DIRS:
    d.mkdir(parents=True, exist_ok=True)

def save_fig(fig, filename):
    for d in FIG_DIRS:
        fig.savefig(d / filename, dpi=300, bbox_inches="tight")
    print(f"Saved {filename} at 300 DPI.")

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

print("=" * 80)
print("PART I: GENERATING HIGH-RESOLUTION PUBLICATION FIGURES (300 DPI)")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1. SPATIAL MAP OF 24 STATIONS AND K-MEANS REGIMES
# -----------------------------------------------------------------------------
print("[1/5] Plotting Madrid 24 Monitoring Station Spatial Layout...")
cluster_df = pd.read_csv(ROOT / "PAPER_OUTPUTS" / "A_kmeans_clusters.csv")

fig, ax = plt.subplots(figsize=(9, 8))
cluster_colors = {
    "Severe Hotspot / High-Traffic Blackspots": "#d62728", # red
    "Urban Dense Corridors": "#ff7f0e",                   # orange
    "Moderate Urban Background": "#1f77b4",                # blue
    "Clean Peripheral & Green Belts": "#2ca02c"            # green
}

type_markers = {
    "Urban Traffic": "^",
    "Urban Background": "o",
    "Suburban Background": "s"
}

for c_label, grp in cluster_df.groupby("cluster_label"):
    c_color = cluster_colors.get(c_label, "#333333")
    for st_type, sub in grp.groupby("station_type"):
        marker = type_markers.get(st_type, "o")
        ax.scatter(
            sub["lon"], sub["lat"],
            c=c_color, marker=marker, s=120, edgecolors="black", linewidth=1.0
        )
        for _, r in sub.iterrows():
            ax.annotate(
                f"{int(r['station']):02d}: {r['station_name']}",
                (r["lon"], r["lat"]),
                xytext=(5, 4), textcoords="offset points",
                fontsize=8, fontweight="bold", alpha=0.9
            )

ax.set_xlabel("Longitude (°W)", fontsize=11, fontweight="bold")
ax.set_ylabel("Latitude (°N)", fontsize=11, fontweight="bold")
ax.set_title("Spatial Configuration of Madrid Air Quality Monitoring Network (N=24 Stations)", fontsize=12, fontweight="bold")

# Custom Legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#d62728', markersize=10, label='Cluster 1: Severe Hotspot Blackspots'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff7f0e', markersize=10, label='Cluster 2: Urban Dense Corridors'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f77b4', markersize=10, label='Cluster 3: Moderate Urban Background'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ca02c', markersize=10, label='Cluster 4: Clean Peripheral & Green Belts'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', markersize=9, label='▲ Urban Traffic Station (n=7)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=9, label='● Urban Background Station (n=14)'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=9, label='■ Suburban Background Station (n=3)')
]
ax.legend(handles=legend_elements, loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9)
save_fig(fig, "Fig_Spatial_Map_Clusters.png")
plt.close(fig)

# -----------------------------------------------------------------------------
# 2. FORECASTING ERROR & HORIZON PROGRESSION
# -----------------------------------------------------------------------------
print("[2/5] Plotting Multi-Horizon Forecasting Accuracy Comparison...")
df_test = pd.read_csv(ROOT / "PAPER_OUTPUTS" / "C_model_comparison_test.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
models_to_plot = [
    ("Persistence", "#7f7f7f", ":", "x"),
    ("Seasonal Naive", "#bcbd22", "-.", "+"),
    ("Linear Regression", "#17becf", "--", "s"),
    ("Random Forest", "#2ca02c", "--", "D"),
    ("Extra Trees", "#ff7f0e", "-", "v"),
    ("XGBoost", "#d62728", "-", "^"),
    ("LightGBM (V7 Optimized)", "#1f77b4", "-", "o"),
    ("V7 Tree Ensemble (LGBM+XGB+CatB)", "#9467bd", "-", "*")
]

horizons = [1, 6, 24]
for m_name, col, ls, mk in models_to_plot:
    sub = df_test[df_test["model"] == m_name].sort_values("horizon_h")
    if len(sub) == 3:
        ax1.plot(sub["horizon_h"], sub["RMSE"], color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=7, label=m_name)
        ax2.plot(sub["horizon_h"], sub["R2"], color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=7, label=m_name)

ax1.set_xlabel("Forecast Horizon (Hours Ahead)", fontsize=11, fontweight="bold")
ax1.set_ylabel("RMSE (µg/m³ NO₂)", fontsize=11, fontweight="bold")
ax1.set_title("Test Error Growth Across Forecast Horizons (2022 Holdout)", fontsize=11, fontweight="bold")
ax1.set_xticks(horizons)

ax2.set_xlabel("Forecast Horizon (Hours Ahead)", fontsize=11, fontweight="bold")
ax2.set_ylabel("Coefficient of Determination (R²)", fontsize=11, fontweight="bold")
ax2.set_title("Predictive Skill (R²) Decay Over Lead Time", fontsize=11, fontweight="bold")
ax2.set_xticks(horizons)
ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

save_fig(fig, "Fig_Forecasting_Horizon_Comparison.png")
plt.close(fig)

# -----------------------------------------------------------------------------
# 3. PROBABILITY CALIBRATION RELIABILITY DIAGRAM
# -----------------------------------------------------------------------------
print("[3/5] Plotting Calibration Reliability Diagram...")
df_rel = pd.read_csv(ROOT / "PAPER_OUTPUTS" / "H_reliability_bins.csv")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)

# Perfectly calibrated diagonal
ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (Ideal)", linewidth=1.2)
ax1.plot(df_rel["bin_center"], df_rel["uncalibrated_observed"], "s-", color="#d62728", label="Uncalibrated LightGBM (ECE=0.0834)", linewidth=1.8, markersize=6)
ax1.plot(df_rel["bin_center"], df_rel["platt_observed"], "^-", color="#ff7f0e", label="Platt Scaling / Sigmoid (ECE=0.0239)", linewidth=1.8, markersize=6)
ax1.plot(df_rel["bin_center"], df_rel["isotonic_observed"], "o-", color="#1f77b4", label="Isotonic Regression (ECE=0.0201)", linewidth=2.0, markersize=7)

ax1.set_ylabel("Observed Hotspot Event Frequency", fontsize=11, fontweight="bold")
ax1.set_title("Reliability Calibration Diagram (Horizon h=6h, 10 Bins)", fontsize=12, fontweight="bold")
ax1.legend(loc="upper left", fontsize=9, frameon=True)

# Sample counts histogram
ax2.bar(df_rel["bin_center"], df_rel["sample_count"], width=0.06, color="#4a7c59", edgecolor="black", alpha=0.7)
ax2.set_ylabel("Observations", fontsize=10, fontweight="bold")
ax2.set_xlabel("Predicted Hotspot Probability Bin Center", fontsize=11, fontweight="bold")
ax2.set_yscale("log")

save_fig(fig, "Fig_Calibration_Reliability_Diagram.png")
plt.close(fig)

# -----------------------------------------------------------------------------
# 4. SPATIAL DISTANCE DECAY WITH BASELINE FLOOR
# -----------------------------------------------------------------------------
print("[4/5] Plotting Dyadic Distance vs Spatial Correlation Decay...")
df_decay = pd.read_csv(ROOT / "PAPER_OUTPUTS" / "G_distance_decay.csv")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df_decay["distance_km"], df_decay["correlation_r"], color="#1f77b4", alpha=0.5, s=28, edgecolors="none")

# Regression line
slope, intercept, r_val, p_val, std_err = stats.linregress(df_decay["distance_km"], df_decay["correlation_r"])
x_line = np.linspace(df_decay["distance_km"].min(), df_decay["distance_km"].max(), 100)
y_line = intercept + slope * x_line
ax.plot(x_line, y_line, color="#d62728", linewidth=2.0, label=f"Linear Decay Fit: C(d) = {intercept:.3f} - {abs(slope):.5f}·d")
ax.axhline(intercept, color="gray", linestyle=":", label=f"Regional Baseline Floor (C₀ = {intercept:.3f})")

ax.set_xlabel("Pairwise Inter-Station Distance (km)", fontsize=11, fontweight="bold")
ax.set_ylabel("Pearson Correlation (r) in Hourly NO₂", fontsize=11, fontweight="bold")
ax.set_title("Spatial Correlation Decay Across 276 Monitoring Dyads (Madrid Urban Basin)", fontsize=12, fontweight="bold")
ax.legend(loc="lower left", fontsize=9.5, frameon=True)

save_fig(fig, "Fig_Spatial_Distance_Decay.png")
plt.close(fig)

# -----------------------------------------------------------------------------
# 5. HOTSPOT THRESHOLD SENSITIVITY SWEEP
# -----------------------------------------------------------------------------
print("[5/5] Plotting Regulatory Threshold Sensitivity Sweep...")
df_sens = pd.read_csv(ROOT / "PAPER_OUTPUTS" / "H_threshold_sensitivity.csv")

fig, ax1 = plt.subplots(figsize=(8, 5))
ax2 = ax1.twinx()

line1 = ax1.plot(df_sens["threshold_ug_m3"], df_sens["recall_pct"], "o-", color="#1f77b4", linewidth=2.0, markersize=7, label="Recall (%)")
line2 = ax1.plot(df_sens["threshold_ug_m3"], df_sens["precision_pct"], "s--", color="#ff7f0e", linewidth=1.8, markersize=7, label="Precision (%)")
line3 = ax1.plot(df_sens["threshold_ug_m3"], df_sens["F2"] * 100.0, "^-.", color="#2ca02c", linewidth=2.0, markersize=7, label="F₂-Score (x100)")

line4 = ax2.plot(df_sens["threshold_ug_m3"], df_sens["false_alarms_per_1000"], "d:", color="#d62728", linewidth=1.8, markersize=7, label="False Alarms / 1000")

ax1.set_xlabel("Municipal Decision Threshold θ (µg/m³ NO₂)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Classification Metric (%)", fontsize=11, fontweight="bold", color="#1f77b4")
ax2.set_ylabel("False Alarm Burden (per 1,000 station-hours)", fontsize=11, fontweight="bold", color="#d62728")
ax1.set_title("Operational Tradeoff Across Early-Warning Trigger Thresholds (70 to 90 µg/m³)", fontsize=12, fontweight="bold")
ax1.set_xticks(df_sens["threshold_ug_m3"])

# Combine legends
lines = line1 + line2 + line3 + line4
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc="center right", fontsize=9, frameon=True)

save_fig(fig, "Fig_Threshold_Sensitivity.png")
plt.close(fig)

print("Part I figure generation complete!")
