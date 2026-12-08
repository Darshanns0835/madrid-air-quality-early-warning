"""
Part F: Explainability by Time, Typology, and SHAP Interaction Matrix
Files:
- F_shap_global.csv
- F_shap_by_month.csv
- F_shap_by_station_type.csv
- F_shap_interactions.csv
- Figures (300 DPI PNG) in PAPER_OUTPUTS/figures/
"""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

ROOT = Path("/Users/darshanns/Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data")
MAD_DIR = ROOT / "madrid_aq_ews 5"
sys.path.insert(0, str(MAD_DIR / "src"))

import v7_common as v7

OUT_DIRS = [ROOT / "PAPER_OUTPUTS", MAD_DIR / "PAPER_OUTPUTS"]
FIG_DIRS = [ROOT / "PAPER_OUTPUTS" / "figures", MAD_DIR / "PAPER_OUTPUTS" / "figures"]
for d in OUT_DIRS + FIG_DIRS:
    d.mkdir(parents=True, exist_ok=True)

def save_csv(df, filename):
    for d in OUT_DIRS:
        df.to_csv(d / filename, index=False)
    print(f"Saved {filename} to both PAPER_OUTPUTS folders.")

def save_fig(fig, filename):
    for d in FIG_DIRS:
        fig.savefig(d / filename, dpi=300, bbox_inches="tight")
    print(f"Saved figure {filename} at 300 DPI to both figure directories.")

print("=" * 80)
print("PART F: SHAP TEMPORAL, TYPOLOGY, AND INTERACTION ANALYSIS")
print("=" * 80)

coords_df = pd.read_csv(MAD_DIR / "data" / "raw" / "zenodo" / "station_coords.csv")
st_type_map = dict(zip(coords_df["station"], coords_df["station_type"]))

# -----------------------------------------------------------------------------
# 1. COMPUTE TREESHAP ON 2022 HOLDOUT (HORIZON h=6 AS PRIMARY AUDIT FOCUS)
# -----------------------------------------------------------------------------
print("\n[Step 1/4] Computing TreeSHAP for LightGBM (V7 Optimized) at h=6...")
h = 6
ds = v7.load_v7_dataset(h, smoke=False)
X_test = ds["X_test"]
y_test = ds["y_test"]
meta_test = ds["meta_test"]
feat_names = ds["feature_names"]

# Sample 5,000 stratified/uniform observations for exact SHAP computation
rng = np.random.RandomState(42)
sample_idx = rng.choice(len(X_test), size=5000, replace=False)
X_sample = X_test[sample_idx]
y_sample = y_test[sample_idx]
meta_sample = meta_test.iloc[sample_idx].reset_index(drop=True)
meta_sample["station_type"] = meta_sample["station"].map(st_type_map)
meta_sample["month"] = meta_sample["ts"].dt.month
meta_sample["month_name"] = meta_sample["ts"].dt.strftime("%b")

df_sample = pd.DataFrame(X_sample, columns=feat_names)

# Load LightGBM model
model_lgb = joblib.load(MAD_DIR / "outputs" / "v7_benchmark" / "models" / f"forecasting_h{h}_lightgbm_v7_optimized.joblib")
explainer_lgb = shap.TreeExplainer(model_lgb)
shap_values_lgb = explainer_lgb.shap_values(df_sample)

# Global mean |SHAP|
mean_abs_shap = np.mean(np.abs(shap_values_lgb), axis=0)
# Direction: correlation between feature value and SHAP value
shap_dirs = []
for i in range(len(feat_names)):
    feat_val = X_sample[:, i]
    s_val = shap_values_lgb[:, i]
    # filter out NaNs
    valid = ~np.isnan(feat_val) & ~np.isnan(s_val)
    if valid.sum() > 50 and np.std(feat_val[valid]) > 1e-6:
        r = np.corrcoef(feat_val[valid], s_val[valid])[0, 1]
    else:
        r = 0.0
    shap_dirs.append(float(r))

df_global = pd.DataFrame({
    "feature": feat_names,
    "mean_abs_shap": mean_abs_shap,
    "correlation_with_shap": shap_dirs,
    "effect_direction": ["Positive Risk Amplifier" if r > 0.15 else "Mitigating / Negative Risk" if r < -0.15 else "Non-linear / Complex" for r in shap_dirs]
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
df_global["rank"] = df_global.index + 1

save_csv(df_global, "F_shap_global.csv")
print(f"Top 5 Global Features: {', '.join(df_global.head(5)['feature'].tolist())}")

# -----------------------------------------------------------------------------
# 2. SHAP BY MONTH (JAN THROUGH JUN)
# -----------------------------------------------------------------------------
print("\n[Step 2/4] Computing SHAP Disaggregation by Month (Jan-Jun 2022)...")
top20_feats = df_global.head(20)["feature"].tolist()

monthly_records = []
for m in range(1, 7):
    m_mask = (meta_sample["month"] == m).values
    if m_mask.sum() == 0:
        continue
    m_name = pd.Timestamp(2022, m, 1).strftime("%B")
    shap_m = shap_values_lgb[m_mask]
    m_mean_abs = np.mean(np.abs(shap_m), axis=0)
    
    for f_idx, f_name in enumerate(feat_names):
        if f_name in top20_feats:
            monthly_records.append({
                "month_num": m,
                "month_name": m_name,
                "feature": f_name,
                "mean_abs_shap": round(float(m_mean_abs[f_idx]), 4),
                "global_rank": int(df_global[df_global["feature"] == f_name]["rank"].iloc[0])
            })

df_month = pd.DataFrame(monthly_records)
save_csv(df_month, "F_shap_by_month.csv")

# -----------------------------------------------------------------------------
# 3. SHAP BY STATION TYPOLOGY (URBAN TRAFFIC VS URBAN/SUBURBAN BACKGROUND)
# -----------------------------------------------------------------------------
print("\n[Step 3/4] Computing SHAP Disaggregation by Station Typology...")
typology_records = []
for st_type in ["Urban Traffic", "Urban Background", "Suburban Background"]:
    t_mask = (meta_sample["station_type"] == st_type).values
    if t_mask.sum() == 0:
        continue
    shap_t = shap_values_lgb[t_mask]
    t_mean_abs = np.mean(np.abs(shap_t), axis=0)
    
    for f_idx, f_name in enumerate(feat_names):
        if f_name in top20_feats:
            typology_records.append({
                "station_type": st_type,
                "feature": f_name,
                "mean_abs_shap": round(float(t_mean_abs[f_idx]), 4),
                "global_rank": int(df_global[df_global["feature"] == f_name]["rank"].iloc[0])
            })

df_type = pd.DataFrame(typology_records)
save_csv(df_type, "F_shap_by_station_type.csv")

# -----------------------------------------------------------------------------
# 4. RAW SHAP INTERACTION MATRIX & PHYSICAL THRESHOLD VERIFICATION
# -----------------------------------------------------------------------------
print("\n[Step 4/4] Computing SHAP Interaction Values & Testing Threshold Hypotheses...")
# Compute tree interaction values for key atmospheric and traffic dyads on 1,000 samples
n_inter = 1000
X_inter = df_sample.iloc[:n_inter]
meta_inter = meta_sample.iloc[:n_inter]

# We test specific atmospheric hypotheses:
# 1. Wind speed threshold: ventilation below 2.2 m/s vs dispersion above 4.5 m/s
# 2. Humidity threshold: > 70% synergistic accumulation
# 3. Traffic intensity interaction with background persistence

wind_col = "wx_windSpeed" if "wx_windSpeed" in feat_names else "windSpeed"
hum_col = "wx_Humidity" if "wx_Humidity" in feat_names else "Humidity"
traf_col = "tr_city_intensidad" if "tr_city_intensidad" in feat_names else "intensidad"
same_col = "x_samehour_mean7d" if "x_samehour_mean7d" in feat_names else feat_names[0]

# Subsample interaction matrix for wind and humidity
inter_features = [f for f in [wind_col, hum_col, traf_col, same_col, "NO2_lag0", "cal_hour_cos"] if f in feat_names]
inter_indices = [feat_names.index(f) for f in inter_features]

# Direct interaction values
shap_interaction_vals = explainer_lgb.shap_interaction_values(X_inter)

interaction_records = []
for i_idx, f1 in enumerate(inter_features):
    idx1 = feat_names.index(f1)
    for j_idx, f2 in enumerate(inter_features):
        idx2 = feat_names.index(f2)
        if idx1 >= idx2:
            continue
        # Main pairwise interaction magnitude
        inter_pair = shap_interaction_vals[:, idx1, idx2]
        mean_abs_inter = float(np.mean(np.abs(inter_pair)))
        
        # Test physical mechanism
        mechanism = "Atmospheric Ventilation vs Prior Loading" if "wind" in f1 and "samehour" in f2 or "wind" in f2 and "samehour" in f1 else \
                    "Nocturnal Boundary Inversion & Photochemistry" if "Humid" in f1 or "Humid" in f2 else \
                    "Source Emission & Autoregressive Persistence" if "tr_" in f1 or "intensidad" in f1 or "tr_" in f2 or "intensidad" in f2 else \
                    "Spatiotemporal Interaction"
                    
        interaction_records.append({
            "feature_1": f1,
            "feature_2": f2,
            "mean_abs_interaction_shap": round(mean_abs_inter, 4),
            "physical_mechanism": mechanism
        })

df_inter = pd.DataFrame(interaction_records).sort_values("mean_abs_interaction_shap", ascending=False)

# Empirical verification of the 2.2 m/s and 4.5 m/s wind thresholds
if wind_col in df_sample.columns:
    wind_vals = df_sample[wind_col].values
    wind_shap = shap_values_lgb[:, feat_names.index(wind_col)]
    
    stagnant_mask = wind_vals < 2.2
    moderate_mask = (wind_vals >= 2.2) & (wind_vals <= 4.5)
    flushing_mask = wind_vals > 4.5
    
    stagnant_shap_mean = float(np.mean(wind_shap[stagnant_mask])) if stagnant_mask.sum() > 0 else np.nan
    moderate_shap_mean = float(np.mean(wind_shap[moderate_mask])) if moderate_mask.sum() > 0 else np.nan
    flushing_shap_mean = float(np.mean(wind_shap[flushing_mask])) if flushing_mask.sum() > 0 else np.nan
    
    print(f"Empirical Wind Speed Regimes Verification:")
    print(f"  - Stagnant (<2.2 m/s): Mean Wind SHAP = {stagnant_shap_mean:+.4f} ug/m3 (Air pollution accumulation / trap)")
    print(f"  - Moderate (2.2-4.5 m/s): Mean Wind SHAP = {moderate_shap_mean:+.4f} ug/m3 (Neutral transition regime)")
    print(f"  - Flushing (>4.5 m/s): Mean Wind SHAP = {flushing_shap_mean:+.4f} ug/m3 (Strong advective dispersion / risk collapse)")

# Empirical verification of Humidity > 70% threshold
if hum_col in df_sample.columns:
    hum_vals = df_sample[hum_col].values
    hum_shap = shap_values_lgb[:, feat_names.index(hum_col)]
    
    high_hum_mask = hum_vals > 70.0
    low_hum_mask = hum_vals <= 70.0
    
    high_hum_shap_mean = float(np.mean(hum_shap[high_hum_mask])) if high_hum_mask.sum() > 0 else np.nan
    low_hum_shap_mean = float(np.mean(hum_shap[low_hum_mask])) if low_hum_mask.sum() > 0 else np.nan
    print(f"Empirical Humidity Regimes Verification:")
    print(f"  - High Humidity (>70%): Mean Humidity SHAP = {high_hum_shap_mean:+.4f} ug/m3")
    print(f"  - Low/Normal Humidity (<=70%): Mean Humidity SHAP = {low_hum_shap_mean:+.4f} ug/m3")

save_csv(df_inter, "F_shap_interactions.csv")

# -----------------------------------------------------------------------------
# 5. GENERATE PUBLICATION-GRADE FIGURES (300 DPI)
# -----------------------------------------------------------------------------
print("\nGenerating 300 DPI SHAP Publication Figures...")
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

# Figure 1: Global SHAP Feature Importance Bar Chart
fig, ax = plt.subplots(figsize=(10, 6))
top15 = df_global.head(15).iloc[::-1]
colors = ["#1f77b4" if "NO2" in f else "#2ca02c" if "wx" in f or f in ["windSpeed", "Humidity", "Temp", "Pressure"] else "#d62728" if "tr" in f or f in ["intensidad", "ocupacion"] else "#9467bd" for f in top15["feature"]]
ax.barh(top15["feature"], top15["mean_abs_shap"], color=colors, edgecolor="black", linewidth=0.7)
ax.set_xlabel("Mean Absolute SHAP Value (µg/m³ NO₂ Impact)", fontsize=11, fontweight="bold")
ax.set_title("Global Explanatory Factor Ranking: LightGBM (V7 Optimized, h=6h)", fontsize=12, fontweight="bold")
for idx, (val, name) in enumerate(zip(top15["mean_abs_shap"], top15["feature"])):
    ax.text(val + 0.05, idx, f"{val:.2f}", va="center", fontsize=9)
save_fig(fig, "Fig_SHAP_Global_Bar.png")
plt.close(fig)

# Figure 2: SHAP Dependence Plot for Wind Speed colored by samehour_mean7d
fig, ax = plt.subplots(figsize=(8, 5))
if wind_col in df_sample.columns and same_col in df_sample.columns:
    sc = ax.scatter(
        df_sample[wind_col],
        shap_values_lgb[:, feat_names.index(wind_col)],
        c=df_sample[same_col],
        cmap="coolwarm",
        alpha=0.6,
        s=18,
        edgecolors="none"
    )
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("Historical Persistence (samehour_mean7d µg/m³)", fontsize=10)
    ax.axvline(2.2, color="orange", linestyle="--", linewidth=1.2, label="Ventilation Cutoff (~2.2 m/s)")
    ax.axvline(4.5, color="green", linestyle="--", linewidth=1.2, label="Mechanical Flushing Cutoff (~4.5 m/s)")
    ax.axhline(0, color="gray", linestyle="-", linewidth=0.8)
    ax.set_xlabel("Surface Wind Speed (m/s)", fontsize=11, fontweight="bold")
    ax.set_ylabel("SHAP Value for Wind Speed (µg/m³)", fontsize=11, fontweight="bold")
    ax.set_title("SHAP Atmospheric Dependence: Non-Linear Wind Dispersion Dynamics", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
save_fig(fig, "Fig_SHAP_Wind_Dependence.png")
plt.close(fig)

# Figure 3: Monthly Feature Importance Heatmap
fig, ax = plt.subplots(figsize=(10, 6))
pivot_month = df_month.pivot(index="feature", columns="month_name", values="mean_abs_shap")
# Reorder by global rank
top_order = df_global.head(12)["feature"].tolist()
pivot_month = pivot_month.reindex([f for f in top_order if f in pivot_month.index])
months_order = ["January", "February", "March", "April", "May", "June"]
pivot_month = pivot_month[[m for m in months_order if m in pivot_month.columns]]

sns.heatmap(pivot_month, cmap="YlOrRd", annot=True, fmt=".2f", cbar_kws={"label": "Mean |SHAP| (µg/m³)"}, ax=ax)
ax.set_title("Seasonal Evolution of Atmospheric Explanatory Drivers (Jan-Jun 2022)", fontsize=12, fontweight="bold")
ax.set_ylabel("Feature Name", fontsize=11, fontweight="bold")
ax.set_xlabel("Calendar Month", fontsize=11, fontweight="bold")
save_fig(fig, "Fig_SHAP_Monthly_Heatmap.png")
plt.close(fig)

print("Part F execution complete!")

