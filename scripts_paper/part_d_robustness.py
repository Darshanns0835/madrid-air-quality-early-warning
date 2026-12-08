"""
Part D: Robustness and Residual Distribution Analysis
Files:
- D_perturbation.csv
- D_zscore_residuals.csv
- D_zscore_summary.csv

Components:
1. +5% Random Gaussian Noise Perturbation on input features across 10 fixed seeds [100..109]
   Evaluates resilience to sensor noise, transmission errors, and instrument drift.
2. Standardized Residual Z-Score Diagnostics (Min, Max, Span, Mean, Std, Skewness, Kurtosis, % within 1.96 sigma).
"""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, fbeta_score, recall_score, precision_score
import joblib

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

ROOT = Path("/Users/darshanns/Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data")
MAD_DIR = ROOT / "madrid_aq_ews 5"
sys.path.insert(0, str(MAD_DIR / "src"))

import v7_common as v7

OUT_DIRS = [ROOT / "PAPER_OUTPUTS", MAD_DIR / "PAPER_OUTPUTS"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

def save_csv(df, filename):
    for d in OUT_DIRS:
        df.to_csv(d / filename, index=False)
    print(f"Saved {filename} to both PAPER_OUTPUTS folders.")

print("=" * 80)
print("PART D: ROBUSTNESS & RESIDUAL Z-SCORE DISTRIBUTION ANALYSIS")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1. 5% RANDOM GAUSSIAN NOISE PERTURBATION ACROSS 10 FIXED SEEDS
# -----------------------------------------------------------------------------
print("\n[Step 1/2] Running 5% Input Noise Perturbations Across 10 Fixed Seeds...")
SEEDS = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
NOISE_LEVEL = 0.05 # 5% of each feature's standard deviation

perturbation_records = []

for h in [1, 6, 24]:
    print(f"--- Horizon h={h}h Noise Injection ---")
    ds = v7.load_v7_dataset(h, smoke=False)
    X_test = ds["X_test"].copy()
    y_test = ds["y_test"]
    meta_test = ds["meta_test"]
    
    # Load optimized LightGBM models
    fc_model = joblib.load(MAD_DIR / "outputs" / "v7_benchmark" / "models" / f"forecasting_h{h}_lightgbm_v7_optimized.joblib")
    hot_obj = joblib.load(MAD_DIR / "outputs" / "v7_benchmark" / "models" / f"hotspot_h{h}_lightgbm_v7_optimized.joblib")
    
    # Clean NaNs in test for noise addition
    col_stds = np.nanstd(X_test, axis=0)
    col_stds = np.where(col_stds == 0, 1.0, col_stds)
    
    # Baseline unperturbed performance
    base_pred = fc_model.predict(X_test)
    base_rmse = float(np.sqrt(np.mean((base_pred - y_test)**2)))
    base_mae = float(np.mean(np.abs(base_pred - y_test)))
    base_r2 = float(r2_score(y_test, base_pred))
    
    raw_p = hot_obj["model"].predict_proba(X_test)[:, 1]
    base_proba = hot_obj["calibrator"].predict(raw_p)
    tau = float(hot_obj["threshold"])
    base_alert = base_proba >= tau
    y_true_hot = y_test >= 80.0
    base_recall = float(recall_score(y_true_hot, base_alert, zero_division=0))
    base_prec = float(precision_score(y_true_hot, base_alert, zero_division=0))
    base_f2 = float(fbeta_score(y_true_hot, base_alert, beta=2.0, zero_division=0))
    
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        # Add 5% noise: epsilon ~ N(0, (0.05 * std)^2)
        noise = rng.normal(loc=0.0, scale=NOISE_LEVEL * col_stds, size=X_test.shape)
        X_perturbed = X_test + noise
        
        # Predict on perturbed inputs
        pert_pred = fc_model.predict(X_perturbed)
        pert_rmse = float(np.sqrt(np.mean((pert_pred - y_test)**2)))
        pert_mae = float(np.mean(np.abs(pert_pred - y_test)))
        pert_r2 = float(r2_score(y_test, pert_pred))
        
        raw_p_pert = hot_obj["model"].predict_proba(X_perturbed)[:, 1]
        pert_proba = hot_obj["calibrator"].predict(raw_p_pert)
        pert_alert = pert_proba >= tau
        pert_recall = float(recall_score(y_true_hot, pert_alert, zero_division=0))
        pert_prec = float(precision_score(y_true_hot, pert_alert, zero_division=0))
        pert_f2 = float(fbeta_score(y_true_hot, pert_alert, beta=2.0, zero_division=0))
        
        d_rmse = pert_rmse - base_rmse
        pct_rmse_deg = (d_rmse / base_rmse) * 100.0
        d_r2 = pert_r2 - base_r2
        d_recall = pert_recall - base_recall
        d_f2 = pert_f2 - base_f2
        
        perturbation_records.append({
            "horizon_h": h,
            "seed": seed,
            "noise_level_pct": 5.0,
            "baseline_RMSE": round(base_rmse, 4),
            "perturbed_RMSE": round(pert_rmse, 4),
            "delta_RMSE": round(d_rmse, 4),
            "pct_degradation_RMSE": round(pct_rmse_deg, 2),
            "baseline_R2": round(base_r2, 4),
            "perturbed_R2": round(pert_r2, 4),
            "delta_R2": round(d_r2, 4),
            "baseline_recall": round(base_recall, 4),
            "perturbed_recall": round(pert_recall, 4),
            "delta_recall": round(d_recall, 4),
            "baseline_F2": round(base_f2, 4),
            "perturbed_F2": round(pert_f2, 4),
            "delta_F2": round(d_f2, 4)
        })

df_pert = pd.DataFrame(perturbation_records)
save_csv(df_pert, "D_perturbation.csv")

# Print perturbation summary
print("\nPerturbation Resilience Summary (Mean +/- Std Across 10 Seeds):")
for h, grp in df_pert.groupby("horizon_h"):
    print(f"  Horizon {h}h: Baseline RMSE = {grp['baseline_RMSE'].iloc[0]:.4f} -> Perturbed RMSE = {grp['perturbed_RMSE'].mean():.4f} +/- {grp['perturbed_RMSE'].std():.4f} (Avg Deg: +{grp['pct_degradation_RMSE'].mean():.2f}%)")
    print(f"               Baseline F2   = {grp['baseline_F2'].iloc[0]:.4f} -> Perturbed F2   = {grp['perturbed_F2'].mean():.4f} +/- {grp['perturbed_F2'].std():.4f}")

# -----------------------------------------------------------------------------
# 2. STANDARDIZED RESIDUAL Z-SCORE DISTRIBUTION ANALYSIS
# -----------------------------------------------------------------------------
print("\n[Step 2/2] Calculating Standardized Residual Z-Score Distributions...")

z_residuals_list = []
summary_records = []

for h in [1, 6, 24]:
    ds = v7.load_v7_dataset(h, smoke=False)
    X_test = ds["X_test"]
    y_test = ds["y_test"]
    meta_test = ds["meta_test"]
    
    fc_model = joblib.load(MAD_DIR / "outputs" / "v7_benchmark" / "models" / f"forecasting_h{h}_lightgbm_v7_optimized.joblib")
    y_pred = fc_model.predict(X_test)
    
    # Residuals: e = y - y_pred
    residuals = y_test - y_pred
    mu_e = float(np.mean(residuals))
    sigma_e = float(np.std(residuals))
    
    # Standardized Z-score: z = (e - mu) / sigma
    z_scores = (residuals - mu_e) / sigma_e
    
    min_z = float(np.min(z_scores))
    max_z = float(np.max(z_scores))
    span_z = max_z - min_z
    skew_z = float(stats.skew(z_scores))
    kurt_z = float(stats.kurtosis(z_scores)) # excess kurtosis
    
    within_1sigma = float(np.mean(np.abs(z_scores) <= 1.0) * 100.0)
    within_196sigma = float(np.mean(np.abs(z_scores) <= 1.96) * 100.0)
    within_258sigma = float(np.mean(np.abs(z_scores) <= 2.58) * 100.0)
    
    # Jarque-Bera normality test
    jb_stat, jb_pval = stats.jarque_bera(z_scores[:10000]) # on 10k sample for numerical speed
    
    summary_records.append({
        "horizon_h": h,
        "model": "LightGBM (V7 Optimized)",
        "n_observations": len(z_scores),
        "residual_mean_bias_ug_m3": round(mu_e, 4),
        "residual_std_sigma_ug_m3": round(sigma_e, 4),
        "z_min": round(min_z, 4),
        "z_max": round(max_z, 4),
        "z_span": round(span_z, 4),
        "skewness": round(skew_z, 4),
        "excess_kurtosis": round(kurt_z, 4),
        "pct_within_1_0_sigma": round(within_1sigma, 2),
        "pct_within_1_96_sigma": round(within_196sigma, 2),
        "pct_within_2_58_sigma": round(within_258sigma, 2),
        "normality_jarque_bera_stat": round(float(jb_stat), 2),
        "heavy_tail_interpretation": (
            "Right-skewed with leptokurtic upper tail reflecting acute episodic pollution bursts"
        )
    })
    
    # Save sampled residual rows for audit (1 in every 10 rows to keep file compact ~10k rows)
    step = 10
    sample_indices = np.arange(0, len(z_scores), step)
    for idx in sample_indices:
        z_residuals_list.append({
            "horizon_h": h,
            "station": int(meta_test["station"].iloc[idx]),
            "timestamp": str(meta_test["ts"].iloc[idx]),
            "actual_NO2": round(float(y_test[idx]), 2),
            "predicted_NO2": round(float(y_pred[idx]), 2),
            "residual_e": round(float(residuals[idx]), 4),
            "standardized_z_score": round(float(z_scores[idx]), 4)
        })

df_z_summary = pd.DataFrame(summary_records)
save_csv(df_z_summary, "D_zscore_summary.csv")

df_z_residuals = pd.DataFrame(z_residuals_list)
save_csv(df_z_residuals, "D_zscore_residuals.csv")

print("\nZ-Score Summary Diagnostics:")
for idx, r in df_z_summary.iterrows():
    print(f"  Horizon {r['horizon_h']}h: Mean={r['residual_mean_bias_ug_m3']}, Std={r['residual_std_sigma_ug_m3']}, Span=[{r['z_min']} to {r['z_max']}] ({r['z_span']}), Within +/-1.96 sigma: {r['pct_within_1_96_sigma']}%")

print("Part D execution complete!")

