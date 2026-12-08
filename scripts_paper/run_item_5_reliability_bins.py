"""
Script to compute 10-bin calibration reliability data for clean calibrated LightGBM at h=1, 6, 24.
Does not import PyTorch to avoid macOS OpenMP library collision.
"""
import os, sys
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
from pathlib import Path
import numpy as np, pandas as pd
import joblib

ROOT = Path("/Users/darshanns/Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data")
MAD_DIR = ROOT / "madrid_aq_ews 5"
sys.path.insert(0, str(MAD_DIR / "src"))

import v7_common as v7

OUT_DIRS = [ROOT / "PAPER_OUTPUTS", MAD_DIR / "PAPER_OUTPUTS"]

rel_bin_records = []

for h in [1, 6, 24]:
    ds_h = v7.load_v7_dataset(h, smoke=False)
    X_test = ds_h["X_test"]
    y_test = ds_h["y_test"]
    ya_test = (y_test >= 80.0).astype(int)
    
    model_obj = joblib.load(MAD_DIR / "outputs" / "v7_benchmark" / "models" / f"hotspot_h{h}_lightgbm_v7_optimized.joblib")
    X_test_df = pd.DataFrame(X_test, columns=ds_h["feature_names"])
    raw_p = model_obj["model"].predict_proba(X_test_df)[:, 1]
    cal_p = model_obj["calibrator"].predict(raw_p)
    
    # Construct 10 equal probability bins: [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]
    bins = np.linspace(0.0, 1.0, 11)
    for b_idx in range(10):
        b_lo = bins[b_idx]
        b_hi = bins[b_idx + 1]
        if b_idx == 9:
            in_bin = (cal_p >= b_lo) & (cal_p <= b_hi)
        else:
            in_bin = (cal_p >= b_lo) & (cal_p < b_hi)
            
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            mean_pred = float(np.mean(cal_p[in_bin]))
            obs_freq = float(np.mean(ya_test[in_bin]))
        else:
            mean_pred = float((b_lo + b_hi) / 2.0)
            obs_freq = 0.0
            
        rel_bin_records.append({
            "horizon_h": h,
            "bin_index": b_idx + 1,
            "bin_range": f"[{b_lo:.1f}, {b_hi:.1f}]",
            "bin_lower": round(float(b_lo), 2),
            "bin_upper": round(float(b_hi), 2),
            "mean_predicted_probability": round(mean_pred, 4),
            "observed_positive_frequency": round(obs_freq, 4),
            "sample_count": cnt
        })

df_rel_bins = pd.DataFrame(rel_bin_records)
for d in OUT_DIRS:
    df_rel_bins.to_csv(d / "H_reliability_bins_clean.csv", index=False)
print("Saved H_reliability_bins_clean.csv to both PAPER_OUTPUTS folders.")

