"""
Script to compute all supplemental items requested:
1. Missing data audit on raw Mad_Station_2019.csv and Mad_Station_2022.csv.
2. Clean DL hotspot classification (LSTM, GRU, TCN) with 2019 OOF calibration and threshold selection.
3. 10-bin reliability table for clean calibrated LightGBM at h=1, 6, 24.
"""
import os, sys, json, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, fbeta_score, average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
import joblib

ROOT = Path("/Users/darshanns/Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data")
MAD_DIR = ROOT / "madrid_aq_ews 5"
sys.path.insert(0, str(MAD_DIR / "src"))

from v7_dl_worker import load_dataset, DLModelWrapper
from v6_leakfree import load_pool

OUT_DIRS = [ROOT / "PAPER_OUTPUTS", MAD_DIR / "PAPER_OUTPUTS"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

def save_csv(df, filename):
    for d in OUT_DIRS:
        df.to_csv(d / filename, index=False)
    print(f"Saved {filename} to both PAPER_OUTPUTS folders.")

def save_json(data, filename):
    for d in OUT_DIRS:
        with open(d / filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    print(f"Saved {filename} to both PAPER_OUTPUTS folders.")


# ==============================================================================
# ITEM 1: EXACT MISSING DATA AUDIT FROM RAW ZENODO FILES
# ==============================================================================
print("\n" + "=" * 80)
print("ITEM 1: RAW DATA NO2 MISSINGNESS & INVALID RECORD AUDIT")
print("=" * 80)

raw19_path = MAD_DIR / "data" / "raw" / "zenodo" / "Mad_Station_2019.csv"
raw22_path = MAD_DIR / "data" / "raw" / "zenodo" / "Mad_Station_2022.csv"

df19_raw = pd.read_csv(raw19_path)
df22_raw = pd.read_csv(raw22_path)

n_19 = len(df19_raw)
n_22 = len(df22_raw)
n_tot = n_19 + n_22

miss_19 = int((df19_raw["NO2"] <= 0).sum() + df19_raw["NO2"].isna().sum())
miss_22 = int((df22_raw["NO2"] <= 0).sum() + df22_raw["NO2"].isna().sum())
miss_tot = miss_19 + miss_22

valid_19 = n_19 - miss_19
valid_22 = n_22 - miss_22
valid_tot = n_tot - miss_tot

pct_miss_19 = (miss_19 / n_19) * 100.0
pct_miss_22 = (miss_22 / n_22) * 100.0
pct_miss_tot = (miss_tot / n_tot) * 100.0

print(f"2019 Raw Dataset: {n_19:,} total rows | {miss_19:,} missing/invalid ({pct_miss_19:.4f}%) | {valid_19:,} valid ({100-pct_miss_19:.4f}%)")
print(f"2022 Raw Dataset: {n_22:,} total rows | {miss_22:,} missing/invalid ({pct_miss_22:.4f}%) | {valid_22:,} valid ({100-pct_miss_22:.4f}%)")
print(f"Combined Panels:  {n_tot:,} total rows | {miss_tot:,} missing/invalid ({pct_miss_tot:.4f}%) | {valid_tot:,} valid ({100-pct_miss_tot:.4f}%)")

df_missing_audit = pd.DataFrame([
    {
        "panel_year": "2019 Development Panel",
        "raw_file": "Mad_Station_2019.csv",
        "total_station_hours": n_19,
        "missing_or_invalid_NO2_hours": miss_19,
        "missing_rate_pct": round(pct_miss_19, 4),
        "valid_NO2_hours": valid_19,
        "valid_rate_pct": round(100.0 - pct_miss_19, 4)
    },
    {
        "panel_year": "2022 Evaluation Panel",
        "raw_file": "Mad_Station_2022.csv",
        "total_station_hours": n_22,
        "missing_or_invalid_NO2_hours": miss_22,
        "missing_rate_pct": round(pct_miss_22, 4),
        "valid_NO2_hours": valid_22,
        "valid_rate_pct": round(100.0 - pct_miss_22, 4)
    },
    {
        "panel_year": "Combined Full Dataset (2019 + 2022)",
        "raw_file": "Both Panels Combined",
        "total_station_hours": n_tot,
        "missing_or_invalid_NO2_hours": miss_tot,
        "missing_rate_pct": round(pct_miss_tot, 4),
        "valid_NO2_hours": valid_tot,
        "valid_rate_pct": round(100.0 - pct_miss_tot, 4)
    }
])
save_csv(df_missing_audit, "A_missing_data_audit.csv")


# ==============================================================================
# ITEM 3: RE-RUN DL HOTSPOT CLASSIFIERS WITH STRICT 2019 OOF CALIBRATION & TAU*
# ==============================================================================
print("\n" + "=" * 80)
print("ITEM 3: DEEP LEARNING (GRU, LSTM, TCN) WITH STRICT 2019 OOF CALIBRATION")
print("=" * 80)

def f2_metric(y_true, y_pred):
    tp = np.sum(y_pred & (y_true == 1))
    fp = np.sum(y_pred & (y_true == 0))
    fn = np.sum(~y_pred & (y_true == 1))
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 0.0 if p + r == 0 else (1 + 4.0) * p * r / (4.0 * p + r)

dl_clean_records = []

for h in [1, 6, 24]:
    print(f"\n--- Re-running DL Hotspot Classifiers for Horizon h = {h}h ---")
    X_dev, y_dev, meta_dev, X_test, y_test, meta_test = load_dataset(h, smoke=False)
    ya_dev = (y_dev >= 80.0).astype(int)
    ya_test = (y_test >= 80.0).astype(int)
    n_test = len(y_test)
    
    # Temporal validation split within 2019 to generate OOF probabilities:
    # Train on Jan-Apr 2019 (months 1-4), validate on May-Jun 2019 (months 5-6) with 24h purge buffer
    ts_dev = meta_dev["ts"]
    val_mask = ts_dev.dt.month.isin([5, 6]).values
    train_mask = ((ts_dev + pd.Timedelta(hours=h)) < ts_dev[val_mask].min()).values
    
    X_tr_dev = X_dev[train_mask]
    ya_tr_dev = ya_dev[train_mask]
    
    X_va_dev = X_dev[val_mask]
    ya_va_dev = ya_dev[val_mask]
    
    models = [
        ("GRU", "gru"),
        ("LSTM", "lstm"),
        ("TCN", "tcn")
    ]
    
    for name, m_type in models:
        t0 = time.time()
        # 1. Fit on 2019 Train Split
        clf_val = DLModelWrapper(model_type=m_type, task="classification", hidden_dim=48, lr=1e-3, epochs=4, batch_size=2048)
        clf_val.fit(X_tr_dev, ya_tr_dev)
        raw_p_val = clf_val.predict_proba(X_va_dev)[:, 1]
        
        # 2. Fit Isotonic Calibrator strictly on 2019 Validation predictions
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw_p_val, ya_va_dev)
        cal_p_val = calibrator.predict(raw_p_val)
        
        # 3. Optimize tau* strictly on 2019 calibrated validation probabilities maximizing F2
        threshold_candidates = np.linspace(0.02, 0.60, 200)
        best_f2_val = -1.0
        best_tau_2019 = 0.15
        for t_cand in threshold_candidates:
            f2_cand = f2_metric(ya_va_dev, cal_p_val >= t_cand)
            if f2_cand > best_f2_val:
                best_f2_val = f2_cand
                best_tau_2019 = t_cand
                
        # 4. Now fit final model on entire 2019 dev panel (or use trained model)
        clf_full = DLModelWrapper(model_type=m_type, task="classification", hidden_dim=48, lr=1e-3, epochs=4, batch_size=2048)
        clf_full.fit(X_dev, ya_dev)
        t_fit = round(time.time() - t0, 1)
        
        # 5. Predict on held-out 2022 test set
        raw_p_test = clf_full.predict_proba(X_test)[:, 1]
        cal_p_test = calibrator.predict(raw_p_test)
        
        pred_bin_test = cal_p_test >= best_tau_2019
        
        tn, fp, fn, tp = confusion_matrix(ya_test, pred_bin_test, labels=[0, 1]).ravel()
        p = float(tp / max(tp + fp, 1))
        r = float(tp / max(tp + fn, 1))
        f1 = float(2 * p * r / max(p + r, 1e-12))
        f2 = float(f2_metric(ya_test, pred_bin_test))
        pr_auc = float(average_precision_score(ya_test, cal_p_test))
        brier = float(brier_score_loss(ya_test, cal_p_test))
        fa_per_1000 = float(1000.0 * fp / n_test)
        
        dl_clean_records.append({
            "horizon_h": h,
            "model": f"{name} (Clean 2019 Calibrated)",
            "model_family": "Deep Learning",
            "calibrator_fitted_on": "2019 Development Panel (Temporal OOF Split)",
            "tau_star_fitted_on": "2019 Development Panel (OOF F2 Maximization)",
            "test_evaluation_panel": "2022 Holdout Panel (Jan 1 - Jun 30, 2022)",
            "threshold_tau": round(best_tau_2019, 4),
            "precision_pct": round(p * 100.0, 2),
            "recall_pct": round(r * 100.0, 2),
            "F1": round(f1, 4),
            "F2": round(f2, 4),
            "PR_AUC": round(pr_auc, 4),
            "Brier_Score": round(brier, 4),
            "false_alarms_per_1000": round(fa_per_1000, 2),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "fit_seconds": t_fit
        })
        print(f"  {name} (h={h}h): tau*={best_tau_2019:.4f} | Recall={r*100:.2f}% | Prec={p*100:.2f}% | F2={f2:.4f} | Brier={brier:.4f}")

df_dl_clean = pd.DataFrame(dl_clean_records)
save_csv(df_dl_clean, "C_deep_learning_hotspot_clean.csv")


# ==============================================================================
# ITEM 5: 10-BIN RELIABILITY DIAGRAM DATA FOR CLEAN CALIBRATED PIPELINES
# ==============================================================================
# ITEM 5: 10-BIN CALIBRATION RELIABILITY DATA (h = 1, 6, 24)
# (Delegated to separate process to prevent macOS OpenMP collision with PyTorch)
# ==============================================================================
print("\n" + "=" * 80)
print("ITEM 5: 10-BIN CALIBRATION RELIABILITY DATA (h = 1, 6, 24)")
print("=" * 80)

import subprocess
rel_script = ROOT / "scripts_paper" / "run_item_5_reliability_bins.py"
res = subprocess.run([sys.executable, str(rel_script)], capture_output=True, text=True)
print(res.stdout)
if res.stderr:
    print(res.stderr)
if res.returncode != 0:
    raise RuntimeError(f"run_item_5_reliability_bins failed with code {res.returncode}")

print("\nSupplemental execution complete!")

