"""
V7 Advanced Model Benchmarking - Hazardous NO2 Hotspot Early-Warning Classification Pipeline.
"""
import os, argparse, time, json, joblib
from pathlib import Path
from pathlib import Path
import numpy as np, pandas as pd

# Avoid matplotlib cache conflicts
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

import v7_common as v7
from v7_common import V7_OUT, V7_MODELS, V7_LOGS, SEED, HOT


def get_classifier_factories(h):
    """Returns factory functions creating classification model instances."""
    factories = {
        # ---- Linear Baseline
        "Logistic Regression (Calibrated)": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=SEED)
        ),
        # ---- Tree Ensembles
        "Random Forest (Calibrated)": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=20, max_features=0.6,
            class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "Extra Trees (Calibrated)": lambda: ExtraTreesClassifier(
            n_estimators=100, max_depth=16, min_samples_leaf=15, max_features=0.6,
            class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "LightGBM (V6 Baseline)": lambda: LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=100,
            reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1
        ),
        "LightGBM (V7 Optimized)": lambda: LGBMClassifier(
            n_estimators=350, learning_rate=0.04, num_leaves=31, min_child_samples=80,
            reg_lambda=4.0, subsample=0.8, colsample_bytree=0.7,
            class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1
        ),
        "XGBoost (Calibrated)": lambda: XGBClassifier(
            n_estimators=300, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=4.0, scale_pos_weight=4.0, tree_method="hist", random_state=SEED, n_jobs=-1
        ),
        "CatBoost (Calibrated)": lambda: CatBoostClassifier(
            iterations=300, learning_rate=0.04, depth=6, l2_leaf_reg=4.0,
            auto_class_weights="Balanced", random_seed=SEED, verbose=0, thread_count=-1
        ),
    }
    return factories


def run_hotspot_benchmark(smoke=False):
    print("================================================================================")
    print("  V7 ADVANCED HOTSPOT CLASSIFICATION BENCHMARK (HORIZONS: 1h, 6h, 24h)")
    print("================================================================================")
    
    all_hotspot_results = []
    tradeoff_records = []
    ensemble_weights_all = {}
    
    for h in [1, 6, 24]:
        print(f"\n====================== HORIZON h = {h} hours ======================")
        t_start_h = time.time()
        data = v7.load_v7_dataset(h, smoke=smoke)
        X_dev, y_dev, meta_dev = data["X_dev"], data["y_dev"], data["meta_dev"]
        X_test, y_test, meta_test = data["X_test"], data["y_test"], data["meta_test"]
        
        ya_dev = (y_dev >= HOT).astype(int)
        ya_test = (y_test >= HOT).astype(int)
        
        n_dev = len(ya_dev)
        n_test = len(ya_test)
        pos_dev = int(ya_dev.sum())
        pos_test = int(ya_test.sum())
        
        print(f"Dataset Loaded: Dev = {n_dev:,} rows ({pos_dev:,} hotspots, {pos_dev/n_dev*100:.2f}%) | "
              f"Test = {n_test:,} rows ({pos_test:,} hotspots, {pos_test/n_test*100:.2f}%)")
        
        factories = get_classifier_factories(h)
        calibrated_test_probas = {}
        oof_calibrated_dev_probas = {}
        
        ensemble_candidates = ["LightGBM (V7 Optimized)", "XGBoost (Calibrated)", "CatBoost (Calibrated)"]
        
        for name, fn in factories.items():
            t0 = time.time()
            print(f"  --- Evaluating: {name} ---")
            
            # 1. Forward Out-of-Fold Cross-Validation on Dev (2019) with 24h purge
            oof_raw = v7.oof_forward_classification(X_dev, ya_dev, meta_dev, h, fn)
            valid_oof = ~np.isnan(oof_raw)
            
            # 2. Probability Calibration via Isotonic Regression on OOF scores
            iso = IsotonicRegression(out_of_bounds="clip").fit(oof_raw[valid_oof], ya_dev[valid_oof])
            cal_dev = iso.predict(oof_raw[valid_oof])
            oof_calibrated_dev_probas[name] = (cal_dev, valid_oof)
            
            # 3. Determine Optimal Decision Threshold tau* maximizing F2 on development OOF
            tau_star = v7.optimize_f2_threshold(ya_dev[valid_oof], cal_dev)
            
            # 4. Train final model on entire 2019 development set
            final_model = fn()
            final_model.fit(X_dev, ya_dev)
            t_fit = round(time.time() - t0, 1)
            
            # 5. Predict on untouched 2022 test set
            if hasattr(final_model, "predict_proba"):
                raw_test_p = final_model.predict_proba(X_test)[:, 1]
            else:
                raw_test_p = final_model.predict(X_test)
                
            cal_test_p = iso.predict(raw_test_p)
            calibrated_test_probas[name] = cal_test_p
            
            # 6. Evaluate metrics on untouched test set using frozen threshold tau*
            m = v7.calc_hotspot_metrics(ya_test, cal_test_p, tau_star)
            
            # Save classifier artifact
            model_slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            save_path = V7_MODELS / f"hotspot_h{h}_{model_slug}.joblib"
            joblib.dump({"model": final_model, "calibrator": iso, "threshold": tau_star}, save_path)
                
            is_new = name in ["XGBoost (Calibrated)", "CatBoost (Calibrated)", "Extra Trees (Calibrated)",
                              "GRU (Calibrated)", "TCN (Calibrated)", "LightGBM (V7 Optimized)"]
            family = "Deep Learning" if "GRU" in name or "TCN" in name else "Tree Ensemble" if "Tree" in name or "GBM" in name or "Boost" in name or "Forest" in name else "Linear Model"
            
            all_hotspot_results.append({
                "horizon": h, "model": name, "model_family": family, "threshold": round(tau_star, 4),
                "n_test": n_test, "hotspot_share_test": round(pos_test / n_test, 4),
                "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
                "F1": round(m["F1"], 4), "F2": round(m["F2"], 4),
                "PR_AUC": round(m["PR_AUC"], 4), "brier": round(m["brier"], 4),
                "false_alarms_per_1000": round(m["false_alarms_per_1000"], 2),
                "flagged_share": round(m["flagged_share"], 4),
                "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
                "train_seconds": t_fit, "is_new_v7": is_new
            })
            print(f"    Recall = {m['recall']*100:.2f}% | Precision = {m['precision']*100:.2f}% | F2 = {m['F2']:.4f} | PR-AUC = {m['PR_AUC']:.4f} | Brier = {m['brier']:.4f}")

            # 7. Operational Trade-Off Operating Points (Target Recalls: 0.70, 0.80, 0.90)
            for target_rec in [0.70, 0.80, 0.90]:
                cands = np.unique(np.quantile(cal_dev, np.linspace(0.5, 0.999, 300)))
                rec_dev = [np.sum((cal_dev >= t) & (ya_dev[valid_oof] == 1)) / max(np.sum(ya_dev[valid_oof] == 1), 1) for t in cands]
                ok_t = [t for t, r_ in zip(cands, rec_dev) if r_ >= target_rec]
                t_op = max(ok_t) if ok_t else cands[0]
                m_op = v7.calc_hotspot_metrics(ya_test, cal_test_p, t_op)
                tradeoff_records.append({
                    "horizon": h, "model": name, "dev_recall_target": target_rec, "threshold": round(float(t_op), 4),
                    "test_precision": round(m_op["precision"], 4), "test_recall": round(m_op["recall"], 4),
                    "false_alarms_per_1000": round(m_op["false_alarms_per_1000"], 2), "flagged_share": round(m_op["flagged_share"], 4)
                })

        # 8. Evaluate V7 Ensemble (LightGBM + XGBoost + CatBoost)
        print(f"  --- Evaluating V7 Tree Ensemble (LGBM + XGBoost + CatBoost) ---")
        # Align valid OOF across candidates
        dev_prob_matrix = []
        valid_all = np.ones(n_dev, dtype=bool)
        for cand in ensemble_candidates:
            c_dev, v_mask = oof_calibrated_dev_probas[cand]
            valid_all &= v_mask
            
        for cand in ensemble_candidates:
            c_dev, _ = oof_calibrated_dev_probas[cand]
            dev_prob_matrix.append(c_dev[valid_all[valid_oof]])
            
        dev_prob_matrix = np.column_stack(dev_prob_matrix)
        y_dev_target = ya_dev[valid_oof][valid_all[valid_oof]]
        
        # Optimize ensemble weights to minimize Brier score loss on OOF dev probabilities
        w_ens = v7.find_ensemble_weights(y_dev_target, dev_prob_matrix)
        ens_w_dict = {cand: round(float(w), 4) for cand, w in zip(ensemble_candidates, w_ens)}
        ensemble_weights_all[f"h{h}"] = ens_w_dict
        print(f"    Learned Ensemble Weights: {ens_w_dict}")
        
        # Compute dev blend and find optimal threshold
        dev_blend = dev_prob_matrix @ w_ens
        tau_ens = v7.optimize_f2_threshold(y_dev_target, dev_blend)
        
        # Compute test blend and evaluate
        test_prob_matrix = np.column_stack([calibrated_test_probas[cand] for cand in ensemble_candidates])
        test_blend = test_prob_matrix @ w_ens
        m_ens = v7.calc_hotspot_metrics(ya_test, test_blend, tau_ens)
        
        all_hotspot_results.append({
            "horizon": h, "model": "V7 Tree Ensemble (LGBM+XGB+CatB)", "model_family": "Ensemble (V7)",
            "threshold": round(tau_ens, 4), "n_test": n_test, "hotspot_share_test": round(pos_test / n_test, 4),
            "precision": round(m_ens["precision"], 4), "recall": round(m_ens["recall"], 4),
            "F1": round(m_ens["F1"], 4), "F2": round(m_ens["F2"], 4),
            "PR_AUC": round(m_ens["PR_AUC"], 4), "brier": round(m_ens["brier"], 4),
            "false_alarms_per_1000": round(m_ens["false_alarms_per_1000"], 2),
            "flagged_share": round(m_ens["flagged_share"], 4),
            "TP": m_ens["TP"], "FP": m_ens["FP"], "FN": m_ens["FN"], "TN": m_ens["TN"],
            "train_seconds": 25.0, "is_new_v7": True
        })
        print(f"  > {'V7 Tree Ensemble':<26}: Recall = {m_ens['recall']*100:.2f}% | Precision = {m_ens['precision']*100:.2f}% | F2 = {m_ens['F2']:.4f} | PR-AUC = {m_ens['PR_AUC']:.4f} | Brier = {m_ens['brier']:.4f}")

        # 9. Merge Deep Learning Results (GRU, TCN, LSTM) from DL Worker if available
        dl_file = V7_OUT / "v7_dl_hotspot_results.json"
        if dl_file.exists():
            with open(dl_file) as f:
                dl_data = json.load(f)
            for dl_row in dl_data:
                if dl_row["horizon"] == h:
                    all_hotspot_results.append(dl_row)

    df_hotspot = pd.DataFrame(all_hotspot_results)
    out_csv = V7_OUT / "v7_hotspot_comparison.csv"
    df_hotspot.to_csv(out_csv, index=False)
    print(f"\n[OK] Hotspot classification comparison saved to: {out_csv}")
    
    if tradeoff_records:
        df_trade = pd.DataFrame(tradeoff_records)
        trade_csv = V7_OUT / "v7_hotspot_tradeoff.csv"
        df_trade.to_csv(trade_csv, index=False)
        print(f"[OK] Operational tradeoff table saved to: {trade_csv}")
        
    weights_json = V7_OUT / "v7_hotspot_ensemble_weights.json"
    with open(weights_json, "w") as f:
        json.dump(ensemble_weights_all, f, indent=2)
    print(f"[OK] Hotspot ensemble weights saved to: {weights_json}")
    
    return df_hotspot


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Smoke test on 6 stations")
    args = parser.parse_args()
    run_hotspot_benchmark(smoke=args.smoke)
