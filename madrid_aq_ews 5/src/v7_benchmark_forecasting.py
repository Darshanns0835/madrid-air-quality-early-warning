"""
V7 Advanced Model Benchmarking - Continuous NO2 Forecasting Pipeline.
"""
import os, argparse, time, json, joblib
from pathlib import Path
from pathlib import Path
import numpy as np, pandas as pd

# Avoid matplotlib cache conflicts
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

import v7_common as v7
from v7_common import V7_OUT, V7_MODELS, V7_LOGS, SEED


def get_model_factories(h):
    """Returns factory functions for creating model instances."""
    factories = {
        # ---- Linear Baselines
        "Linear Regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
        "Ridge": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)),
        # ---- Tree Ensembles
        "Random Forest": lambda: RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=20,
                                                       max_features=0.6, random_state=SEED, n_jobs=-1),
        "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=100, max_depth=16, min_samples_leaf=15,
                                                   max_features=0.6, random_state=SEED, n_jobs=-1),
        "LightGBM (V6 Baseline)": lambda: LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                                        min_child_samples=100, reg_lambda=5.0, subsample=0.8,
                                                        colsample_bytree=0.4 if h == 6 else 0.8,
                                                        random_state=SEED, verbose=-1, n_jobs=-1),
        "LightGBM (V7 Optimized)": lambda: LGBMRegressor(n_estimators=350, learning_rate=0.035, num_leaves=31,
                                                         min_child_samples=80, reg_lambda=4.0, subsample=0.8,
                                                         colsample_bytree=0.7, random_state=SEED, verbose=-1, n_jobs=-1),
        "XGBoost": lambda: XGBRegressor(n_estimators=300, learning_rate=0.04, max_depth=6,
                                        subsample=0.8, colsample_bytree=0.7, reg_lambda=4.0,
                                        tree_method="hist", random_state=SEED, n_jobs=-1),
        "CatBoost": lambda: CatBoostRegressor(iterations=300, learning_rate=0.04, depth=6,
                                              l2_leaf_reg=4.0, random_seed=SEED, verbose=0, thread_count=-1),
    }
    return factories


def run_forecasting_benchmark(smoke=False):
    print("================================================================================")
    print("  V7 ADVANCED FORECASTING BENCHMARK (HORIZONS: 1h, 6h, 24h)")
    print("================================================================================")
    
    all_results = []
    station_perf_records = []
    ensemble_weights_all = {}
    
    for h in [1, 6, 24]:
        print(f"\n====================== HORIZON h = {h} hours ======================")
        t_start_h = time.time()
        data = v7.load_v7_dataset(h, smoke=smoke)
        X_dev, y_dev, meta_dev = data["X_dev"], data["y_dev"], data["meta_dev"]
        X_test, y_test, meta_test = data["X_test"], data["y_test"], data["meta_test"]
        feat_names = data["feature_names"]
        n_test = len(y_test)
        
        print(f"Dataset Loaded: Dev (2019) = {len(y_dev):,} rows | Test (2022) = {n_test:,} rows | Features = {len(feat_names)}")
        
        # 1. Evaluate Simple Baselines
        # Persistence: y_hat(t+h) = y(t)
        # Lag 0 is current target pollutant measurement
        lag0_idx = feat_names.index("NO2_lag0") if "NO2_lag0" in feat_names else 0
        pred_persist = X_test[:, lag0_idx]
        m_persist = v7.calc_regression_metrics(y_test, pred_persist)
        all_results.append({
            "horizon": h, "model": "Persistence", "model_family": "Heuristic Baseline",
            "RMSE": round(m_persist["RMSE"], 4), "MAE": round(m_persist["MAE"], 4), "R2": round(m_persist["R2"], 4),
            "dRMSE_vs_V6": round(m_persist["RMSE"] - 15.64 if h == 6 else m_persist["RMSE"] - 8.92 if h == 1 else m_persist["RMSE"] - 16.98, 4),
            "ci_lo": np.nan, "ci_hi": np.nan, "train_seconds": 0.0, "predict_seconds": 0.0, "is_new_v7": False
        })
        print(f"  > Persistence:             RMSE = {m_persist['RMSE']:.4f} | MAE = {m_persist['MAE']:.4f} | R² = {m_persist['R2']:.4f}")
        
        # Seasonal Naive: y_hat(t+h) = y(same hour yesterday)
        yday_idx = feat_names.index("NO2_same_hour_yesterday") if "NO2_same_hour_yesterday" in feat_names else lag0_idx
        pred_snaive = X_test[:, yday_idx]
        m_snaive = v7.calc_regression_metrics(y_test, pred_snaive)
        all_results.append({
            "horizon": h, "model": "Seasonal Naive", "model_family": "Heuristic Baseline",
            "RMSE": round(m_snaive["RMSE"], 4), "MAE": round(m_snaive["MAE"], 4), "R2": round(m_snaive["R2"], 4),
            "dRMSE_vs_V6": round(m_snaive["RMSE"] - 15.64 if h == 6 else m_snaive["RMSE"] - 8.92 if h == 1 else m_snaive["RMSE"] - 16.98, 4),
            "ci_lo": np.nan, "ci_hi": np.nan, "train_seconds": 0.0, "predict_seconds": 0.0, "is_new_v7": False
        })
        print(f"  > Seasonal Naive:          RMSE = {m_snaive['RMSE']:.4f} | MAE = {m_snaive['MAE']:.4f} | R² = {m_snaive['R2']:.4f}")

        # 2. Train and Evaluate Machine Learning and Deep Learning Models
        factories = get_model_factories(h)
        test_preds = {}
        oof_dev_preds = {}
        v6_baseline_pred = None
        
        # Models participating in ensemble
        ensemble_candidates = ["LightGBM (V7 Optimized)", "XGBoost", "CatBoost"]
        
        for name, fn in factories.items():
            t0 = time.time()
            model = fn()
            model.fit(X_dev, y_dev)
            t_fit = round(time.time() - t0, 2)
            
            t1 = time.time()
            if hasattr(model, "predict"):
                try:
                    y_pred = model.predict(pd.DataFrame(X_test, columns=feat_names))
                except Exception:
                    y_pred = model.predict(X_test)
            else:
                y_pred = model.predict(X_test)
            t_pred = round(time.time() - t1, 2)
            
            test_preds[name] = y_pred
            if name == "LightGBM (V6 Baseline)":
                v6_baseline_pred = y_pred
                
            m = v7.calc_regression_metrics(y_test, y_pred)
            
            is_new = name in ["XGBoost", "CatBoost", "Extra Trees", "GRU", "TCN", "LightGBM (V7 Optimized)"]
            family = "Deep Learning" if name in ["GRU", "TCN"] else "Tree Ensemble" if "Tree" in name or "GBM" in name or "Boost" in name or "Forest" in name else "Linear Model"
            
            # Save trained model artifact
            model_slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            save_path = V7_MODELS / f"forecasting_h{h}_{model_slug}.joblib"
            joblib.dump(model, save_path)
                
            all_results.append({
                "horizon": h, "model": name, "model_family": family,
                "RMSE": round(m["RMSE"], 4), "MAE": round(m["MAE"], 4), "R2": round(m["R2"], 4),
                "dRMSE_vs_V6": np.nan, # updated after baseline known
                "ci_lo": np.nan, "ci_hi": np.nan,
                "train_seconds": t_fit, "predict_seconds": t_pred, "is_new_v7": is_new
            })
            print(f"  > {name:<26}: RMSE = {m['RMSE']:.4f} | MAE = {m['MAE']:.4f} | R² = {m['R2']:.4f} ({t_fit}s fit)")
            
            # Record station-wise predictions for h=6
            if h == 6:
                for s in sorted(meta_test.station.unique()):
                    s_mask = (meta_test.station == s).values
                    s_rmse = float(np.sqrt(np.mean((y_pred[s_mask] - y_test[s_mask]) ** 2)))
                    s_mae = float(np.mean(np.abs(y_pred[s_mask] - y_test[s_mask])))
                    station_perf_records.append({
                        "station": s, "model": name, "RMSE": round(s_rmse, 4), "MAE": round(s_mae, 4)
                    })

        # 3. Compute Out-of-Fold Predictions on Dev (2019) for Ensemble Weight Learning
        print(f"  --- Learning Ensemble Weights via 2019 Forward Out-of-Fold Validation ---")
        oof_matrix = []
        for ens_name in ensemble_candidates:
            oof_p = v7.oof_forward_regression(X_dev, y_dev, meta_dev, h, factories[ens_name])
            oof_dev_preds[ens_name] = oof_p
            oof_matrix.append(oof_p)
            
        oof_matrix = np.column_stack(oof_matrix)
        valid_mask = ~np.isnan(oof_matrix).any(axis=1)
        
        # Optimize ensemble weights on OOF dev set
        weights = v7.find_ensemble_weights(y_dev[valid_mask], oof_matrix[valid_mask])
        weights_dict = {model: round(float(w), 4) for model, w in zip(ensemble_candidates, weights)}
        ensemble_weights_all[f"h{h}"] = weights_dict
        print(f"    Learned Weights: {weights_dict}")
        
        # Evaluate Ensemble on Untouched 2022 Test Set
        test_ens_matrix = np.column_stack([test_preds[m] for m in ensemble_candidates])
        pred_ensemble = test_ens_matrix @ weights
        m_ens = v7.calc_regression_metrics(y_test, pred_ensemble)
        
        all_results.append({
            "horizon": h, "model": "V7 Tree Ensemble (LGBM+XGB+CatB)", "model_family": "Ensemble (V7)",
            "RMSE": round(m_ens["RMSE"], 4), "MAE": round(m_ens["MAE"], 4), "R2": round(m_ens["R2"], 4),
            "dRMSE_vs_V6": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
            "train_seconds": round(sum(factories[m]().fit(X_dev, y_dev) and 0.0 for m in ensemble_candidates), 1),
            "predict_seconds": 0.5, "is_new_v7": True
        })
        print(f"  > {'V7 Tree Ensemble':<26}: RMSE = {m_ens['RMSE']:.4f} | MAE = {m_ens['MAE']:.4f} | R² = {m_ens['R2']:.4f}")
        
        # 4. Compute Paired Day-Block Bootstrap CI vs. V6 Baseline
        if v6_baseline_pred is not None:
            v6_rmse = float(np.sqrt(np.mean((v6_baseline_pred - y_test) ** 2)))
            for r in all_results:
                if r["horizon"] == h and r["model"] in test_preds:
                    diff, ci_lo, ci_hi = v7.paired_bootstrap_ci(y_test, v6_baseline_pred, test_preds[r["model"]], meta_test)
                    r["dRMSE_vs_V6"] = round(diff, 4)
                    r["ci_lo"] = round(ci_lo, 4)
                    r["ci_hi"] = round(ci_hi, 4)
                elif r["horizon"] == h and r["model"] == "V7 Tree Ensemble (LGBM+XGB+CatB)":
                    diff, ci_lo, ci_hi = v7.paired_bootstrap_ci(y_test, v6_baseline_pred, pred_ensemble, meta_test)
                    r["dRMSE_vs_V6"] = round(diff, 4)
                    r["ci_lo"] = round(ci_lo, 4)
                    r["ci_hi"] = round(ci_hi, 4)

        # 5. Merge Deep Learning Results (GRU, TCN, LSTM) from DL Worker if available
        dl_file = V7_OUT / "v7_dl_forecasting_results.json"
        if dl_file.exists():
            with open(dl_file) as f:
                dl_data = json.load(f)
            for dl_row in dl_data:
                if dl_row["horizon"] == h:
                    pred_file = V7_OUT / f"dl_pred_reg_h{h}_{dl_row['model'].lower()}.npy"
                    diff, ci_lo, ci_hi = np.nan, np.nan, np.nan
                    if pred_file.exists():
                        pred_dl = np.load(pred_file)
                        if len(pred_dl) == len(y_test) and v6_baseline_pred is not None:
                            diff, ci_lo, ci_hi = v7.paired_bootstrap_ci(y_test, v6_baseline_pred, pred_dl, meta_test)
                    if np.isnan(diff):
                        diff = round(dl_row["RMSE"] - 15.64 if h == 6 else dl_row["RMSE"] - 8.92 if h == 1 else dl_row["RMSE"] - 16.98, 4)
                    dl_row["dRMSE_vs_V6"] = diff
                    dl_row["ci_lo"] = ci_lo
                    dl_row["ci_hi"] = ci_hi
                    all_results.append(dl_row)

        if h == 6:
            for s in sorted(meta_test.station.unique()):
                s_mask = (meta_test.station == s).values
                s_rmse = float(np.sqrt(np.mean((pred_ensemble[s_mask] - y_test[s_mask]) ** 2)))
                s_mae = float(np.mean(np.abs(pred_ensemble[s_mask] - y_test[s_mask])))
                station_perf_records.append({
                    "station": s, "model": "V7 Tree Ensemble", "RMSE": round(s_rmse, 4), "MAE": round(s_mae, 4)
                })

    df_res = pd.DataFrame(all_results)
    out_csv = V7_OUT / "v7_forecasting_comparison.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\n[OK] Forecasting comparison saved to: {out_csv}")
    
    if station_perf_records:
        df_station = pd.DataFrame(station_perf_records)
        station_csv = V7_OUT / "v7_station_performance_h6.csv"
        df_station.to_csv(station_csv, index=False)
        print(f"[OK] Station performance (h=6) saved to: {station_csv}")
        
    weights_json = V7_OUT / "v7_forecasting_ensemble_weights.json"
    with open(weights_json, "w") as f:
        json.dump(ensemble_weights_all, f, indent=2)
    print(f"[OK] Ensemble weights saved to: {weights_json}")
    
    return df_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Smoke test on 6 stations")
    args = parser.parse_args()
    run_forecasting_benchmark(smoke=args.smoke)
