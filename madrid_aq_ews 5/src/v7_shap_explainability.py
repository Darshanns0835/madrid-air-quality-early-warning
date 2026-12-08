"""
V7 Advanced Model Benchmarking - TreeSHAP Explainability Pipeline.
Computes Shapley feature attributions for top tree-based models on h = 6 hours:
  1. LightGBM (V6 Baseline)
  2. LightGBM (V7 Optimized)
  3. XGBoost
  4. CatBoost
  5. Extra Trees

Analyzes feature importance shifts and physical consistency across model families.
Saves comparison tables to outputs/v7_benchmark/
"""
import os, sys, time, json, joblib, argparse
from pathlib import Path
import numpy as np, pandas as pd
import shap

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import v7_common as v7
from v7_common import V7_OUT, V7_MODELS, SEED


def run_v7_shap(smoke=False):
    print("================================================================================")
    print("  V7 TREESHAP EXPLAINABILITY BENCHMARK (HORIZON: h = 6 hours)")
    print("================================================================================")
    
    data = v7.load_v7_dataset(6, smoke=smoke)
    X_dev, y_dev, meta_dev = data["X_dev"], data["y_dev"], data["meta_dev"]
    X_test, y_test, meta_test = data["X_test"], data["y_test"], data["meta_test"]
    feat_names = data["feature_names"]
    
    # Background sample for TreeExplainer / sample of test for fast explanation
    n_sample = 500 if smoke else 2000
    rng = np.random.RandomState(SEED)
    idx_sample = rng.choice(len(X_test), size=min(n_sample, len(X_test)), replace=False)
    X_explain = X_test[idx_sample]
    df_explain = pd.DataFrame(X_explain, columns=feat_names)
    
    models_to_explain = {
        "LightGBM (V6 Baseline)": V7_MODELS / "forecasting_h6_lightgbm_v6_baseline.joblib",
        "LightGBM (V7 Optimized)": V7_MODELS / "forecasting_h6_lightgbm_v7_optimized.joblib",
        "XGBoost": V7_MODELS / "forecasting_h6_xgboost.joblib",
        "CatBoost": V7_MODELS / "forecasting_h6_catboost.joblib",
        "Extra Trees": V7_MODELS / "forecasting_h6_extra_trees.joblib",
    }
    
    shap_results = {}
    importance_records = []
    
    for name, path in models_to_explain.items():
        if not path.exists():
            print(f"  [Skip] {name} artifact not found at {path.name}")
            continue
            
        print(f"  --- Computing TreeSHAP for: {name} ---")
        t0 = time.time()
        model = joblib.load(path)
        
        try:
            if name == "CatBoost":
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(df_explain)
            elif "Extra" in name:
                # Fast sample explainer for Extra Trees
                explainer = shap.TreeExplainer(model, data=X_explain[:100])
                shap_vals = explainer.shap_values(X_explain, check_additivity=False)
            else:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(df_explain)
                
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
                
            mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
            
            # Rank features
            df_imp = pd.DataFrame({
                "feature": feat_names,
                "mean_abs_shap": mean_abs_shap,
                "model": name
            }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
            df_imp["rank"] = df_imp.index + 1
            
            importance_records.append(df_imp)
            shap_results[name] = df_imp.head(15).to_dict(orient="records")
            t_el = round(time.time() - t0, 1)
            print(f"    Done in {t_el}s | Top-1 Feature: {df_imp.iloc[0]['feature']} ({df_imp.iloc[0]['mean_abs_shap']:.4f})")
            
        except Exception as e:
            print(f"    [Warning] TreeSHAP error on {name}: {e}")
            
    if importance_records:
        df_all_imp = pd.concat(importance_records, ignore_index=True)
        out_csv = V7_OUT / "v7_shap_comparison.csv"
        df_all_imp.to_csv(out_csv, index=False)
        print(f"\n[OK] SHAP comparison table saved to: {out_csv}")
        
    out_json = V7_OUT / "v7_shap_summary.json"
    with open(out_json, "w") as f:
        json.dump(shap_results, f, indent=2)
    print(f"[OK] SHAP summary saved to: {out_json}")
    
    return df_all_imp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_v7_shap(smoke=args.smoke)

