"""
V7 Advanced Model Benchmarking - Common Utilities.
Provides:
- Data pipeline with strict zero-leakage temporal isolation (preserving V6 blocks).
- Forward out-of-fold cross-validation with 24-hour temporal purging.
- Out-of-fold Isotonic probability calibration & F2 threshold optimization.
- Paired day-block bootstrap confidence intervals.
- Constrained ensemble optimization (LightGBM + XGBoost + CatBoost).
"""
import os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as cfg
import r2_improvement as r2
from v6_leakfree import block_features, get_xy, load_pool

HOT = 80.0
BETA = 2.0
SEED = cfg.SEED
V7_OUT = ROOT / "outputs" / "v7_benchmark"
V7_MODELS = V7_OUT / "models"
V7_LOGS = V7_OUT / "logs"

V7_OUT.mkdir(parents=True, exist_ok=True)
V7_MODELS.mkdir(parents=True, exist_ok=True)
V7_LOGS.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# DATA LOADER & LEAK-FREE SPLITTER
# ==============================================================================
def load_v7_dataset(h, smoke=False):
    """
    Loads features and labels for horizon h with strict temporal isolation.
    Uses 2019 for development and 2022 as untouched holdout test set.
    """
    r2.SMOKE = smoke
    P = load_pool([2019, 2022], stations=6 if smoke else None)
    Xb, y, meta = get_xy(P, h)
    B, _ = block_features(P, h)
    
    # Load winning block configuration from V6 registry
    reg = r2.load_registry().get(f"h{h}", {})
    blocks = reg.get("blocks", [])
    _, bc = block_features(P, h)
    
    cols = list(Xb.columns) + sum([bc[b] for b in blocks], [])
    X = pd.concat([Xb, B.loc[Xb.index]], axis=1)[cols]
    
    dev_mask = (meta.year == 2019).values
    test_mask = (meta.year == 2022).values
    
    feature_names = list(X.columns)
    
    return {
        "X_dev": X[dev_mask].values,
        "y_dev": y[dev_mask].values,
        "meta_dev": meta[dev_mask].reset_index(drop=True),
        "X_test": X[test_mask].values,
        "y_test": y[test_mask].values,
        "meta_test": meta[test_mask].reset_index(drop=True),
        "feature_names": feature_names,
        "h": h
    }


# ==============================================================================
# EVALUATION METRICS
# ==============================================================================
def calc_regression_metrics(y_true, y_pred):
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def fbeta(y_true, y_pred, beta=BETA):
    tp = np.sum(y_pred & (y_true == 1))
    fp = np.sum(y_pred & (y_true == 0))
    fn = np.sum(~y_pred & (y_true == 1))
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    if p + r == 0:
        return 0.0
    return float((1 + beta ** 2) * p * r / (beta ** 2 * p + r))


def calc_hotspot_metrics(y_true, probas, threshold):
    pred = probas >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    f2 = fbeta(y_true, pred, beta=BETA)
    pr_auc = float(average_precision_score(y_true, probas))
    brier = float(brier_score_loss(y_true, probas))
    fa_per_1000 = float(1000.0 * fp / len(y_true))
    flagged_share = float(np.mean(pred))
    
    return {
        "threshold": float(threshold),
        "precision": float(p),
        "recall": float(r),
        "F1": float(f1),
        "F2": float(f2),
        "PR_AUC": pr_auc,
        "brier": brier,
        "false_alarms_per_1000": fa_per_1000,
        "flagged_share": flagged_share,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn)
    }


def paired_bootstrap_ci(y_true, pred_base, pred_new, meta, n_boot=1000):
    """Paired day-block bootstrap confidence interval for difference in RMSE."""
    days = meta.ts.dt.floor("D").values
    base_sq = (pred_base - y_true) ** 2
    new_sq = (pred_new - y_true) ** 2
    
    df_days = pd.DataFrame({"day": days, "base_sq": base_sq, "new_sq": new_sq})
    day_grp = df_days.groupby("day").mean()
    day_base = day_grp["base_sq"].values
    day_new = day_grp["new_sq"].values
    
    rng = np.random.RandomState(SEED)
    d_rmse = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(day_base), size=len(day_base))
        r_base = np.sqrt(np.mean(day_base[idx]))
        r_new = np.sqrt(np.mean(day_new[idx]))
        d_rmse.append(r_new - r_base)
        
    ci_lo = float(np.percentile(d_rmse, 2.5))
    ci_hi = float(np.percentile(d_rmse, 97.5))
    point_diff = float(np.sqrt(np.mean(new_sq)) - np.sqrt(np.mean(base_sq)))
    return point_diff, ci_lo, ci_hi


# ==============================================================================
# FORWARD TEMPORAL OOF PREDICTIONS & CALIBRATION
# ==============================================================================
def oof_forward_regression(X_dev, y_dev, meta_dev, h, model_fn):
    """Month-by-month expanding window forward validation with 24h purge buffer."""
    ts = meta_dev.ts
    mon = ts.dt.month.values
    out = np.full(len(X_dev), np.nan)
    months = sorted(set(mon))
    
    for j in range(1, len(months)):
        va = mon == months[j]
        tr = ((ts + pd.Timedelta(hours=h)) < ts[va].min()).values
        if tr.sum() < 1000:
            continue
        model = model_fn()
        model.fit(X_dev[tr], y_dev[tr])
        out[va] = model.predict(X_dev[va])
        
    return out


def oof_forward_classification(X_dev, ya_dev, meta_dev, h, model_fn):
    """Month-by-month expanding forward validation for probabilities with 24h purge."""
    ts = meta_dev.ts
    mon = ts.dt.month.values
    out = np.full(len(X_dev), np.nan)
    months = sorted(set(mon))
    
    for j in range(1, len(months)):
        va = mon == months[j]
        tr = ((ts + pd.Timedelta(hours=h)) < ts[va].min()).values
        if tr.sum() < 1000:
            continue
        model = model_fn()
        model.fit(X_dev[tr], ya_dev[tr])
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(X_dev[va])[:, 1]
        else:
            p = model.predict(X_dev[va])
        out[va] = p
        
    return out


def optimize_f2_threshold(y_true, probas):
    """Finds decision threshold maximizing F2 score on development out-of-fold scores."""
    cands = np.unique(np.quantile(probas, np.linspace(0.5, 0.999, 300)))
    scores = [fbeta(y_true, probas >= t, beta=BETA) for t in cands]
    best_idx = int(np.argmax(scores))
    return float(cands[best_idx])


# ==============================================================================
# ENSEMBLE WEIGHT OPTIMIZER (CONSTRAINED LEAST SQUARES)
# ==============================================================================
def find_ensemble_weights(y_true, pred_matrix):
    """
    Finds optimal weights [w1, w2, ..., wk] s.t. w_i >= 0 and sum(w_i) = 1
    to minimize MSE on development out-of-fold predictions.
    """
    k = pred_matrix.shape[1]
    
    def loss(w):
        blend = pred_matrix @ w
        return np.mean((blend - y_true) ** 2)
        
    init_w = np.ones(k) / k
    bounds = [(0.0, 1.0) for _ in range(k)]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    
    res = minimize(loss, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    return res.x
