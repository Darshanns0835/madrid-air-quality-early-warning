"""Metrics: regression (MAE/RMSE/R2) and early-warning (precision/recall/F1/F2/AUC)."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, fbeta_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)


def reg_metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p)}


def best_threshold(y_true, score, beta=2.0, default=None):
    """Pick the alert threshold on the VALIDATION set by maximising F-beta.
    beta=2 weights recall twice as much as precision: missing a pollution event is
    worse than a false alarm."""
    y_true = np.asarray(y_true)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return default if default is not None else float(np.median(score))
    cands = np.unique(np.quantile(score, np.linspace(0.02, 0.98, 97)))
    return float(max(cands, key=lambda t: fbeta_score(y_true, score >= t, beta=beta,
                                                      zero_division=0)))


def alert_metrics(y_true, score, thr):
    y_true = np.asarray(y_true)
    pred = (np.asarray(score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {"threshold": thr,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred, zero_division=0),
            "F2": fbeta_score(y_true, pred, beta=2, zero_division=0),
            "ROC_AUC": roc_auc_score(y_true, score) if both else np.nan,
            "PR_AUC": average_precision_score(y_true, score) if both else np.nan,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "alert_days_true": int(y_true.sum()), "n_days": len(y_true)}
