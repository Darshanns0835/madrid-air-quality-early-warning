"""Explainability: SHAP (needs `shap` + `lightgbm`); permutation importance as fallback.
Also compares what drives pollution before / during / after the COVID lockdown."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import config as cfg


def regimes(index):
    a, b = pd.Timestamp(cfg.LOCKDOWN[0]), pd.Timestamp(cfg.LOCKDOWN[1])
    return {"pre_lockdown": index < a, "lockdown": (index >= a) & (index <= b),
            "post_lockdown": index > b}


def explain(model, X_all, X_te, y_te, out_dir, fig_dir):
    try:
        import shap
        from lightgbm import LGBMRegressor
        use_shap = isinstance(model, LGBMRegressor)
    except ImportError:
        use_shap = False

    if use_shap:
        sv = shap.TreeExplainer(model).shap_values(X_te)
        shap.summary_plot(sv, X_te, show=False, max_display=15)
        plt.tight_layout(); plt.savefig(fig_dir / "shap_beeswarm.png", dpi=150); plt.close()
        shap.summary_plot(sv, X_te, plot_type="bar", show=False, max_display=15)
        plt.tight_layout(); plt.savefig(fig_dir / "shap_bar.png", dpi=150); plt.close()
        pd.DataFrame({"feature": X_te.columns, "mean_abs_shap": np.abs(sv).mean(0)}) \
            .sort_values("mean_abs_shap", ascending=False).to_csv(out_dir / "shap_importance_test.csv", index=False)
        # regime comparison: explanatory (in-sample) analysis on ALL days, not an evaluation
        sv_all = shap.TreeExplainer(model).shap_values(X_all)
        rows = {}
        for name, mask in regimes(X_all.index).items():
            if mask.sum() > 0:
                rows[name] = np.abs(sv_all[mask]).mean(0)
        reg = pd.DataFrame(rows, index=X_all.columns)
        reg.sort_values(reg.columns[0], ascending=False).to_csv(out_dir / "shap_by_lockdown_regime.csv")
        print("[info] SHAP done (beeswarm, bar, lockdown-regime table saved)")
    else:
        print("[warn] shap/lightgbm not available -> using permutation importance instead")
        r = permutation_importance(model, X_te, y_te, n_repeats=10, random_state=cfg.SEED,
                                   scoring="neg_root_mean_squared_error")
        imp = pd.DataFrame({"feature": X_te.columns, "importance": r.importances_mean}) \
            .sort_values("importance", ascending=False)
        imp.to_csv(out_dir / "permutation_importance_test.csv", index=False)
        top = imp.head(15)[::-1]
        plt.figure(figsize=(7, 5)); plt.barh(top.feature, top.importance)
        plt.xlabel("Increase in RMSE when shuffled"); plt.title("Permutation importance (test)")
        plt.tight_layout(); plt.savefig(fig_dir / "permutation_importance.png", dpi=150); plt.close()
