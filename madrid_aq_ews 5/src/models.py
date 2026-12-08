"""Model definitions + small validation-set tuning.
LightGBM is used if installed; otherwise scikit-learn's HistGradientBoosting (same family)
is used automatically so the pipeline still runs. The name in the results table tells which."""
import itertools
import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import config as cfg

try:
    import lightgbm  # noqa: F401
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
GBM_NAME = "LightGBM" if HAS_LGBM else "HistGB (LightGBM fallback)"


def gbm_regressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, reg_lambda=0.0):
    if HAS_LGBM:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=n_estimators, learning_rate=learning_rate,
                             num_leaves=num_leaves, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, min_child_samples=min_child_samples,
                             reg_lambda=reg_lambda, random_state=cfg.SEED, verbose=-1)
    return HistGradientBoostingRegressor(max_iter=n_estimators, learning_rate=learning_rate,
                                         max_leaf_nodes=num_leaves, min_samples_leaf=min_child_samples,
                                         l2_regularization=reg_lambda, random_state=cfg.SEED)


def gbm_classifier(n_estimators=300, learning_rate=0.05, num_leaves=15):
    if HAS_LGBM:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                              num_leaves=num_leaves, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, min_child_samples=20,
                              class_weight="balanced", random_state=cfg.SEED, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=n_estimators, learning_rate=learning_rate,
                                          max_leaf_nodes=num_leaves, class_weight="balanced",
                                          random_state=cfg.SEED)


GBM_GRID = {"n_estimators": [200, 500], "learning_rate": [0.03, 0.06], "num_leaves": [7, 15]}

REG_SPECS = {
    "Linear (Ridge)": (lambda **p: make_pipeline(StandardScaler(), Ridge(**p)),
                       {"alpha": [0.1, 1, 10, 100, 1000]}),
    "Random Forest": (lambda **p: RandomForestRegressor(max_features=0.33, n_jobs=-1,
                                                        random_state=cfg.SEED, **p),
                      {"n_estimators": [200], "min_samples_leaf": [3, 8]}),
    GBM_NAME: (gbm_regressor, GBM_GRID),
}

CLF_SPECS = {
    "Logistic Regression": (lambda **p: make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, **p)),
        {"C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (lambda **p: RandomForestClassifier(
        max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1,
        random_state=cfg.SEED, **p),
        {"n_estimators": [200], "min_samples_leaf": [3, 8]}),
    GBM_NAME: (gbm_classifier, GBM_GRID),
}


def _combos(grid):
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, vals))


def tune(builder, grid, Xtr, ytr, Xva, yva, task="reg"):
    """Fit every grid combination on train, keep the best on validation.
    reg: lowest RMSE.  clf: highest PR-AUC (better than accuracy for rare alerts)."""
    best, best_score, best_params = None, None, None
    for p in _combos(grid):
        m = builder(**p).fit(Xtr, ytr)
        if task == "reg":
            s = -mean_squared_error(yva, m.predict(Xva)) ** 0.5
        else:
            s = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        if best_score is None or s > best_score:
            best, best_score, best_params = m, s, p
    return best, best_params
