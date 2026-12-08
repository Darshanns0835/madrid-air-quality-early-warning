"""
Leak-free hotspot re-evaluation (NO2 >= 80 ug/m3). Development uses 2019 only.
Threshold and calibration are chosen with FORWARD out-of-fold predictions inside 2019 (month blocks).
2022 is read only once, to report the locked configuration.

    python src/hotspot_leakfree.py --horizons 1 6 24 --smoke     # quick test
    python src/hotspot_leakfree.py --horizons 1 6 24             # full run -> outputs/r2_improvement/hotspot/
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as cfg
import r2_improvement as r2
from v6_leakfree import block_features, get_xy, load_pool

HOT, ALPHA = 80.0, 2.0          # F-beta with beta=2: recall counts more than precision
OUT = cfg.OUT / "r2_improvement" / "hotspot"


def fbeta(y, pred, beta=ALPHA):
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def best_threshold(y, score):
    """Threshold maximising F2 on the supplied (development) data only."""
    cands = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 200)))
    scores = [fbeta(y, score >= t) for t in cands]
    return float(cands[int(np.argmax(scores))])


def oof_forward_proba(X, ya, meta, h, mk):
    """Strict forward out-of-fold probabilities for every 2019 row (earliest month is never predicted)."""
    ts = meta.ts; mon = ts.dt.month.values
    out = np.full(len(X), np.nan)
    months = sorted(set(mon))
    for j in range(1, len(months)):
        va = mon == months[j]
        tr = ((ts + pd.Timedelta(hours=h)) < ts[va].min()).values
        if tr.sum() < 1000:
            continue
        m = mk().fit(X[tr], ya[tr])
        out[va] = m.predict_proba(X[va])[:, 1]
    return out


def lgbm_clf():
    if r2.HAS_LGBM:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                              reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              class_weight="balanced", random_state=cfg.SEED, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=cfg.SEED)


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def run(h, smoke):
    r2.SMOKE = smoke
    P = load_pool([2019, 2022], stations=6 if smoke else None)
    Xb, y, meta = get_xy(P, h)
    B, _ = block_features(P, h)
    reg = r2.load_registry().get(f"h{h}", {})
    blocks = reg.get("blocks", [])
    _, bc = block_features(P, h)                      # block name -> list of column names
    cols = list(Xb.columns) + sum([bc[b] for b in blocks], [])
    X = pd.concat([Xb, B.loc[Xb.index]], axis=1)[cols].values
    yv = y.values; ya = (yv >= HOT).astype(int)
    dev = (meta.year == 2019).values
    test = (meta.year == 2022).values
    Xd, yad, md = X[dev], ya[dev], meta[dev].reset_index(drop=True)
    rows, curves = [], {}
    models = {"LightGBM classifier (calibrated)": lgbm_clf, "Logistic regression (calibrated)": logit}
    for name, mk in models.items():
        t0 = time.time()
        oof = oof_forward_proba(Xd, yad, md, h, mk)
        ok = ~np.isnan(oof)
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof[ok], yad[ok])
        cal_dev = iso.predict(oof[ok])
        thr = best_threshold(yad[ok], cal_dev)
        final = mk().fit(Xd, yad)
        p_test = iso.predict(final.predict_proba(X[test])[:, 1])
        yt = ya[test]
        pred = p_test >= thr
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        pre = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        f1 = 2 * pre * rec / max(pre + rec, 1e-12)
        f2 = fbeta(yt, pred)
        pr_auc = average_precision_score(yt, p_test)
        rows.append({"horizon": h, "model": name, "threshold": thr, "n_test": int(yt.size),
                     "hotspot_share_test": float(yt.mean()), "precision": pre, "recall": rec, "F1": f1, "F2": f2,
                     "PR_AUC": pr_auc, "brier": brier_score_loss(yt, p_test),
                     "false_alarms_per_1000": 1000 * fp / yt.size, "flagged_share": float(pred.mean()),
                     "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                     "dev_oof_hotspot_share": float(yad[ok].mean()), "seconds": round(time.time() - t0, 1)})
        pr_, rc_, _ = precision_recall_curve(yt, p_test)
        curves[f"{name.split()[0]}_precision"], curves[f"{name.split()[0]}_recall"] = pr_, rc_
    # recall-targeted operating points chosen on the development OOF scores (for the trade-off table)
    trade = []
    for name, mk in models.items():
        oof = oof_forward_proba(Xd, yad, md, h, mk); ok = ~np.isnan(oof)
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof[ok], yad[ok])
        dev_cal = iso.predict(oof[ok])
        fin = mk().fit(Xd, yad)
        p_test = iso.predict(fin.predict_proba(X[test])[:, 1])
        yt = ya[test]
        for target in (0.7, 0.8, 0.9):
            cand = np.unique(np.quantile(dev_cal, np.linspace(0.5, 0.999, 300)))
            rec_dev = [np.sum((dev_cal >= t) & (yad[ok] == 1)) / max(np.sum(yad[ok] == 1), 1) for t in cand]
            ok_t = [t for t, r_ in zip(cand, rec_dev) if r_ >= target]
            t = max(ok_t) if ok_t else cand[0]
            pred = p_test >= t
            tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
            trade.append({"horizon": h, "model": name, "dev_recall_target": target, "threshold": float(t),
                          "test_precision": tp / max(tp + fp, 1), "test_recall": tp / max(tp + fn, 1),
                          "false_alarms_per_1000": 1000 * fp / yt.size, "flagged_share": float(pred.mean())})
    return pd.DataFrame(rows), pd.DataFrame(trade), curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="*", type=int, default=[1, 6, 24])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== hotspot re-evaluation (leak-free). Thresholds chosen on 2019 forward out-of-fold data only ===")
    for h in a.horizons:
        main_df, trade, curves = run(h, a.smoke)
        main_df.round(4).to_csv(OUT / f"h{h}_hotspot.csv", index=False)
        trade.round(4).to_csv(OUT / f"h{h}_tradeoff.csv", index=False)
        np.savez(OUT / f"h{h}_pr_curves.npz", **curves)
        pd.set_option("display.width", 220)
        print(f"\nhorizon {h} h"); print(main_df.drop(columns=["horizon"]).round(3).to_string(index=False))
        print(trade.drop(columns=["horizon"]).round(3).to_string(index=False))
    print("saved to", OUT)


if __name__ == "__main__":
    main()

