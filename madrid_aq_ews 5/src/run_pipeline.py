"""
Main pipeline (Stage 1): explainable early-warning for urban air quality in Madrid.

    python src/run_pipeline.py                  # everything, next-day PM2.5
    python src/run_pipeline.py --horizon 2      # 2-day-ahead
    python src/run_pipeline.py --target nitrogen_dioxide --threshold 25
    python src/run_pipeline.py --skip-lstm      # faster, no PyTorch needed

What it does, per feature set (pollutant-only / +observed weather / +forecast weather):
  1. builds leakage-free features, strict chronological split (train<=2022, val=2023, test>=2024)
  2. regression: Persistence, Ridge, Random Forest, LightGBM, LSTM  -> MAE / RMSE / R2
  3. early warning: (a) alerts derived from the regression models,
                    (b) dedicated classifiers (Logistic, RF, LightGBM)
     alert thresholds are chosen on the VALIDATION set (F2: recall-weighted)
  4. SHAP explainability + COVID-lockdown regime comparison, Isolation Forest anomalies
Results go to outputs/ and outputs/figures/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from anomaly import detect
from data_loader import load_air, load_weather, merge
from evaluate import alert_metrics, best_threshold, reg_metrics
from explain import explain
from features import FEATURE_SETS, build_features, chrono_split, sequence_columns
from lstm_model import LSTMRegressor, make_sequences, torch_available
from models import CLF_SPECS, GBM_NAME, HAS_LGBM, REG_SPECS, tune
from plots import plot_ablation, plot_forecast, plot_pr


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=cfg.HORIZON)
    ap.add_argument("--target", default=cfg.TARGET)
    ap.add_argument("--threshold", type=float, default=cfg.ALERT_THRESHOLD)
    ap.add_argument("--feature-sets", nargs="*", default=None, choices=FEATURE_SETS)
    ap.add_argument("--skip-lstm", action="store_true")
    return ap.parse_args()


def lstm_predictions(df, X, y, static_cols, fs, tr, va, te):
    scols = sequence_columns(df, fs)
    seq = df[scols].copy()
    doy = df.index.dayofyear.values
    seq["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    seq["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    S = seq.interpolate().bfill().ffill().values
    fit_rows = df.index <= pd.Timestamp(cfg.TRAIN_END)          # scale with TRAIN stats only
    S = ((S - S[fit_rows].mean(0)) / (S[fit_rows].std(0) + 1e-8)).astype("float32")
    Sq = make_sequences(S, df.index.get_indexer(X.index))
    St = X[static_cols].values.astype("float64")
    m = LSTMRegressor().fit(Sq[tr], St[tr], y[tr].values, Sq[va], St[va], y[va].values)
    print(f"      LSTM trained ({m.epochs_run} epochs)")
    return m.predict(Sq[va], St[va]), m.predict(Sq[te], St[te])


def main():
    args = parse_args()
    cfg.OUT.mkdir(exist_ok=True, parents=True)
    cfg.FIG.mkdir(exist_ok=True, parents=True)
    h, target, thr = args.horizon, args.target, args.threshold
    print(f"=== target={target}  horizon={h} day(s)  alert threshold={thr} ug/m3 ===")
    if not HAS_LGBM:
        print("[warn] lightgbm not installed -> using HistGradientBoosting as stand-in "
              "(pip install lightgbm shap torch for the full run)")

    air = load_air()
    wx = load_weather()
    df = merge(air, wx)
    sets = [s for s in FEATURE_SETS if s == "pollutant" or wx is not None]
    if args.feature_sets:
        sets = [s for s in args.feature_sets if s in sets]

    reg_rows, alert_rows, fitted, Xs, params = [], [], {}, {}, {}
    last = {}
    for fs in sets:
        print(f"\n--- feature set: {fs} ---")
        X, y, static_cols = build_features(df, h, fs, target)
        ya = (y > thr).astype(int)
        tr, va, te = chrono_split(X.index)
        Xtr, Xva, Xte = X[tr], X[va], X[te]
        ytr, yva, yte = y[tr], y[va], y[te]
        yatr, yava, yate = ya[tr], ya[va], ya[te]
        print(f"    train={tr.sum()}  val={va.sum()}  test={te.sum()}  features={X.shape[1]}  "
              f"alert days: train {yatr.mean():.1%} val {yava.mean():.1%} test {yate.mean():.1%}")
        Xs[fs] = X

        pv, pt = {}, {}
        pv["Persistence"] = Xva[f"{target}_lag0"].values
        pt["Persistence"] = Xte[f"{target}_lag0"].values
        for name, (builder, grid) in REG_SPECS.items():
            m, p = tune(builder, grid, Xtr, ytr, Xva, yva, "reg")
            pv[name], pt[name] = m.predict(Xva), m.predict(Xte)
            fitted[(fs, name)], params[f"{fs}|{name}|reg"] = m, p
            print(f"    {name:28s} best params {p}")
        if not args.skip_lstm and torch_available():
            pv["LSTM"], pt["LSTM"] = lstm_predictions(df, X, y, static_cols, fs, tr, va, te)
        elif not args.skip_lstm:
            print("    [warn] PyTorch not installed -> LSTM skipped (pip install torch)")

        for name in pt:
            reg_rows.append({"feature_set": fs, "model": name, **reg_metrics(yte, pt[name])})
            t = thr if name == "Persistence" else best_threshold(yava, pv[name], default=thr)
            alert_rows.append({"feature_set": fs, "model": name, "method": "regression->alert",
                               **alert_metrics(yate, pt[name], t)})

        probs = {}
        for name, (builder, grid) in CLF_SPECS.items():
            m, p = tune(builder, grid, Xtr, yatr, Xva, yava, "clf")
            t = best_threshold(yava, m.predict_proba(Xva)[:, 1], default=0.5)
            probs[name] = m.predict_proba(Xte)[:, 1]
            alert_rows.append({"feature_set": fs, "model": name, "method": "classifier",
                               **alert_metrics(yate, probs[name], t)})
            params[f"{fs}|{name}|clf"] = p
        last = dict(fs=fs, yte=yte, yate=yate, pt=pt, probs=probs, Xte=Xte)

        plot_forecast(Xte.index, yte, {k: v for k, v in pt.items() if k in ("Persistence", GBM_NAME, "LSTM")},
                      thr, cfg.FIG / f"forecast_{fs}.png", f"{target}: {h}-day-ahead forecast, test period ({fs})")
        plot_pr(yate, probs, cfg.FIG / f"pr_curve_{fs}.png", f"Early-warning PR curve ({fs})")
        pd.DataFrame({"actual": yte, **{k: v for k, v in pt.items()}}, index=Xte.index) \
            .to_csv(cfg.OUT / f"predictions_{fs}.csv")

    reg_df, alert_df = pd.DataFrame(reg_rows), pd.DataFrame(alert_rows)
    reg_df.round(4).to_csv(cfg.OUT / "results_regression.csv", index=False)
    alert_df.round(4).to_csv(cfg.OUT / "results_early_warning.csv", index=False)
    (cfg.OUT / "best_params.json").write_text(json.dumps(params, indent=2, default=str))
    plot_ablation(reg_df, cfg.FIG / "ablation_rmse.png")

    # explainability on the richest feature set that was run
    explain(fitted[(last["fs"], GBM_NAME)], Xs[last["fs"]], last["Xte"], last["yte"], cfg.OUT, cfg.FIG)
    detect(df, cfg.OUT, cfg.FIG)

    pd.set_option("display.width", 200)
    print("\n================ TEST RESULTS: regression ================")
    print(reg_df.round(3).to_string(index=False))
    print("\n================ TEST RESULTS: early warning (best rows by F2) ================")
    print(alert_df.sort_values("F2", ascending=False)
          [["feature_set", "model", "method", "precision", "recall", "F1", "F2", "PR_AUC"]]
          .head(12).round(3).to_string(index=False))
    print(f"\nAll files saved in: {cfg.OUT}")


if __name__ == "__main__":
    main()
