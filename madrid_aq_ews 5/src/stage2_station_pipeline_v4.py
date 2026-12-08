"""
Stage 2 MAIN pipeline v4: station-level spatiotemporal NO2 early warning (Zenodo Madrid dataset)

New in v4 (compared with v3)
  * plain Linear Regression (OLS) added next to Ridge; all four requested models are compared:
    Linear Regression, Random Forest, LightGBM, LSTM
  * new input group "weather_fcst": weather at the TARGET hour is added as a stand-in for a weather
    forecast (assumes a perfect forecast; use --fc-noise to test imperfect forecasts)
  * final regression models are refitted on train+validation after tuning (column fit = train+val)
  * regularised LightGBM search space
  * SHAP for both weather_traffic and weather_fcst

Earlier additions (v3)
  * extra baseline: seasonal naive = "same hour yesterday"
  * direct hotspot CLASSIFIERS (LightGBM, Logistic) with probability calibration (isotonic,
    fitted on the validation set) and an F2-tuned alert threshold
  * hotspot definition can be ABSOLUTE (NO2 > --hot ug/m3) or RELATIVE (top --hot-q share of each
    year's station-hours) -> removes the level difference between 2019 and 2022
  * LSTM on the station panel (needs PyTorch)
  * model choice by VALIDATION error is reported (val_RMSE), not by looking at the test set
  * hotspot MAP if data/raw/zenodo/station_coords.csv exists (columns: station,lat,lon ; station = 0..23)
  * every run writes to its own folder: outputs/stage2_station/h<horizon>_<mode>/

Run:
    python src/stage2_station_pipeline_v3.py                                  # 1 h ahead, absolute 80
    python src/stage2_station_pipeline_v3.py --horizon 6
    python src/stage2_station_pipeline_v3.py --horizon 6 --hot-mode relative  # top 10% of each year
    python src/stage2_station_pipeline_v3.py --no-lstm                        # faster

Split: train = 2019 Jan-Apr | validation = 2019 May-Jun | test = all of 2022.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from evaluate import alert_metrics, best_threshold, reg_metrics
from features import holiday_flag
from models import GBM_NAME, HAS_LGBM, gbm_classifier, gbm_regressor
from sklearn.linear_model import LinearRegression
from functools import partial

ZEN = cfg.DATA_RAW / "zenodo"
FILES = {2019: ("Mad_Station_2019.csv", 4344, "2019-01-01"),
         2022: ("Mad_Station_2022.csv", 4343, "2022-01-01")}
N_ST = 24
SETS = ["no_exog", "weather", "traffic", "weather_traffic", "weather_fcst"]
HAS_WX = ("weather", "weather_traffic", "weather_fcst")
HAS_TR = ("traffic", "weather_traffic", "weather_fcst")
FC_NOISE = 0.0                # std of noise added to forecast-weather inputs, as a fraction of each variable's std
WEATHER = ["windSpeed", "wind_u", "wind_v", "Temp", "Humidity", "Pressure", "SolarRad"]
TRAFFIC = ["intensidad", "ocupacion", "carga"]
SEQ = 24                      # LSTM window (hours)


# ----------------------------------------------------------------------------- data
def load_panel(year):
    f, T, start = FILES[year]
    d = pd.read_csv(ZEN / f).iloc[:T * N_ST].copy()
    d = d.drop(columns=[c for c in d.columns if c.startswith("windDir_Categ")] + ["vmed"])
    d["station"] = np.tile(np.arange(N_ST), T)
    d["ts"] = pd.Timestamp(start) + pd.to_timedelta(np.repeat(np.arange(T), N_ST), unit="h")
    d["year"] = year
    d.loc[d.NO2 <= 0, "NO2"] = np.nan
    d.loc[d.Pressure < 850, "Pressure"] = np.nan
    d.loc[d.Humidity <= 0, "Humidity"] = np.nan
    nt = d.groupby("station").intensidad.mean()
    no_traffic = list(nt[nt == 0].index)
    d.loc[d.station.isin(no_traffic), TRAFFIC] = np.nan
    rad = np.deg2rad(d.windDir)
    d["wind_u"], d["wind_v"] = -d.windSpeed * np.sin(rad), -d.windSpeed * np.cos(rad)
    return d, no_traffic


def load_all():
    parts, no_tr = [], {}
    for y in FILES:
        d, nt = load_panel(y)
        parts.append(d)
        no_tr[y] = nt
    P = pd.concat(parts, ignore_index=True).sort_values(["year", "station", "ts"]).reset_index(drop=True)
    for c in WEATHER + TRAFFIC:
        P[c] = P[c].fillna(P.groupby(["year", "ts"])[c].transform("median")).fillna(P[c].median())
    return P, no_tr


# ------------------------------------------------------------------------ features
def build(P, h, fs):
    P = P.copy()
    key = ["year", "station"]
    P["NO2f"] = P.groupby(key)["NO2"].transform(lambda s: s.ffill(limit=3))
    g = P.groupby(key)
    F = {}
    for l in [0, 1, 2, 3, 6, 12, 24]:
        F[f"NO2_lag{l}"] = g["NO2f"].shift(l)
    F["NO2_same_hour_yesterday"] = g["NO2f"].shift(24 - h if h < 24 else 0)   # value at t+h-24
    for w in [3, 6, 24]:
        F[f"NO2_roll{w}"] = g["NO2f"].transform(lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).mean())
    cm = P.groupby(["year", "ts"])["NO2f"].transform("mean")
    F["city_NO2_mean"] = cm
    F["city_NO2_max"] = P.groupby(["year", "ts"])["NO2f"].transform("max")
    F["station_minus_city"] = P["NO2f"] - cm
    for s in range(N_ST):
        F[f"st_{s}"] = (P.station == s).astype(int)
    tgt = P.ts + pd.Timedelta(hours=h)
    F["cal_hour_sin"] = np.sin(2 * np.pi * tgt.dt.hour / 24)
    F["cal_hour_cos"] = np.cos(2 * np.pi * tgt.dt.hour / 24)
    F["cal_dow"] = tgt.dt.dayofweek
    F["cal_weekend"] = (tgt.dt.dayofweek >= 5).astype(int)
    days = tgt.dt.normalize()
    hol = holiday_flag(pd.DatetimeIndex(sorted(days.unique())))
    F["cal_holiday"] = days.map(hol).astype(int)
    if fs in HAS_WX:
        for c in WEATHER:
            F[f"wx_{c}"] = P[c]
    if fs == "weather_fcst":
        rng = np.random.default_rng(cfg.SEED)
        for c in WEATHER:
            fc = g[c].shift(-h)
            if FC_NOISE > 0:
                fc = fc + rng.normal(0, FC_NOISE * P[c].std(), len(P))
            F[f"fc_{c}"] = fc
    if fs in HAS_TR:
        for c in TRAFFIC:
            F[f"tr_{c}"] = P[c]
        F["tr_intensidad_lag1"] = g["intensidad"].shift(1)
        F["tr_intensidad_lag24"] = g["intensidad"].shift(24)
        F["tr_city_intensidad"] = P.groupby(["year", "ts"])["intensidad"].transform("mean")
    X = pd.DataFrame(F, index=P.index)
    y = g["NO2"].shift(-h).rename("y")
    ok = X.notna().all(axis=1) & y.notna()
    meta = P.loc[ok, ["year", "station", "ts"]]
    return X[ok], y[ok], meta


def split_masks(meta):
    tr = (meta.year == 2019) & (meta.ts <= "2019-04-30 23:00")
    va = (meta.year == 2019) & (meta.ts >= "2019-05-01")
    te = meta.year == 2022
    return tr.values, va.values, te.values


def year_thresholds(P, mode, hot, q):
    if mode == "absolute":
        return {yr: hot for yr in FILES}
    return {yr: float(P.loc[P.year == yr, "NO2"].quantile(q)) for yr in FILES}


# ----------------------------------------------------------------- regression models
GBM_CONFIGS = [(300, 0.05, 15, 20, 0.0), (500, 0.03, 15, 100, 5.0),
               (600, 0.03, 31, 100, 5.0), (500, 0.03, 7, 100, 5.0)]


def _ols():
    return make_pipeline(StandardScaler(), LinearRegression())


def _ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _rf():
    return RandomForestRegressor(n_estimators=120, min_samples_leaf=5, max_features=0.33, max_samples=0.5,
                                 n_jobs=-1, random_state=cfg.SEED)


def fit_models(Xtr, ytr, Xva, yva):
    """Fit on train, choose settings on validation. Returns fitted models, makers (to refit later), params."""
    models, makers, params = {}, {}, {}
    makers["Linear Regression"], params["Linear Regression"] = _ols, {}
    best = None
    for a in [1, 10, 100, 1000]:
        m = _ridge(a).fit(Xtr, ytr)
        sc = mean_squared_error(yva, m.predict(Xva)) ** 0.5
        if best is None or sc < best[0]:
            best = (sc, a)
    makers["Ridge"], params["Ridge"] = partial(_ridge, best[1]), {"alpha": best[1]}
    makers["Random Forest"], params["Random Forest"] = _rf, {"n_estimators": 120, "min_samples_leaf": 5}
    best = None
    for cfgs in GBM_CONFIGS:
        mk = partial(gbm_regressor, *cfgs)
        sc = mean_squared_error(yva, mk().fit(Xtr, ytr).predict(Xva)) ** 0.5
        if best is None or sc < best[0]:
            best = (sc, cfgs, mk)
    makers[GBM_NAME] = best[2]
    params[GBM_NAME] = dict(zip(["n_estimators", "learning_rate", "num_leaves", "min_child_samples", "reg_lambda"], best[1]))
    for n, mk in makers.items():
        models[n] = mk().fit(Xtr, ytr)
    return models, makers, params


# ------------------------------------------------------------------ hotspot classifiers
class CalibratedClassifier:
    """Classifier + isotonic calibration fitted on the validation set."""
    def __init__(self, clf):
        self.clf = clf

    def fit(self, Xtr, ytr, Xva, yva):
        self.clf.fit(Xtr, ytr)
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(self.clf.predict_proba(Xva)[:, 1], yva)
        return self

    def proba(self, X):
        return self.iso.predict(self.clf.predict_proba(X)[:, 1])


def make_classifiers():
    return {
        f"{GBM_NAME} classifier": gbm_classifier(n_estimators=300, learning_rate=0.05, num_leaves=15),
        "Logistic classifier": make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=3000)),
    }


# ------------------------------------------------------------------------------ LSTM
def seq_inputs(P, X, fs):
    """Windows of the last SEQ hours per station -> (n, SEQ, F), plus static vector."""
    P = P.copy()
    key = ["year", "station"]
    P["NO2f"] = P.groupby(key)["NO2"].transform(lambda s: s.ffill(limit=3))
    cm = P.groupby(["year", "ts"])["NO2f"].transform("mean")
    P["NO2f"] = P["NO2f"].fillna(cm).fillna(P["NO2"].mean())
    P["city"] = P.groupby(["year", "ts"])["NO2f"].transform("mean")
    cols = ["NO2f", "city"] + (WEATHER if fs in HAS_WX else []) + (TRAFFIC if fs in HAS_TR else [])
    S = P[cols].values.astype("float64")
    fit = ((P.year == 2019) & (P.ts <= "2019-04-30 23:00")).values          # scale with TRAIN stats only
    S = ((S - S[fit].mean(0)) / (S[fit].std(0) + 1e-8)).astype("float32")
    win = np.lib.stride_tricks.sliding_window_view(S, SEQ, axis=0)            # (N-SEQ+1, F, SEQ)
    idx = X.index.values
    assert (idx >= SEQ - 1).all()
    Sq = win[idx - (SEQ - 1)].transpose(0, 2, 1).astype("float32")
    stat_cols = [c for c in X.columns if c.startswith(("st_", "cal_", "fc_"))]
    return Sq, X[stat_cols].values.astype("float64")


# --------------------------------------------------------------------------- LSTM process
def run_lstm_process(Sq, St, y, base, tr, va, te, params, cap_minutes, label):
    """Train the LSTM in a separate Python process.
    params: dict for lstm_worker (hidden, epochs, patience, lr, batch, layers, seeds, residual, refit, max_seconds).
    Returns (val_pred, test_pred, test_pred_refit_or_None), or None if it failed."""
    import subprocess
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="lstm_"))
    fin, fout = tmp / "in.npz", tmp / "out.npz"
    np.savez(fin, Sq_tr=Sq[tr], St_tr=St[tr], y_tr=y[tr].values, b_tr=base[tr], Sq_va=Sq[va], St_va=St[va],
             y_va=y[va].values, b_va=base[va], Sq_te=Sq[te], St_te=St[te], b_te=base[te])
    n_runs = len(params.get("seeds", [42])) * (2 if params.get("refit") else 1)
    print(f"    training LSTM in a separate process ({len(params.get('seeds', [42]))} seed(s), "
          f"cap {cap_minutes:g} min per training) ...", flush=True)
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "lstm_worker.py"),
                        str(fin), str(fout), json.dumps(params)],
                       check=True, timeout=cap_minutes * 60 * n_runs + 300)
        r = np.load(fout)
        pr = r["pr"] if len(r["pr"]) else None
        print(f"    LSTM done (best epochs per seed: {r['epochs'].tolist()})", flush=True)
        return r["pv"], r["pt"], pr
    except Exception as e:
        print(f"    [warn] LSTM failed or timed out for {label} ({type(e).__name__}) -> skipped, run continues", flush=True)
        return None


def lstm_params(args):
    return dict(hidden=args.lstm_hidden, epochs=args.lstm_epochs, patience=args.lstm_patience, lr=args.lstm_lr,
                batch=args.lstm_batch, layers=args.lstm_layers, max_seconds=args.lstm_minutes * 60,
                seeds=list(range(42, 42 + args.lstm_seeds)), residual=args.lstm_residual,
                refit=not args.no_refit)


# --------------------------------------------------------------------------- plots
def plot_map(prof, coords, path, title):
    q = prof.merge(coords, on="station")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, yr in zip(axes, FILES):
        d = q[q.year == yr]
        sc = ax.scatter(d.lon, d.lat, s=200 + 4000 * d.hotspot_rate, c=d.hotspot_rate, cmap="Reds",
                        edgecolor="k", vmin=0, vmax=q.hotspot_rate.max())
        for _, r in d.iterrows():
            ax.annotate(int(r.station), (r.lon, r.lat), ha="center", va="center", fontsize=7)
        ax.set_title(f"{yr}"); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        plt.colorbar(sc, ax=ax, label="Share of hours in hotspot")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1, choices=range(1, 25), metavar="1-24", help="hours ahead")
    ap.add_argument("--hot", type=float, default=80.0, help="absolute hotspot threshold, ug/m3 NO2")
    ap.add_argument("--hot-mode", default="absolute", choices=["absolute", "relative"])
    ap.add_argument("--hot-q", type=float, default=0.90, help="relative mode: quantile of each year's NO2")
    ap.add_argument("--sets", nargs="*", default=SETS, choices=SETS)
    ap.add_argument("--no-lstm", action="store_true")
    ap.add_argument("--fc-noise", type=float, default=0.0,
                    help="noise (fraction of each variable's std) added to forecast-weather inputs")
    ap.add_argument("--no-refit", action="store_true", help="skip refit on train+validation")
    ap.add_argument("--lstm-minutes", type=float, default=4.0, help="time cap per LSTM training (minutes)")
    ap.add_argument("--lstm-hidden", type=int, default=64)
    ap.add_argument("--lstm-batch", type=int, default=256)
    ap.add_argument("--lstm-epochs", type=int, default=80)
    ap.add_argument("--lstm-patience", type=int, default=10)
    ap.add_argument("--lstm-lr", type=float, default=5e-4)
    ap.add_argument("--lstm-layers", type=int, default=1)
    ap.add_argument("--lstm-seeds", type=int, default=3, help="LSTMs trained with different seeds and averaged")
    ap.add_argument("--lstm-residual", action="store_true",
                    help="LSTM predicts the change from the current NO2 value instead of the value")
    ap.add_argument("--lstm-sets", nargs="*", default=["no_exog", "weather_traffic", "weather_fcst"], choices=SETS)
    args = ap.parse_args()
    h, mode = args.horizon, args.hot_mode
    global FC_NOISE
    FC_NOISE = args.fc_noise
    tag = f"h{h}_{mode}" + (f"_noise{args.fc_noise:g}" if args.fc_noise > 0 else "")
    out = cfg.OUT / "stage2_station" / tag
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    P, no_tr = load_all()
    thr_year = year_thresholds(P, mode, args.hot, args.hot_q)
    relative = mode == "relative"
    print(f"=== NO2, {h}-hour-ahead | hotspot mode={mode} thresholds={ {k: round(v, 1) for k, v in thr_year.items()} } ug/m3 ===")
    print(f"[info] stations={N_ST} rows={len(P)} stations without traffic sensor: {no_tr}")
    if not HAS_LGBM:
        print("[warn] lightgbm not installed -> HistGradientBoosting stand-in")

    use_lstm = False
    if not args.no_lstm:
        import importlib.util
        # do NOT import torch here: it is used only inside a separate process (see lstm_worker.py)
        use_lstm = importlib.util.find_spec("torch") is not None or os.environ.get("LSTM_MOCK") == "1"
        if not use_lstm:
            print("[warn] PyTorch not available -> LSTM skipped")

    reg_rows, al_rows, params_all, fitted, store = [], [], {}, {}, {}
    for fs in args.sets:
        print(f"\n--- feature set: {fs} ---")
        X, y, meta = build(P, h, fs)
        tr, va, te = split_masks(meta)
        thr_row = meta.year.map(thr_year).values.astype(float)
        scale = thr_row if relative else np.ones(len(y))          # relative mode: scores in units of the year's threshold
        dflt = 1.0 if relative else args.hot
        ya = (y.values > thr_row).astype(int)
        print(f"    train={tr.sum()} val={va.sum()} test(2022)={te.sum()} features={X.shape[1]}"
              f" | hotspot share train {ya[tr].mean():.1%} val {ya[va].mean():.1%} test {ya[te].mean():.1%}")

        print("    [1/4] fitting Linear Regression, Ridge, Random Forest, LightGBM ...", flush=True)
        models, makers, params = fit_models(X[tr], y[tr], X[va], y[va])
        params_all[fs] = params

        def predict_all(mask):
            d = {"Persistence": X.loc[mask, "NO2_lag0"].values,
                 "Seasonal naive (same hour yesterday)": X.loc[mask, "NO2_same_hour_yesterday"].values}
            for n, m in models.items():
                d[n] = m.predict(X[mask])
            return d
        pv, pt = predict_all(va), predict_all(te)

        # final regression models: same settings, refitted on train + validation (more seasons seen)
        refit_models, pt_refit = models, {}
        if not args.no_refit:
            print("    [2/4] refitting on train+validation ...", flush=True)
            trva = tr | va
            refit_models = {n: mk().fit(X[trva], y[trva]) for n, mk in makers.items()}
            pt_refit = {n: m.predict(X[te]) for n, m in refit_models.items()}

        if use_lstm and fs in args.lstm_sets:
            print("    [3/4] LSTM ...", flush=True)
            Sq, St = seq_inputs(P, X, fs)
            res = run_lstm_process(Sq, St, y, X["NO2_lag0"].values, tr, va, te, lstm_params(args),
                                   args.lstm_minutes, fs)
            if res is not None:
                pv["LSTM"], pt["LSTM"] = res[0], res[1]
                if res[2] is not None:
                    pt_refit["LSTM"] = res[2]

        for n in pt:
            vr = mean_squared_error(y[va], pv[n]) ** 0.5
            is_base = n in ("Persistence", "Seasonal naive (same hour yesterday)")
            reg_rows.append({"feature_set": fs, "model": n, "fit": "none" if is_base else "train", "val_RMSE": vr,
                             **reg_metrics(y[te], pt[n])})
            if n in pt_refit:
                reg_rows.append({"feature_set": fs, "model": n, "fit": "train+val", "val_RMSE": vr,
                                 **reg_metrics(y[te], pt_refit[n])})
            base = n in ("Persistence", "Seasonal naive (same hour yesterday)")
            t = dflt if base else best_threshold(ya[va], pv[n] / scale[va], default=dflt)
            al_rows.append({"feature_set": fs, "model": n, "method": "regression->alert",
                            **alert_metrics(ya[te], pt[n] / scale[te], t)})

        print("    [4/4] hotspot classifiers ...", flush=True)
        # direct hotspot classifiers, calibrated on validation
        for n, clf in make_classifiers().items():
            cc = CalibratedClassifier(clf).fit(X[tr], ya[tr], X[va], ya[va])
            pva, pte = cc.proba(X[va]), cc.proba(X[te])
            t = best_threshold(ya[va], pva, default=0.5)
            al_rows.append({"feature_set": fs, "model": n, "method": "classifier (calibrated)",
                            "brier": brier_score_loss(ya[te], pte), **alert_metrics(ya[te], pte, t)})
        store[fs] = (meta[te], y[te], {**pt, **pt_refit})
        fitted[fs] = (refit_models, X, y, meta, te)

    reg_df, al_df = pd.DataFrame(reg_rows), pd.DataFrame(al_rows)
    reg_df.round(4).to_csv(out / "results_regression.csv", index=False)
    final_fit = "train" if args.no_refit else "train+val"
    lst = reg_df[reg_df.model == "LSTM"].sort_values("fit", key=lambda c: c.map({"train+val": 0, "train": 1})) \
        .drop_duplicates("feature_set")
    final = pd.concat([reg_df[(reg_df.fit == "none") | ((reg_df.fit == final_fit) & (reg_df.model != "LSTM"))], lst])
    FOUR = ["Linear Regression", "Random Forest", GBM_NAME, "LSTM"]
    final[final.model.isin(FOUR)].round(4).to_csv(out / "comparison_four_models.csv", index=False)
    al_df.round(4).to_csv(out / "results_hotspot_alerts.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(params_all, indent=2))

    # ablation figure
    fig, ax = plt.subplots(figsize=(9, 4.4))
    piv = final.pivot(index="model", columns="feature_set", values="RMSE")
    piv[[c for c in SETS if c in piv.columns]].plot(kind="bar", ax=ax, rot=25)
    ax.set_ylabel("Test RMSE 2022 (ug/m3)"); ax.set_title(f"NO2 {h}h ahead: effect of weather and traffic")
    fig.tight_layout(); fig.savefig(fig_dir / "ablation_rmse.png", dpi=150); plt.close(fig)

    # richest feature set: per-station table, forecast plot, SHAP
    last = [s for s in SETS if s in fitted][-1]
    models, X, y, meta, te = fitted[last]
    gbm = models[GBM_NAME]
    m_te, y_te, p_te = store[last]
    thr_te = m_te.year.map(thr_year).values.astype(float)
    rows = []
    for s in range(N_ST):
        k = (m_te.station == s).values
        r = reg_metrics(y_te[k], p_te[GBM_NAME][k])
        a = alert_metrics((y_te[k].values > thr_te[k]).astype(int), p_te[GBM_NAME][k] / (thr_te[k] if relative else 1.0),
                          1.0 if relative else args.hot)
        rows.append({"station": s, "RMSE": r["RMSE"], "R2": r["R2"], "true_hotspot_hours": a["alert_days_true"],
                     "recall": a["recall"], "precision": a["precision"]})
    pd.DataFrame(rows).round(3).to_csv(out / "per_station_results.csv", index=False)

    s_plot = int(pd.Series(m_te.station.values[(y_te.values > thr_te)]).mode().iloc[0]) if (y_te.values > thr_te).any() else 0
    k = ((m_te.station == s_plot) & (m_te.ts >= "2022-02-01") & (m_te.ts < "2022-02-15")).values
    plt.figure(figsize=(12, 3.8))
    plt.plot(m_te.ts[k], y_te[k], "k", lw=1, label="Actual")
    plt.plot(m_te.ts[k], p_te["Persistence"][k], lw=0.8, alpha=0.7, label="Persistence")
    plt.plot(m_te.ts[k], p_te[GBM_NAME][k], lw=1, label=GBM_NAME)
    if "LSTM" in p_te:
        plt.plot(m_te.ts[k], p_te["LSTM"][k], lw=1, label="LSTM")
    plt.axhline(thr_year[2022], color="r", ls="--", lw=0.8, label=f"2022 hotspot threshold {thr_year[2022]:.0f}")
    plt.title(f"Station {s_plot}: NO2 {h}h ahead, Feb 2022 (test)"); plt.ylabel("ug/m3"); plt.legend(ncol=5, fontsize=8)
    plt.tight_layout(); plt.savefig(fig_dir / "forecast_station.png", dpi=150); plt.close()

    for shap_fs in [x for x in ("weather_traffic", "weather_fcst") if x in fitted]:
        models_s, Xf, yf, _, tef = fitted[shap_fs]
        gbm = models_s[GBM_NAME]
        sample = np.random.default_rng(cfg.SEED).choice(np.where(tef)[0], size=min(4000, tef.sum()), replace=False)
        Xs, ys = Xf.iloc[sample], yf.iloc[sample]
        try:
            import shap
            from lightgbm import LGBMRegressor
            assert isinstance(gbm, LGBMRegressor)
            sv = shap.TreeExplainer(gbm).shap_values(Xs)
            shap.summary_plot(sv, Xs, show=False, max_display=15)
            plt.tight_layout(); plt.savefig(fig_dir / f"shap_beeswarm_{shap_fs}.png", dpi=150); plt.close()
            shap.summary_plot(sv, Xs, plot_type="bar", show=False, max_display=15)
            plt.tight_layout(); plt.savefig(fig_dir / f"shap_bar_{shap_fs}.png", dpi=150); plt.close()
            pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": np.abs(sv).mean(0)}) \
                .sort_values("mean_abs_shap", ascending=False).to_csv(out / f"shap_importance_{shap_fs}.csv", index=False)
            print(f"[info] SHAP done ({shap_fs})")
        except Exception as e:
            print(f"[warn] SHAP skipped for {shap_fs} ({type(e).__name__}); using permutation importance")
            r = permutation_importance(gbm, Xs, ys, n_repeats=3, random_state=cfg.SEED, scoring="neg_root_mean_squared_error")
            imp = pd.DataFrame({"feature": Xs.columns, "importance": r.importances_mean}).sort_values("importance", ascending=False)
            imp.to_csv(out / f"permutation_importance_{shap_fs}.csv", index=False)

    # spatial profile of stations (+ KMeans groups, + map if coordinates are available)
    prof = []
    for yr in FILES:
        d = P[P.year == yr]
        g = d.groupby("station")
        prof.append(pd.DataFrame({
            "year": yr, "mean_NO2": g.NO2.mean(), "p95_NO2": g.NO2.quantile(0.95),
            "hotspot_rate": g.NO2.apply(lambda v: (v > thr_year[yr]).mean()),
            "mean_traffic": g.intensidad.mean(),
            "rush_hour_ratio": d[d.ts.dt.hour.isin([8, 9, 18, 19, 20])].groupby("station").NO2.mean() / g.NO2.mean()}).reset_index())
    prof = pd.concat(prof)
    p19 = prof[prof.year == 2019].set_index("station")
    Z = StandardScaler().fit_transform(p19[["mean_NO2", "p95_NO2", "hotspot_rate", "rush_hour_ratio"]].fillna(0))
    p19["profile_cluster"] = KMeans(n_clusters=3, n_init=10, random_state=cfg.SEED).fit_predict(Z)
    prof = prof.merge(p19[["profile_cluster"]].reset_index(), on="station")
    prof.round(3).to_csv(out / "station_profiles.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, yr in enumerate(FILES):
        q = prof[prof.year == yr].sort_values("station")
        ax.bar(q.station + (i - 0.5) * 0.4, q.hotspot_rate * 100, 0.4, label=str(yr))
    ax.set_xlabel("Station index (0-23)"); ax.set_ylabel("% of hours in hotspot")
    ax.set_title(f"Hotspot share per station ({mode} definition)"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "station_hotspot_rate.png", dpi=150); plt.close(fig)
    cfile = ZEN / "station_coords.csv"
    if cfile.exists():
        plot_map(prof, pd.read_csv(cfile), fig_dir / "hotspot_map.png", f"Hotspot share per station ({mode})")
        print("[info] hotspot map saved")
    else:
        print("[info] no station_coords.csv -> hotspot map skipped (see README)")

    pd.set_option("display.width", 230)
    print(f"\n=========== COMPARISON OF THE FOUR MODELS: test 2022, RMSE (ug/m3), final fit = {final_fit} ===========")
    cmp = final[final.model.isin(FOUR + ["Persistence", "Seasonal naive (same hour yesterday)"])]
    order = ["Persistence", "Seasonal naive (same hour yesterday)"] + FOUR
    print(cmp.pivot(index="model", columns="feature_set", values="RMSE").reindex([o for o in order if o in set(cmp.model)])
          [[c for c in SETS if c in set(cmp.feature_set)]].round(3).to_string())
    print("\n--- same table, R2 ---")
    print(cmp.pivot(index="model", columns="feature_set", values="R2").reindex([o for o in order if o in set(cmp.model)])
          [[c for c in SETS if c in set(cmp.feature_set)]].round(3).to_string())
    print("\n=========== FULL REGRESSION TABLE (fit: none/train/train+val; val_RMSE = used for model choice) ===========")
    print(reg_df.round(3).to_string(index=False))
    sel = final[~final.model.isin(["Persistence", "Seasonal naive (same hour yesterday)", "LSTM"])] \
        .sort_values("val_RMSE").groupby("feature_set").head(1)
    print("\n--- model chosen by VALIDATION error (excluding LSTM), and its test RMSE ---")
    print(sel[["feature_set", "model", "fit", "val_RMSE", "RMSE", "R2"]].round(3).to_string(index=False))
    print("\n=========== HOTSPOT EARLY WARNING: test 2022 (top 14 by F2) ===========")
    print(al_df.sort_values("F2", ascending=False)[["feature_set", "model", "method", "precision", "recall", "F2", "PR_AUC"]]
          .head(14).round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()