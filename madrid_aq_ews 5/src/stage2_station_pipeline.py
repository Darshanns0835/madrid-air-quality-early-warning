"""
Stage 2 MAIN pipeline: station-level spatiotemporal NO2 early warning (Zenodo Madrid dataset)

Data : data/raw/zenodo/Mad_Station_2019.csv and Mad_Station_2022.csv
       (hourly, 24 stations, NO2 + weather + traffic; Jan-Jun of each year)
       Rows are ordered hour by hour: 24 consecutive rows = the 24 stations at one hour.
       The files have no timestamps/station ids, so they are rebuilt (start 1 Jan 00:00,
       station = position 0..23). The rebuild was checked with the daily and weekly traffic
       rhythm (traffic minimum at 3-4 am, lower at weekends).

Run  : python src/stage2_station_pipeline.py                 # 1-hour-ahead NO2
       python src/stage2_station_pipeline.py --horizon 6     # 6 hours ahead
       python src/stage2_station_pipeline.py --horizon 24 --hot 80

Split (chronological):  train = 2019 Jan-Apr | validation = 2019 May-Jun | test = all of 2022
                        (a different year and all seasons -> tests real generalisation)
Ablation of feature groups: no_exog -> weather -> traffic -> weather_traffic
Hotspot (alert) = station-hour with NO2 above --hot (default 80 ug/m3, ~10% of 2019 station-hours)
"""
import argparse
import json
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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from evaluate import alert_metrics, best_threshold, reg_metrics
from features import holiday_flag
from models import GBM_NAME, HAS_LGBM, gbm_regressor

ZEN = cfg.DATA_RAW / "zenodo"
OUT = cfg.OUT / "stage2_station"
FILES = {2019: ("Mad_Station_2019.csv", 4344, "2019-01-01"),
         2022: ("Mad_Station_2022.csv", 4343, "2022-01-01")}
N_ST = 24
SETS = ["no_exog", "weather", "traffic", "weather_traffic"]
WEATHER = ["windSpeed", "wind_u", "wind_v", "Temp", "Humidity", "Pressure", "SolarRad"]
TRAFFIC = ["intensidad", "ocupacion", "carga"]


# ----------------------------------------------------------------------------- data
def load_panel(year):
    f, T, start = FILES[year]
    d = pd.read_csv(ZEN / f).iloc[:T * N_ST].copy()
    d = d.drop(columns=[c for c in d.columns if c.startswith("windDir_Categ")] + ["vmed"])  # vmed: 92-99% zeros
    d["station"] = np.tile(np.arange(N_ST), T)
    d["ts"] = pd.Timestamp(start) + pd.to_timedelta(np.repeat(np.arange(T), N_ST), unit="h")
    d["year"] = year
    # cleaning: zeros / impossible values are missing-value codes
    d.loc[d.NO2 <= 0, "NO2"] = np.nan
    d.loc[d.Pressure < 850, "Pressure"] = np.nan
    d.loc[d.Humidity <= 0, "Humidity"] = np.nan
    no_traffic = d.groupby("station").intensidad.mean()
    no_traffic = list(no_traffic[no_traffic == 0].index)             # stations with no traffic sensor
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
    # fill gaps of other variables with the same-hour median over stations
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
    for w in [3, 6, 24]:
        F[f"NO2_roll{w}"] = g["NO2f"].transform(lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).mean())
    cm = P.groupby(["year", "ts"])["NO2f"].transform("mean")          # spatial context: whole city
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
    if fs in ("weather", "weather_traffic"):
        for c in WEATHER:
            F[f"wx_{c}"] = P[c]
    if fs in ("traffic", "weather_traffic"):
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
    ex = meta.year == 2022
    return tr.values, va.values, ex.values


# ------------------------------------------------------------------------- models
def fit_models(Xtr, ytr, Xva, yva, quick=False):
    models, params = {}, {}
    best = None
    for a in [1, 10, 100, 1000]:
        m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr, ytr)
        s = mean_squared_error(yva, m.predict(Xva)) ** 0.5
        if best is None or s < best[0]:
            best, params["Linear (Ridge)"] = (s, m), {"alpha": a}
    models["Linear (Ridge)"] = best[1]
    if not quick:
        models["Random Forest"] = RandomForestRegressor(
            n_estimators=120, min_samples_leaf=5, max_features=0.33, max_samples=0.5,
            n_jobs=-1, random_state=cfg.SEED).fit(Xtr, ytr)
        params["Random Forest"] = {"n_estimators": 120, "min_samples_leaf": 5}
    best = None
    for ne, lr, nl in [(300, 0.05, 15), (300, 0.05, 31), (600, 0.03, 31)]:
        m = gbm_regressor(n_estimators=ne, learning_rate=lr, num_leaves=nl).fit(Xtr, ytr)
        s = mean_squared_error(yva, m.predict(Xva)) ** 0.5
        if best is None or s < best[0]:
            best, params[GBM_NAME] = (s, m), {"n_estimators": ne, "learning_rate": lr, "num_leaves": nl}
    models[GBM_NAME] = best[1]
    return models, params


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1, help="hours ahead")
    ap.add_argument("--hot", type=float, default=80.0, help="hotspot threshold, ug/m3 NO2")
    ap.add_argument("--quick", action="store_true", help="skip Random Forest")
    ap.add_argument("--sets", nargs="*", default=SETS, choices=SETS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg.FIG.mkdir(parents=True, exist_ok=True)
    h, HOT = args.horizon, args.hot
    print(f"=== NO2, {h}-hour-ahead, hotspot threshold {HOT:g} ug/m3 ===")
    if not HAS_LGBM:
        print("[warn] lightgbm not installed -> HistGradientBoosting stand-in")

    P, no_tr = load_all()
    print(f"[info] stations={N_ST}  rows={len(P)}  stations without traffic sensor: {no_tr}")

    reg_rows, al_rows, params_all, fitted, store = [], [], {}, {}, {}
    for fs in args.sets:
        print(f"\n--- feature set: {fs} ---")
        X, y, meta = build(P, h, fs)
        tr, va, te = split_masks(meta)
        ya = (y > HOT).astype(int)
        print(f"    train={tr.sum()} val={va.sum()} test(2022)={te.sum()} features={X.shape[1]}"
              f" | hotspot share train {ya[tr].mean():.1%} val {ya[va].mean():.1%} test {ya[te].mean():.1%}")
        models, params = fit_models(X[tr], y[tr], X[va], y[va], args.quick)
        params_all[fs] = params
        P_va = {"Persistence": X.loc[va, "NO2_lag0"].values}
        for n, m in models.items():
            P_va[n] = m.predict(X[va])
        for tname, mask in [("test_2022", te)]:
            preds = {"Persistence": X.loc[mask, "NO2_lag0"].values}
            for n, m in models.items():
                preds[n] = m.predict(X[mask])
            for n, p in preds.items():
                reg_rows.append({"feature_set": fs, "test": tname, "model": n, **reg_metrics(y[mask], p)})
                t = HOT if n == "Persistence" else best_threshold(ya[va], P_va[n], default=HOT)
                al_rows.append({"feature_set": fs, "test": tname, "model": n, **alert_metrics(ya[mask], p, t)})
            store[(fs, tname)] = (meta[mask], y[mask], preds)
        fitted[fs] = (models, X, y, meta, te)

    reg_df, al_df = pd.DataFrame(reg_rows), pd.DataFrame(al_rows)
    reg_df.round(4).to_csv(OUT / "results_regression.csv", index=False)
    al_df.round(4).to_csv(OUT / "results_hotspot_alerts.csv", index=False)
    (OUT / "best_params.json").write_text(json.dumps(params_all, indent=2))

    # ---- ablation figure
    fig, ax = plt.subplots(figsize=(8, 4.2))
    piv = reg_df[reg_df.test == "test_2022"].pivot(index="model", columns="feature_set", values="RMSE")
    piv[[c for c in SETS if c in piv.columns]].plot(kind="bar", ax=ax, rot=20)
    ax.set_ylabel("Test RMSE (ug/m3)")
    ax.set_title(f"NO2 {h}-hour-ahead, test = 2022: effect of weather and traffic")
    fig.tight_layout(); fig.savefig(cfg.FIG / "stage2_ablation_rmse.png", dpi=150); plt.close(fig)

    # ---- richest feature set: per-station results, forecast plot, explainability
    last = [s for s in SETS if s in fitted][-1]
    models, X, y, meta, te = fitted[last]
    gbm = models[GBM_NAME]
    m_te, y_te, p_te = store[(last, "test_2022")]
    rows = []
    for s in range(N_ST):
        k = (m_te.station == s).values
        r = reg_metrics(y_te[k], p_te[GBM_NAME][k])
        a = alert_metrics((y_te[k] > HOT).astype(int), p_te[GBM_NAME][k], HOT)
        rows.append({"station": s, "RMSE": r["RMSE"], "R2": r["R2"], "hotspot_hours_true": a["alert_days_true"],
                     "recall_at_threshold": a["recall"], "precision_at_threshold": a["precision"]})
    pd.DataFrame(rows).round(3).to_csv(OUT / "per_station_results.csv", index=False)

    s_plot = int(pd.Series(m_te.station.values[(y_te > HOT).values]).mode().iloc[0]) if (y_te > HOT).any() else 0
    k = ((m_te.station == s_plot) & (m_te.ts >= "2022-02-01") & (m_te.ts < "2022-02-15")).values
    plt.figure(figsize=(12, 3.8))
    plt.plot(m_te.ts[k], y_te[k], "k", lw=1, label="Actual")
    plt.plot(m_te.ts[k], p_te["Persistence"][k], lw=0.8, alpha=0.7, label="Persistence")
    plt.plot(m_te.ts[k], p_te[GBM_NAME][k], lw=1, label=GBM_NAME)
    plt.axhline(HOT, color="r", ls="--", lw=0.8, label=f"hotspot threshold {HOT:g}")
    plt.title(f"Station {s_plot}: NO2 {h}h ahead, Feb 2022 (test)"); plt.ylabel("ug/m3"); plt.legend(ncol=4, fontsize=8)
    plt.tight_layout(); plt.savefig(cfg.FIG / "stage2_forecast_station.png", dpi=150); plt.close()

    sample = np.random.default_rng(cfg.SEED).choice(np.where(te)[0], size=min(4000, te.sum()), replace=False)
    Xs, ys = X.iloc[sample], y.iloc[sample]
    try:
        import shap
        from lightgbm import LGBMRegressor
        assert isinstance(gbm, LGBMRegressor)
        sv = shap.TreeExplainer(gbm).shap_values(Xs)
        shap.summary_plot(sv, Xs, show=False, max_display=15)
        plt.tight_layout(); plt.savefig(cfg.FIG / "stage2_shap_beeswarm.png", dpi=150); plt.close()
        shap.summary_plot(sv, Xs, plot_type="bar", show=False, max_display=15)
        plt.tight_layout(); plt.savefig(cfg.FIG / "stage2_shap_bar.png", dpi=150); plt.close()
        imp = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(OUT / "shap_importance.csv", index=False)
        print("[info] SHAP done")
    except Exception as e:  # shap/lightgbm missing
        print(f"[warn] SHAP skipped ({type(e).__name__}); using permutation importance")
        r = permutation_importance(gbm, Xs, ys, n_repeats=3, random_state=cfg.SEED, scoring="neg_root_mean_squared_error")
        imp = pd.DataFrame({"feature": Xs.columns, "importance": r.importances_mean}).sort_values("importance", ascending=False)
        imp.to_csv(OUT / "permutation_importance.csv", index=False)
        top = imp.head(15)[::-1]
        plt.figure(figsize=(7, 5)); plt.barh(top.feature, top.iloc[:, 1]); plt.title("Permutation importance (test 2022)")
        plt.tight_layout(); plt.savefig(cfg.FIG / "stage2_permutation_importance.png", dpi=150); plt.close()

    # ---- spatial analysis: station profiles, hotspot rates, KMeans station groups (2019 + 2022)
    prof = []
    for yr in FILES:
        d = P[P.year == yr]
        g = d.groupby("station")
        prof.append(pd.DataFrame({
            "year": yr, "mean_NO2": g.NO2.mean(), "p95_NO2": g.NO2.quantile(0.95),
            "hotspot_rate": g.NO2.apply(lambda v: (v > HOT).mean()),
            "mean_traffic": g.intensidad.mean(),
            "rush_hour_ratio": d[d.ts.dt.hour.isin([8, 9, 18, 19, 20])].groupby("station").NO2.mean() / g.NO2.mean()}).reset_index())
    prof = pd.concat(prof)
    p19 = prof[prof.year == 2019].set_index("station")
    Z = StandardScaler().fit_transform(p19[["mean_NO2", "p95_NO2", "hotspot_rate", "rush_hour_ratio"]].fillna(0))
    p19["profile_cluster"] = KMeans(n_clusters=3, n_init=10, random_state=cfg.SEED).fit_predict(Z)
    prof = prof.merge(p19[["profile_cluster"]].reset_index(), on="station")
    prof.round(3).to_csv(OUT / "station_profiles.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.4
    for i, yr in enumerate(FILES):
        q = prof[prof.year == yr].sort_values("station")
        ax.bar(q.station + (i - 0.5) * w, q.hotspot_rate * 100, w, label=str(yr))
    ax.set_xlabel("Station index (0-23)"); ax.set_ylabel(f"% of hours NO2 > {HOT:g}")
    ax.set_title("Hotspot share per station (Jan-Jun)"); ax.legend()
    fig.tight_layout(); fig.savefig(cfg.FIG / "stage2_station_hotspot_rate.png", dpi=150); plt.close(fig)

    pd.set_option("display.width", 220)
    print("\n=========== REGRESSION (RMSE / R2) ===========")
    print(reg_df.round(3).to_string(index=False))
    print("\n=========== HOTSPOT EARLY WARNING (top by F2) ===========")
    print(al_df.sort_values("F2", ascending=False)[["feature_set", "test", "model", "precision", "recall", "F2", "PR_AUC"]].head(12).round(3).to_string(index=False))
    print(f"\nSaved to {OUT} and {cfg.FIG}")


if __name__ == "__main__":
    main()
