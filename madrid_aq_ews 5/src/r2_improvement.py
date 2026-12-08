"""
R2-improvement study with a LEAK-FREE pipeline (outputs/r2_improvement/). Existing results are never touched.

DEVELOPMENT stages read ONLY 2019 (the 2022 file is not even opened) and choose everything by FORWARD-CHAINING
temporal validation with purging:
    fold 1: train Jan            -> validate Feb
    fold 2: train Jan-Feb        -> validate Mar-Apr
    fold 3: train Jan-Apr        -> validate May-Jun
    (training rows whose target time reaches the validation block are purged)
FINAL stage is the ONLY one that reads 2022. It evaluates the pre-registered candidates once; nothing is selected there.

    python src/r2_improvement.py --stage diagnose --horizons 6
    python src/r2_improvement.py --stage features --horizons 6
    python src/r2_improvement.py --stage tune     --horizons 6 --n-configs 30
    python src/r2_improvement.py --stage scope    --horizons 6
    python src/r2_improvement.py --stage hybrid   --horizons 6
    python src/r2_improvement.py --stage final    --horizons 6          # reads 2022 for the first time
    python src/r2_improvement.py --stage all_dev  --horizons 1 6 24     # diagnose+features+tune+scope+hybrid
    add --smoke for a tiny test run (6 stations, small models); --dry-run for the final stage on a pseudo split of 2019.
Selection rules (fixed in advance): a block / scope / hybrid is adopted only if it lowers pooled CV RMSE by >= 0.5%.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
from models import HAS_LGBM
from v5_common import ci, day_bootstrap
from v6_leakfree import block_features, get_xy, load_pool, station_prior, v4

OUT = cfg.OUT / "r2_improvement"
SEED = cfg.SEED
MARGIN = 0.005                                   # 0.5% relative CV-RMSE gain required to adopt a change
SMOKE = False
FOLDS = [("2019-02-01", "2019-03-01"), ("2019-03-01", "2019-05-01"), ("2019-05-01", "2019-07-01")]
EXTRA = dict(reg_alpha=0.0, subsample=0.8, colsample_bytree=0.8)
BASE_CONFIGS = [dict(EXTRA, n_estimators=a, learning_rate=b, num_leaves=c, min_child_samples=d, reg_lambda=e)
                for (a, b, c, d, e) in v4.GBM_CONFIGS]            # the existing v4 LightGBM search space (baseline)
SPACE = dict(n_estimators=[300, 500, 800, 1200], learning_rate=[0.02, 0.03, 0.05, 0.08], num_leaves=[7, 15, 31, 63],
             min_child_samples=[20, 50, 100, 200, 400], reg_lambda=[0.0, 1.0, 5.0, 20.0, 50.0], reg_alpha=[0.0, 0.5, 2.0],
             subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.4, 0.6, 0.8, 1.0])
STAGE2 = dict(EXTRA, n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=200, reg_lambda=20.0)


# ----------------------------------------------------------------------------------------------- helpers
def make_gbm(p):
    n, lr = p["n_estimators"], p["learning_rate"]
    if SMOKE:
        n, lr = min(n, 60), min(lr * 3, 0.15)
    if HAS_LGBM:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=n, learning_rate=lr, num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
                             reg_lambda=p["reg_lambda"], reg_alpha=p.get("reg_alpha", 0.0), subsample=p.get("subsample", 0.8),
                             subsample_freq=1, colsample_bytree=p.get("colsample_bytree", 0.8), random_state=SEED, verbose=-1)
    return HistGradientBoostingRegressor(max_iter=n, learning_rate=lr, max_leaf_nodes=p["num_leaves"],
                                         min_samples_leaf=p["min_child_samples"], l2_regularization=p["reg_lambda"],
                                         max_features=p.get("colsample_bytree", 0.8), random_state=SEED)


def target_fwd(y, X, kind):
    """Training target transform. 'ratio24' divides by the recent level (24 h rolling mean, past only, floor 5)."""
    v = np.asarray(y, float)
    if kind == "log":
        return np.log1p(v)
    if kind == "ratio24":
        return v / np.maximum(X["NO2_roll24"].values, 5.0)
    return v


def target_inv(p, X, kind):
    if kind == "log":
        return np.expm1(p)
    if kind == "ratio24":
        return p * np.maximum(X["NO2_roll24"].values, 5.0)
    return p


def station_params(p):
    return dict(p, num_leaves=min(p["num_leaves"], 15), min_child_samples=max(10, p["min_child_samples"] // 8))


def fold_masks(meta, h):
    ts = meta.ts
    for a, b in FOLDS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        yield ((ts + pd.Timedelta(hours=h)) < a).values, ((ts >= a) & (ts < b)).values


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}


def cv_eval(Xall, y, meta, h, params, columns, prior=False, scope="global", drop_id=False, target="none"):
    cols = [c for c in columns if not (drop_id and c.startswith("st_"))]
    X = Xall[cols]
    t0 = time.time()
    ys, ps, per = [], [], []
    stn = meta.station.values
    for tr, va in fold_masks(meta, h):
        Xf = X.join(station_prior(Xall, meta, tr)) if prior else X
        if scope == "station":
            p = np.full(int(va.sum()), np.nan)
            sv = stn[va]
            for s in np.unique(sv):
                m = make_gbm(station_params(params)).fit(Xf[tr & (stn == s)], y[tr & (stn == s)])
                p[sv == s] = m.predict(Xf[va & (stn == s)])
        else:
            m = make_gbm(params).fit(Xf[tr], target_fwd(y[tr], Xall[tr], target))
            p = target_inv(m.predict(Xf[va]), Xall[va], target)
        ys.append(y[va].values); ps.append(p)
        per.append(metrics(y[va].values, p)["RMSE"])
    m = metrics(np.concatenate(ys), np.concatenate(ps))
    return dict(m, fold_RMSE=[round(v, 3) for v in per], seconds=round(time.time() - t0, 1), n_val=int(sum(len(v) for v in ys)))


def load_registry():
    f = OUT / "registry.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_registry(reg):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "registry.json").write_text(json.dumps(reg, indent=2))


def dev_data(h):
    P = load_pool([2019], stations=6 if SMOKE else None)          # 2022 is never loaded in development
    Xb, y, meta = get_xy(P, h)
    B, bc = block_features(P, h)
    return pd.concat([Xb, B.loc[Xb.index]], axis=1), y, meta, list(Xb.columns), bc


def rel(a, b):
    return (b - a) / b                                             # relative RMSE gain of a versus b


# ----------------------------------------------------------------------------------------------- stages
def stage_diagnose(h):
    Xall, y, meta, base, bc = dev_data(h)
    reg = load_registry().get(f"h{h}", {})
    params = reg.get("base_params", BASE_CONFIGS[1])
    rows, parts = [], []
    for k, (tr, va) in enumerate(fold_masks(meta, h), 1):
        p = make_gbm(params).fit(Xall.loc[tr, base], y[tr]).predict(Xall.loc[va, base])
        m = metrics(y[va], p)
        rows.append({"fold": k, "n_train": int(tr.sum()), "n_val": int(va.sum()), "mean_NO2": y[va].mean(), "std_NO2": y[va].std(),
                     "RMSE": m["RMSE"], "MAE": m["MAE"], "R2": m["R2"], "bias(pred-actual)": float(np.mean(p - y[va].values)),
                     "R2_persistence": metrics(y[va], Xall.loc[va, "NO2_lag0"])["R2"],
                     "R2_same_hour_yesterday": metrics(y[va], Xall.loc[va, "NO2_same_hour_yesterday"])["R2"]})
        parts.append(pd.DataFrame({"hour": (meta.ts[va] + pd.Timedelta(hours=h)).dt.hour.values, "station": meta.station[va].values,
                                   "y": y[va].values, "p": p}))
    D = pd.concat(parts)
    d = OUT / "diagnose"; d.mkdir(parents=True, exist_ok=True)
    F = pd.DataFrame(rows); F.round(4).to_csv(d / f"h{h}_folds.csv", index=False)
    H = D.groupby("hour").apply(lambda g: pd.Series({"std_NO2": g.y.std(), **metrics(g.y, g.p)}), include_groups=False)
    H.round(4).to_csv(d / f"h{h}_by_target_hour.csv")
    S = D.groupby("station").apply(lambda g: pd.Series({"std_NO2": g.y.std(), **metrics(g.y, g.p)}), include_groups=False)
    S.round(4).to_csv(d / f"h{h}_by_station.csv")
    print(f"\n[diagnose h={h}] forward-chaining folds (training size grows, validation regime changes):")
    print(F.round(3).to_string(index=False))
    print(f" pooled R2 by target hour: min {H.R2.min():.3f} (hour {int(H.R2.idxmin())}), max {H.R2.max():.3f} (hour {int(H.R2.idxmax())})")
    print(f" RMSE by station: min {S.RMSE.min():.2f}, max {S.RMSE.max():.2f}; Spearman(RMSE, std NO2) = {S.RMSE.corr(S.std_NO2, method='spearman'):.2f}")


def stage_features(h):
    Xall, y, meta, base, bc = dev_data(h)
    reg = load_registry()
    r = reg.setdefault(f"h{h}", {})
    rows = []
    best = None
    for cfg_ in BASE_CONFIGS:                                  # baseline hyper-parameters selected by the SAME protocol
        res = cv_eval(Xall, y, meta, h, cfg_, base)
        rows.append({"variant": "baseline", "config": json.dumps(cfg_), **res})
        if best is None or res["RMSE"] < best[0]["RMSE"]:
            best = (res, cfg_)
    base_res, base_params = best
    print(f"\n[features h={h}] baseline (v4 features, best of the 4 v4 configs by CV): RMSE {base_res['RMSE']:.3f} R2 {base_res['R2']:.3f}")
    single = {}
    for b, cols in bc.items():
        res = cv_eval(Xall, y, meta, h, base_params, base + cols)
        single[b] = res
        rows.append({"variant": f"+{b}", "config": json.dumps(base_params), **res})
        print(f"  +{b:12s} ({len(cols):2d} cols): CV RMSE {res['RMSE']:.3f} R2 {res['R2']:.3f}  gain {100 * rel(res['RMSE'], base_res['RMSE']):+.2f}%  ({res['seconds']}s)")
    chosen = [b for b, res in single.items() if rel(res["RMSE"], base_res["RMSE"]) >= MARGIN]
    if chosen:
        allc = base + sum([bc[b] for b in chosen], [])
        u = cv_eval(Xall, y, meta, h, base_params, allc)
        rows.append({"variant": "union:" + "+".join(chosen), "config": json.dumps(base_params), **u})
        bs = min(single, key=lambda b: single[b]["RMSE"])
        print(f"  union of adopted blocks {chosen}: CV RMSE {u['RMSE']:.3f} R2 {u['R2']:.3f}  gain {100 * rel(u['RMSE'], base_res['RMSE']):+.2f}%")
        if u["RMSE"] > single[bs]["RMSE"]:
            chosen = [bs]
            print(f"  union is worse than the best single block -> adopting only [{bs}]")
    d = OUT / "features"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop(columns=["fold_RMSE"]).round(4).to_csv(d / f"h{h}_block_ablation.csv", index=False)
    r.update(base_params=base_params, blocks=chosen, base_cv_rmse=base_res["RMSE"], base_cv_r2=base_res["R2"])
    save_registry(reg)
    print(f"  ADOPTED blocks (CV gain >= {100 * MARGIN:.1f}%): {chosen if chosen else 'none'}")


def stage_tune(h, n):
    Xall, y, meta, base, bc = dev_data(h)
    reg = load_registry(); r = reg.setdefault(f"h{h}", {})
    cols = base + sum([bc[b] for b in r.get("blocks", [])], [])
    base_params = r.get("base_params", BASE_CONFIGS[1])
    keys = list(SPACE)
    rng = np.random.default_rng(SEED)
    grid = list(itertools.product(*[SPACE[k] for k in keys]))
    pick = [grid[i] for i in rng.choice(len(grid), size=min(n, len(grid)), replace=False)]
    cands = [base_params] + [dict(zip(keys, v)) for v in pick]
    rows = []
    best = None
    for i, c in enumerate(cands):
        res = cv_eval(Xall, y, meta, h, c, cols)
        rows.append({"id": i, "is_baseline_config": i == 0, **c, **{k: res[k] for k in ("RMSE", "MAE", "R2", "seconds")}})
        if best is None or res["RMSE"] < best[0]:
            best = (res["RMSE"], c, res)
    d = OUT / "tuning"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("RMSE").round(4).to_csv(d / f"h{h}_random_search.csv", index=False)
    gain = rel(best[0], rows[0]["RMSE"])
    print(f"\n[tune h={h}] {len(cands)} configs by forward-chaining CV; start (blocks, baseline config) RMSE {rows[0]['RMSE']:.3f} -> best {best[0]:.3f} ({100 * gain:+.2f}%)")
    r["params"] = best[1] if gain >= MARGIN else base_params
    r["tuned_cv_rmse"] = best[0]
    save_registry(reg)
    print(f"  ADOPTED: {'tuned config' if gain >= MARGIN else 'baseline config (tuning gain below margin)'}: {r['params']}")


def stage_scope(h):
    Xall, y, meta, base, bc = dev_data(h)
    reg = load_registry(); r = reg.setdefault(f"h{h}", {})
    cols = base + sum([bc[b] for b in r.get("blocks", [])], [])
    params = r.get("params", r.get("base_params", BASE_CONFIGS[1]))
    variants = {"global_onehot (current)": dict(), "global_no_station_id": dict(drop_id=True),
                "global_onehot+station_prior": dict(prior=True), "global_prior_no_id": dict(prior=True, drop_id=True),
                "station_specific_models": dict(scope="station", drop_id=True),
                "target_log1p": dict(target="log"), "target_ratio_to_24h_mean": dict(target="ratio24")}
    rows = []
    for name, kw in variants.items():
        res = cv_eval(Xall, y, meta, h, params, cols, **kw)
        rows.append({"variant": name, **{k: res[k] for k in ("RMSE", "MAE", "R2", "seconds")}, "kwargs": json.dumps(kw)})
    T = pd.DataFrame(rows)
    ref = T.RMSE.iloc[0]
    T["gain_vs_current_%"] = 100 * (ref - T.RMSE) / ref
    d = OUT / "scope"; d.mkdir(parents=True, exist_ok=True)
    T.round(4).to_csv(d / f"h{h}_scope.csv", index=False)
    print(f"\n[scope h={h}]"); print(T.drop(columns="kwargs").round(3).to_string(index=False))
    bi = int(T.RMSE.idxmin())
    adopt = bi != 0 and rel(T.RMSE.iloc[bi], ref) >= MARGIN
    r["scope"] = json.loads(T.kwargs.iloc[bi]) if adopt else {}
    save_registry(reg)
    print(f"  ADOPTED: {T.variant.iloc[bi] if adopt else 'global_onehot (current)'}")


def fit_stage1(kind, X, y, params):
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100.0)).fit(X, y)
    return make_gbm(params).fit(X, y)


def oof_forward(X, y, meta, h, rows, params, kind):
    """Strict forward out-of-fold predictions inside the boolean mask `rows` (month blocks, earlier months only, purged)."""
    ts = meta.ts
    mon = ts.dt.month.values
    ms = sorted(set(mon[rows]))
    oof = np.full(len(X), np.nan)
    for j in range(1, len(ms)):
        va = rows & (mon == ms[j])
        a = ts[va].min()
        tr = rows & ((ts + pd.Timedelta(hours=h)) < a).values
        oof[va] = fit_stage1(kind, X[tr], y[tr], params).predict(X[va])
    return oof


def hybrid_predict(X, y, meta, h, tr, targets_X, params, kind):
    """Stage 1 trained on `tr`; stage 2 (LightGBM on residuals) trained on strict forward OOF residuals of `tr`."""
    oof = oof_forward(X, y, meta, h, tr, params, kind)
    have = tr & ~np.isnan(oof)
    s1 = fit_stage1(kind, X[tr], y[tr], params)
    p1 = s1.predict(targets_X)
    m2 = make_gbm(STAGE2).fit(X[have].assign(s1_pred=oof[have]), (y.values - oof)[have])
    return p1, p1 + m2.predict(targets_X.assign(s1_pred=p1))


def stage_hybrid(h):
    Xall, y, meta, base, bc = dev_data(h)
    reg = load_registry(); r = reg.setdefault(f"h{h}", {})
    cols = base + sum([bc[b] for b in r.get("blocks", [])], [])
    params = r.get("params", r.get("base_params", BASE_CONFIGS[1]))
    X = Xall[cols]
    rows = []
    folds = list(fold_masks(meta, h))[1:]
    res = {}
    for kind in ("lgbm", "ridge"):
        ys, p1s, p2s = [], [], []
        t0 = time.time()
        for tr, va in folds:
            p1, p2 = hybrid_predict(X, y, meta, h, tr, X[va], params, kind)
            ys.append(y[va].values); p1s.append(p1); p2s.append(p2)
        yy = np.concatenate(ys)
        m1, m2 = metrics(yy, np.concatenate(p1s)), metrics(yy, np.concatenate(p2s))
        res[kind] = (m1, m2)
        rows.append({"stage1": kind, "stage1_RMSE": m1["RMSE"], "hybrid_RMSE": m2["RMSE"], "stage1_R2": m1["R2"], "hybrid_R2": m2["R2"],
                     "gain_vs_stage1_%": 100 * rel(m2["RMSE"], m1["RMSE"]), "seconds": round(time.time() - t0, 1)})
    gb = cv_eval(Xall, y, meta, h, params, cols)
    T = pd.DataFrame(rows)
    d = OUT / "hybrid"; d.mkdir(parents=True, exist_ok=True)
    T.round(4).to_csv(d / f"h{h}_hybrid.csv", index=False)
    print(f"\n[hybrid h={h}] nested forward CV on folds 2-3 (inner out-of-fold residuals)"); print(T.round(3).to_string(index=False))
    plain = res["lgbm"][0]["RMSE"]
    best_kind = min(res, key=lambda k: res[k][1]["RMSE"])
    gain = rel(res[best_kind][1]["RMSE"], plain)
    print(f"  plain LightGBM on the same folds: RMSE {plain:.3f}; best hybrid ({best_kind}) {res[best_kind][1]['RMSE']:.3f} ({100 * gain:+.2f}%)")
    r["hybrid"] = {"stage1": best_kind} if gain >= MARGIN else None
    save_registry(reg)
    print(f"  ADOPTED: {r['hybrid'] if r['hybrid'] else 'no hybrid (gain below margin)'}")


# ----------------------------------------------------------------------------------------------- final
def fit_predict(Xall, y, meta, train, test, cols, params, prior=False, drop_id=False, scope="global", target="none"):
    cols = [c for c in cols if not (drop_id and c.startswith("st_"))]
    X = Xall[cols]
    if prior:
        X = X.join(station_prior(Xall, meta, train))
    stn = meta.station.values
    t0 = time.time()
    if scope == "station":
        models = {s: make_gbm(station_params(params)).fit(X[train & (stn == s)], y[train & (stn == s)]) for s in np.unique(stn[test])}
        fs = time.time() - t0
        t1 = time.time()
        p = np.full(int(test.sum()), np.nan)
        for s, m in models.items():
            p[stn[test] == s] = m.predict(X[test & (stn == s)])
        return p, fs, time.time() - t1, len(models), X.shape[1]
    m = make_gbm(params).fit(X[train], target_fwd(y[train], Xall[train], target))
    fs = time.time() - t0
    t1 = time.time()
    return target_inv(m.predict(X[test]), Xall[test], target), fs, time.time() - t1, 1, X.shape[1]


def stage_final(h, args):
    reg = load_registry().get(f"h{h}")
    if not reg:
        print(f"[final h={h}] WARNING: no registry entry: run the development stages first (using defaults)")
        reg = {}
    print(f"\n[final h={h}] {'DRY RUN on a pseudo split of 2019 (2022 NOT read)' if args.dry_run else 'reading 2022 for the first time; nothing is selected here'}")
    P = load_pool([2019] if args.dry_run else [2019, 2022], stations=6 if SMOKE else None)
    Xb, y, meta = get_xy(P, h)
    B, bc = block_features(P, h)
    Xall = pd.concat([Xb, B.loc[Xb.index]], axis=1)
    if args.dry_run:
        a = pd.Timestamp("2019-05-01")
        train, test = ((meta.ts + pd.Timedelta(hours=h)) < a).values, (meta.ts >= a).values
    else:
        train, test = (meta.year == 2019).values, (meta.year == 2022).values
    base = list(Xb.columns)
    blocks = reg.get("blocks", [])
    sel = base + sum([bc[b] for b in blocks], [])
    bp = reg.get("base_params", BASE_CONFIGS[1]); tp = reg.get("params", bp); sc = reg.get("scope", {})
    hyb = reg.get("hybrid")
    preds, cost = {}, {}

    def reg_model(name, p, fs, ps, nfit, nfeat):
        preds[name] = p
        cost[name] = dict(fit_seconds=round(fs, 1), predict_seconds=round(ps, 2), n_fits=nfit, n_features=nfeat)

    reg_model("Persistence", Xb.loc[test, "NO2_lag0"].values, 0, 0, 0, 1)
    reg_model("Seasonal naive", Xb.loc[test, "NO2_same_hour_yesterday"].values, 0, 0, 0, 1)
    reg_model("B0 baseline LightGBM (v4 features)", *fit_predict(Xall, y, meta, train, test, base, bp))
    reg_model("C1 + selected feature blocks", *fit_predict(Xall, y, meta, train, test, sel, bp))
    reg_model("C2 + tuned hyper-parameters", *fit_predict(Xall, y, meta, train, test, sel, tp))
    reg_model("C3 + scope choice", *fit_predict(Xall, y, meta, train, test, sel, tp, **sc))
    if hyb:
        X = Xall[sel]
        t0 = time.time()
        p1, p2 = hybrid_predict(X, y, meta, h, train, X[test], tp, hyb["stage1"])
        reg_model(f"C4 + hybrid residual correction ({hyb['stage1']})", p2, time.time() - t0, 0.0, 0, X.shape[1])
    if not args.no_reference:
        for nm, mk in (("Linear Regression", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())),
                       ("Ridge", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100.0))),
                       ("Random Forest", lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
                           n_estimators=120, min_samples_leaf=5, max_features=0.33, max_samples=0.5, n_jobs=-1, random_state=SEED)))):
            t0 = time.time(); m = mk().fit(Xall.loc[train, sel], y[train]); fs = time.time() - t0
            t1 = time.time(); p = m.predict(Xall.loc[test, sel]); reg_model(f"{nm} (selected features)", p, fs, time.time() - t1, 1, len(sel))
    yt = y[test].values
    days = meta.ts[test].dt.normalize().values
    bs = day_bootstrap(preds, yt, days, B=args.B)
    ref = "B0 baseline LightGBM (v4 features)"
    rows = []
    for k, p in preds.items():
        m = metrics(yt, p)
        r_ = {"model": k, "horizon": h, "n_test": int(test.sum()), **m, **cost[k]}
        if k != ref:
            dr = bs[k]["RMSE"] - bs[ref]["RMSE"]; d2 = bs[k]["R2"] - bs[ref]["R2"]
            r_.update({"dRMSE_vs_B0": m["RMSE"] - metrics(yt, preds[ref])["RMSE"], "dRMSE_lo": ci(dr)[0], "dRMSE_hi": ci(dr)[1],
                       "dR2_vs_B0": m["R2"] - metrics(yt, preds[ref])["R2"], "dR2_lo": ci(d2)[0], "dR2_hi": ci(d2)[1],
                       "improvement_confirmed": bool(ci(dr)[1] < 0)})
        rows.append(r_)
    R = pd.DataFrame(rows)
    d = OUT / ("final_dryrun" if args.dry_run else "final"); d.mkdir(parents=True, exist_ok=True)
    R.round(4).to_csv(d / f"h{h}_results.csv", index=False)
    stn = meta.station.values[test]
    cand = [k for k in preds if k.startswith("C")]
    st = pd.DataFrame({"station": sorted(set(stn))})
    for k in [ref] + cand:
        st[k] = [np.sqrt(np.mean((yt[stn == s] - preds[k][stn == s]) ** 2)) for s in st.station]
    st.round(4).to_csv(d / f"h{h}_station_rmse.csv", index=False)
    pd.DataFrame({"station": stn, "ts": meta.ts.values[test], "y": yt, **{k: v for k, v in preds.items()}}).to_csv(d / f"h{h}_predictions.csv.gz", index=False)
    pd.set_option("display.width", 220)
    print(R[["model", "RMSE", "MAE", "R2", "dRMSE_vs_B0", "dRMSE_lo", "dRMSE_hi", "improvement_confirmed", "fit_seconds", "n_fits"]].round(3).to_string(index=False))
    for k in cand:
        print(f"  stations with lower RMSE than B0 -- {k}: {int((st[k] < st[ref]).sum())} of {len(st)}")
    print("Saved to", d)


def main():
    global SMOKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["diagnose", "features", "tune", "scope", "hybrid", "final", "all_dev"])
    ap.add_argument("--horizons", nargs="*", type=int, default=[6])
    ap.add_argument("--n-configs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-reference", action="store_true", help="final stage: skip Linear/Ridge/Random Forest reference models")
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    SMOKE = a.smoke
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"=== r2_improvement | stage={a.stage} | horizons={a.horizons} | LightGBM available: {HAS_LGBM} | smoke={SMOKE} ===")
    if not HAS_LGBM:
        print("[warn] lightgbm missing -> HistGradientBoosting stand-in; results are only indicative")
    for h in a.horizons:
        if a.stage in ("diagnose", "all_dev"):
            stage_diagnose(h)
        if a.stage in ("features", "all_dev"):
            stage_features(h)
        if a.stage in ("tune", "all_dev"):
            stage_tune(h, a.n_configs)
        if a.stage in ("scope", "all_dev"):
            stage_scope(h)
        if a.stage in ("hybrid", "all_dev"):
            stage_hybrid(h)
        if a.stage == "final":
            stage_final(h, a)


if __name__ == "__main__":
    main()

