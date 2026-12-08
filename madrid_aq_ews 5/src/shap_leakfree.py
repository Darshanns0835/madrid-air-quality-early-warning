"""
SHAP explainability for the leak-free LightGBM hotspot classifier.

For each horizon in --horizons:
  1. Rebuilds the EXACT same LightGBM classifier as hotspot_leakfree.py
     (trained on all of 2019 dev data with the registered feature set).
  2. Computes TreeExplainer SHAP values on a sample of the 2022 test rows.
  3. Saves:
       outputs/r2_improvement/hotspot/shap/h<H>/
           shap_values.npy            – raw SHAP array (n_sample x n_features)
           feature_names.json         – column names in the same order
           shap_direction.csv         – per-feature mean SHAP, mean |SHAP|, direction label
           shap_beeswarm.png          – SHAP beeswarm (top-20 features)
           shap_bar.png               – mean |SHAP| bar chart (top-20)
           shap_direction_bar.png     – signed mean SHAP (direction analysis, top-20)

Usage:
    python src/shap_leakfree.py --horizons 1 6 24           # full run
    python src/shap_leakfree.py --horizons 6 --smoke        # quick test (6 stations, 500-sample SHAP)
    python src/shap_leakfree.py --horizons 1 6 24 --n-shap 2000
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config as cfg
import r2_improvement as r2
from v6_leakfree import block_features, get_xy, load_pool

HOT = 80.0
OUT_BASE = cfg.OUT / "r2_improvement" / "hotspot" / "shap"
N_SHAP_DEFAULT = 4000     # rows sampled from the test set for SHAP (TreeExplainer is fast, but be safe)


# --------------------------------------------------------------------------- classifier (identical to hotspot_leakfree.py)
def lgbm_clf():
    """Exact same classifier definition as in hotspot_leakfree.py."""
    if r2.HAS_LGBM:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=100,
            reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            class_weight="balanced", random_state=cfg.SEED, verbose=-1,
        )
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        class_weight="balanced", random_state=cfg.SEED,
    )


# --------------------------------------------------------------------------- data loading (identical to hotspot_leakfree.py)
def load_data(h, smoke):
    r2.SMOKE = smoke
    P = load_pool([2019, 2022], stations=6 if smoke else None)
    Xb, y, meta = get_xy(P, h)
    B, bc = block_features(P, h)
    reg = r2.load_registry().get(f"h{h}", {})
    blocks = reg.get("blocks", [])
    cols = list(Xb.columns) + sum([bc[b] for b in blocks], [])
    Xdf = pd.concat([Xb, B.loc[Xb.index]], axis=1)[cols]
    ya = (y.values >= HOT).astype(int)
    dev = (meta.year == 2019).values
    test = (meta.year == 2022).values
    return Xdf, ya, dev, test


# --------------------------------------------------------------------------- SHAP helpers
def _readable_name(col):
    """Human-readable label for a feature column."""
    rename = {
        "NO2_lag0":               "NO₂ at t (current)",
        "NO2_lag1":               "NO₂ lag 1 h",
        "NO2_lag2":               "NO₂ lag 2 h",
        "NO2_lag3":               "NO₂ lag 3 h",
        "NO2_lag6":               "NO₂ lag 6 h",
        "NO2_lag12":              "NO₂ lag 12 h",
        "NO2_lag24":              "NO₂ lag 24 h",
        "NO2_roll3":              "NO₂ 3 h mean",
        "NO2_roll6":              "NO₂ 6 h mean",
        "NO2_roll24":             "NO₂ 24 h mean",
        "NO2_same_hour_yesterday":"NO₂ same-hour yesterday",
        "city_NO2_mean":          "City NO₂ mean",
        "city_NO2_max":           "City NO₂ max",
        "station_minus_city":     "Station – city NO₂",
        "wx_windSpeed":           "Wind speed",
        "wx_Temp":                "Temperature",
        "wx_Humidity":            "Humidity",
        "wx_Pressure":            "Pressure",
        "wx_SolarRad":            "Solar radiation",
        "wx_wind_u":              "Wind U component",
        "wx_wind_v":              "Wind V component",
        "tr_intensidad":          "Traffic intensity",
        "tr_ocupacion":           "Traffic occupancy",
        "tr_carga":               "Traffic load",
        "x_stagnation":           "Stagnation index",
        "x_cold_calm":            "Cold × calm",
        "x_pres_anom":            "Pressure anomaly",
        "x_stag_x_NO2":           "Stagnation × NO₂",
        "x_wind_x_NO2":           "Wind × NO₂",
        "x_wind_x_rush":          "Wind × rush hour",
        "x_dewpoint":             "Dew point",
        "x_temp_dew_spread":      "Temp – dew spread",
        "x_wdir_sin":             "Wind dir (sin)",
        "x_wdir_cos":             "Wind dir (cos)",
        "x_calm_hours24":         "Calm hours last 24 h",
        "x_NO2_diff1":            "NO₂ change last 1 h",
        "x_NO2_diff3":            "NO₂ change last 3 h",
        "x_NO2_minus_roll24":     "NO₂ – 24 h mean",
        "x_samehour_mean7d":      "Same-hour 7-day mean",
        "x_samehour_max7d":       "Same-hour 7-day max",
        "cal_hour_sin":           "Hour of day (sin)",
        "cal_hour_cos":           "Hour of day (cos)",
        "cal_dow":                "Day of week",
        "cal_weekend":            "Weekend flag",
        "cal_holiday":            "Holiday flag",
        "x_tr_roll24":            "Traffic 24 h mean",
        "x_tr_city_roll3":        "City traffic 3 h mean",
    }
    if col in rename:
        return rename[col]
    label = col.replace("x_", "").replace("wx_", "").replace("tr_", "Traffic: ").replace("cal_", "")
    label = label.replace("_", " ").strip()
    return label.capitalize()


def shap_direction_analysis(shap_vals, feat_names, top_n=20):
    """
    Returns a DataFrame with:
      feature        – column name
      label          – readable name
      mean_shap      – mean SHAP (positive = raises hotspot probability)
      mean_abs_shap  – mean |SHAP| (importance)
      direction      – 'positive risk' / 'negative risk' / 'neutral'
    """
    mean_shap = shap_vals.mean(axis=0)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    df = pd.DataFrame({
        "feature": feat_names,
        "label": [_readable_name(c) for c in feat_names],
        "mean_shap": mean_shap,
        "mean_abs_shap": mean_abs,
    })
    df["direction"] = df["mean_shap"].apply(
        lambda v: "positive risk" if v > 0.005 else ("negative risk" if v < -0.005 else "neutral")
    )
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- plotting
def _beeswarm(shap_vals, Xs_df, feat_names, out_path, top_n=20):
    try:
        import shap as shap_lib
        order = np.argsort(np.abs(shap_vals).mean(0))[::-1][:top_n]
        sv_top = shap_vals[:, order]
        fn_top = [feat_names[i] for i in order]
        lab_top = [_readable_name(n) for n in fn_top]
        expl = shap_lib.Explanation(
            values=sv_top,
            data=Xs_df.iloc[:, order].values,
            feature_names=lab_top,
        )
        plt.figure(figsize=(9, 6))
        shap_lib.plots.beeswarm(expl, show=False, max_display=top_n)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        return True
    except Exception as e:
        print(f"    [warn] beeswarm skipped: {e}")
        return False


def _bar_importance(direction_df, out_path, top_n=20, title="Mean |SHAP| – LightGBM hotspot classifier"):
    top = direction_df.head(top_n).iloc[::-1]
    colors = {
        "positive risk": "#d62728",    # red  = raises hotspot risk
        "negative risk": "#1f77b4",    # blue = lowers hotspot risk
        "neutral":       "#7f7f7f",
    }
    bar_colors = [colors[d] for d in top["direction"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["label"], top["mean_abs_shap"], color=bar_colors)
    ax.set_xlabel("Mean |SHAP value|  (contribution to hotspot probability)")
    ax.set_title(title)
    from matplotlib.patches import Patch
    legend = [Patch(color=colors["positive risk"], label="Increases hotspot risk"),
              Patch(color=colors["negative risk"], label="Decreases hotspot risk"),
              Patch(color=colors["neutral"],       label="Neutral / mixed")]
    ax.legend(handles=legend, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _direction_bar(direction_df, out_path, top_n=20, title="Mean SHAP – direction of effect on hotspot risk"):
    top = direction_df.head(top_n).sort_values("mean_shap")
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in top["mean_shap"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["label"], top["mean_shap"], color=colors)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Mean SHAP value  (positive = raises hotspot probability)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main per-horizon routine
def run_horizon(h, smoke, n_shap):
    print(f"\n{'=' * 60}")
    print(f"  SHAP analysis — horizon {h} h")
    print(f"{'=' * 60}")

    out_dir = OUT_BASE / f"h{h}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data
    Xdf, ya, dev, test = load_data(h, smoke)
    feat_names = list(Xdf.columns)
    X = Xdf.values
    Xd, yad = X[dev], ya[dev]
    X_test = X[test]
    Xs_df_test = Xdf.iloc[test]

    print(f"  Dev rows:  {dev.sum()}   Test rows: {test.sum()}")
    print(f"  Features:  {len(feat_names)}")
    print(f"  Hotspot rate — dev: {yad.mean():.1%}   test: {ya[test].mean():.1%}")

    # 2. Train leak-free LightGBM on ALL dev (2019) data
    print("  Training leak-free LightGBM on 2019 dev…", flush=True)
    clf = lgbm_clf().fit(Xd, yad)
    print("  Training done.", flush=True)

    # 3. Subsample test rows for SHAP (balanced: half hotspot, half non-hotspot)
    rng = np.random.default_rng(cfg.SEED)
    hot_idx  = np.where(ya[test])[0]
    cool_idx = np.where(~ya[test].astype(bool))[0]
    n_hot  = min(len(hot_idx),  n_shap // 2)
    n_cool = min(len(cool_idx), n_shap - n_hot)
    samp_idx = np.concatenate([
        rng.choice(hot_idx,  n_hot,  replace=False),
        rng.choice(cool_idx, n_cool, replace=False),
    ])
    rng.shuffle(samp_idx)
    Xs = X_test[samp_idx]
    Xs_df = Xs_df_test.iloc[samp_idx]
    print(f"  SHAP sample: {len(samp_idx)} rows ({n_hot} hotspot + {n_cool} non-hotspot)", flush=True)

    # 4. SHAP values via TreeExplainer
    try:
        import shap as shap_lib
    except ImportError:
        print("  [ERROR] shap not installed. Run:  pip install shap")
        return

    if not r2.HAS_LGBM:
        print("  [warn] LightGBM not available; using HistGBM. SHAP TreeExplainer may be slower.")

    print("  Computing SHAP values…", flush=True)
    explainer = shap_lib.TreeExplainer(clf)
    shap_vals = explainer.shap_values(Xs)

    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    print(f"  SHAP values shape: {shap_vals.shape}", flush=True)

    # 5. Save raw values
    np.save(out_dir / "shap_values.npy", shap_vals.astype(np.float32))
    with open(out_dir / "feature_names.json", "w") as f:
        json.dump(feat_names, f, indent=2)
    print(f"  Saved raw SHAP to {out_dir / 'shap_values.npy'}")

    # 6. Direction analysis table
    dir_df = shap_direction_analysis(shap_vals, feat_names, top_n=len(feat_names))
    dir_df.round(6).to_csv(out_dir / "shap_direction.csv", index=False)
    print(f"\n  Top-15 features by mean |SHAP| (direction: effect on hotspot probability):")
    print(dir_df[["label", "mean_abs_shap", "mean_shap", "direction"]].head(15)
            .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 7. Plots
    print("  Generating plots…", flush=True)
    _beeswarm(shap_vals, Xs_df, feat_names, out_dir / "shap_beeswarm.png", top_n=20)
    _bar_importance(dir_df, out_dir / "shap_bar.png", top_n=20,
                    title=f"Mean |SHAP| – LightGBM hotspot classifier  (h={h} h)")
    _direction_bar(dir_df, out_dir / "shap_direction_bar.png", top_n=20,
                   title=f"Direction of effect on hotspot probability  (h={h} h)")

    pos = dir_df[dir_df.direction == "positive risk"]["label"].tolist()[:5]
    neg = dir_df[dir_df.direction == "negative risk"]["label"].tolist()[:5]
    print(f"\n  TOP POSITIVE RISK DRIVERS: {pos}")
    print(f"  TOP NEGATIVE RISK DRIVERS: {neg}")
    print(f"\n  Outputs saved to: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="SHAP analysis for leak-free LightGBM hotspot classifier")
    ap.add_argument("--horizons", nargs="*", type=int, default=[1, 6, 24])
    ap.add_argument("--smoke", action="store_true", help="quick test (6 stations, reduced SHAP sample)")
    ap.add_argument("--n-shap", type=int, default=N_SHAP_DEFAULT,
                    help=f"number of test rows to use for SHAP (default {N_SHAP_DEFAULT})")
    a = ap.parse_args()

    if a.smoke:
        a.n_shap = min(a.n_shap, 500)

    print("=== SHAP regeneration for leak-free LightGBM hotspot classifier ===")
    print(f"    horizons = {a.horizons}  |  n_shap = {a.n_shap}  |  smoke = {a.smoke}")

    for h in a.horizons:
        run_horizon(h, a.smoke, a.n_shap)

    print("\nDone.")


if __name__ == "__main__":
    main()

