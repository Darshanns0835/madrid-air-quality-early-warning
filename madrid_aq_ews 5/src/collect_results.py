"""Prints all result tables needed for the paper in one go (text only). Run from the project folder:
    python src/collect_results.py
Then copy EVERYTHING it prints and paste it into the chat."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "outputs" / "stage2_station"
SETS = ["no_exog", "weather", "traffic", "weather_traffic", "weather_fcst"]
BASELINES = ["Persistence", "Seasonal naive (same hour yesterday)"]
MODELS = ["Linear Regression", "Random Forest", "LightGBM", "LSTM"]
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def final_rows(reg):
    """The row used for each model in the paper: train+val if it exists, else train."""
    r = reg[reg.model.isin(BASELINES + MODELS)].copy()
    r["rank"] = r["fit"].map({"none": 0, "train+val": 0, "train": 1})
    return r.sort_values("rank").drop_duplicates(["feature_set", "model"])


for h in (1, 6, 24):
    d = BASE / f"h{h}_absolute"
    if not d.exists():
        print(f"\n######## horizon {h} h: folder not found ({d.name}) ########")
        continue
    print(f"\n################################ HORIZON {h} h ################################")
    reg = pd.read_csv(d / "results_regression.csv")
    fin = final_rows(reg)
    order = [m for m in BASELINES + MODELS if m in set(fin.model)]
    cols = [s for s in SETS if s in set(fin.feature_set)]
    for metric in ("RMSE", "MAE", "R2"):
        print(f"\n--- {metric} (final fit) ---")
        print(fin.pivot(index="model", columns="feature_set", values=metric).reindex(order)[cols].round(3).to_string())
    lst = reg[reg.model == "LSTM"][["feature_set", "fit", "RMSE", "MAE", "R2"]]
    if len(lst):
        print("\n--- LSTM: train-only vs refit ---")
        print(lst.round(3).to_string(index=False))
    nb = fin[~fin.model.isin(BASELINES + ["LSTM"])].sort_values("val_RMSE").groupby("feature_set").head(1)
    print("\n--- model chosen by validation error (without LSTM) ---")
    print(nb[["feature_set", "model", "val_RMSE", "RMSE", "R2"]].round(3).to_string(index=False))

    al = pd.read_csv(d / "results_hotspot_alerts.csv")
    c = al[al.model.str.contains("LightGBM classifier")][["feature_set", "precision", "recall", "F2", "PR_AUC"]]
    print("\n--- hotspot alerts: calibrated LightGBM classifier ---")
    print(c.round(3).to_string(index=False))
    for s in ("weather_traffic", "weather_fcst"):
        f = d / f"shap_importance_{s}.csv"
        if f.exists():
            print(f"\n--- SHAP top 10 ({s}) ---")
            print(pd.read_csv(f).head(10).round(3).to_string(index=False))

d1 = BASE / "h1_absolute"
for name in ("station_profiles.csv", "per_station_results.csv"):
    f = d1 / name
    if f.exists():
        print(f"\n################ {name} (h1) ################")
        print(pd.read_csv(f).round(3).to_string(index=False))
