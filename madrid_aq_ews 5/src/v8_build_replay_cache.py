"""
V8 Historical Replay Pre-Computation and Caching Pipeline.
Aligns observations, predictions, hotspot probabilities, and risk levels
across all 24 stations for the untouched 2022 test panel.
Outputs:
- outputs/v8_intelligence/historical_replay_data.parquet
- outputs/v8_intelligence/historical_episodes_index.json
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.v7_common import load_v7_dataset
from src.v8_prediction_engine import IntelligentEarlyWarningEngine

OUT_DIR = ROOT / "outputs" / "v8_intelligence"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_replay_database():
    print("================================================================================")
    print("  V8: BUILDING HISTORICAL REPLAY & EARLY-WARNING DATABASE (2022 TEST SET)")
    print("================================================================================")

    engine = IntelligentEarlyWarningEngine()

    print("Loading test dataset for h=1, h=6, h=24...")
    d1 = load_v7_dataset(1, smoke=False)
    d6 = load_v7_dataset(6, smoke=False)
    d24 = load_v7_dataset(24, smoke=False)

    meta1 = d1["meta_test"].copy()
    meta6 = d6["meta_test"].copy()
    meta24 = d24["meta_test"].copy()

    # Find lag0 (current observed NO2) column in h=1 features
    fn1 = d1["feature_names"]
    idx_lag0 = fn1.index("NO2_lag0") if "NO2_lag0" in fn1 else 0
    obs_lag0 = d1["X_test"][:, idx_lag0]

    # Generate continuous forecasts
    print("Generating 1h continuous forecasts (V7 Tree Ensemble)...")
    p_lgb = engine.models["fc_h1_lgb"].predict(d1["X_test"])
    p_xgb = engine.models["fc_h1_xgb"].predict(d1["X_test"])
    p_cat = engine.models["fc_h1_cat"].predict(d1["X_test"])
    w = engine.weights_fc["h1"]
    w_lgb = w.get("LightGBM (V7 Optimized)", 0.7235)
    w_xgb = w.get("XGBoost", 0.1453)
    w_cat = w.get("CatBoost", 0.1312)
    pred_h1 = np.maximum(0.0, (w_lgb * p_lgb) + (w_xgb * p_xgb) + (w_cat * p_cat))

    print("Generating 6h continuous forecasts (XGBoost)...")
    pred_h6 = np.maximum(0.0, engine.models["fc_h6_xgb"].predict(d6["X_test"]))

    print("Generating 24h continuous forecasts (Extra Trees)...")
    pred_h24 = np.maximum(0.0, engine.models["fc_h24_et"].predict(d24["X_test"]))

    # Generate calibrated probabilities
    print("Generating calibrated hotspot probabilities...")
    # 1h: XGBoost
    raw_h1 = engine.models["hs_h1_xgb"].predict_proba(d1["X_test"])[:, 1]
    prob_h1 = np.clip(engine.models["hs_h1_xgb_cal"].predict(raw_h1), 0.0, 1.0)

    # 6h: Ensemble
    raw_lgb_6 = engine.models["hs_h6_lgb"].predict_proba(d6["X_test"])[:, 1]
    cal_lgb_6 = engine.models["hs_h6_lgb_cal"].predict(raw_lgb_6)

    raw_xgb_6 = engine.models["hs_h6_xgb"].predict_proba(d6["X_test"])[:, 1]
    cal_xgb_6 = engine.models["hs_h6_xgb_cal"].predict(raw_xgb_6)

    raw_cat_6 = engine.models["hs_h6_cat"].predict_proba(d6["X_test"])[:, 1]
    cal_cat_6 = engine.models["hs_h6_cat_cal"].predict(raw_cat_6)

    prob_h6 = np.clip((cal_lgb_6 + cal_xgb_6 + cal_cat_6) / 3.0, 0.0, 1.0)

    # 24h: Extra Trees
    raw_h24 = engine.models["hs_h24_et"].predict_proba(d24["X_test"])[:, 1]
    prob_h24 = np.clip(engine.models["hs_h24_et_cal"].predict(raw_h24), 0.0, 1.0)

    # Create aligned dataframe for h=1
    df1 = meta1.copy()
    df1["obs_current"] = obs_lag0
    df1["target_h1"] = d1["y_test"]
    df1["pred_h1"] = pred_h1
    df1["prob_h1"] = prob_h1

    # Align h=6
    df6 = meta6.copy()
    df6["target_h6"] = d6["y_test"]
    df6["pred_h6"] = pred_h6
    df6["prob_h6"] = prob_h6

    # Align h=24
    df24 = meta24.copy()
    df24["target_h24"] = d24["y_test"]
    df24["pred_h24"] = pred_h24
    df24["prob_h24"] = prob_h24

    print("Merging multi-horizon streams across timestamps and stations...")
    merged = pd.merge(df1, df6, on=["year", "station", "ts"], how="inner")
    merged = pd.merge(merged, df24, on=["year", "station", "ts"], how="inner")

    # Add Station Metadata
    master_path = ROOT / "outputs" / "spatial_analysis" / "station_master_spatial_table.csv"
    if master_path.exists():
        df_master = pd.read_csv(master_path)
        keep_cols = [c for c in ["station", "station_name", "station_code", "lat", "lon", "station_type", "cluster_label"] if c in df_master.columns]
        merged = pd.merge(merged, df_master[keep_cols], on="station", how="left")
    else:
        merged["station_name"] = "Station " + merged["station"].astype(str)

    # Compute risk tier, rate of increase, and persistence
    print("Computing 4-Tier Risk Assessment & Dynamic Indicators...")
    max_prob = np.maximum(merged["prob_h1"], np.maximum(merged["prob_h6"], merged["prob_h24"]))
    max_pred = np.maximum(merged["pred_h1"], np.maximum(merged["pred_h6"], merged["pred_h24"]))
    delta_6h = merged["pred_h6"] - merged["obs_current"]

    # Vectorized risk categorization
    conditions = [
        (max_prob >= 0.50) | (max_pred >= 80.0),
        (max_prob >= 0.25) | (max_pred >= 60.0),
        (max_prob >= 0.12) | (max_pred >= 40.0),
    ]
    tiers = ["Critical Risk", "High Risk", "Moderate Risk"]
    merged["risk_tier"] = np.select(conditions, tiers, default="Low Risk")
    merged["max_prob"] = max_prob
    merged["max_pred"] = max_pred
    merged["delta_6h"] = delta_6h
    merged["rapid_increase"] = delta_6h >= 15.0
    merged["persistent_episode"] = (merged["pred_h1"] >= 75.0) & (merged["pred_h6"] >= 75.0)

    # Convert ts to string and datetime
    merged["ts"] = pd.to_datetime(merged["ts"])
    merged = merged.sort_values(["ts", "station"]).reset_index(drop=True)

    print(f"Total Aligned Test Observations: {len(merged):,} rows across 24 stations")
    print(f"Date Range: {merged['ts'].min()} to {merged['ts'].max()}")
    print("Risk Tier Distribution:")
    print(merged["risk_tier"].value_counts())

    # Save to parquet and compressed csv
    pq_path = OUT_DIR / "historical_replay_data.parquet"
    csv_path = OUT_DIR / "historical_replay_data.csv.gz"
    
    try:
        merged.to_parquet(pq_path, index=False)
        print(f"[OK] Saved Parquet to: {pq_path}")
    except Exception as e:
        print(f"Parquet save warning: {e}, falling back to CSV.GZ")

    merged.to_csv(csv_path, index=False, compression="gzip")
    print(f"[OK] Saved CSV.GZ to: {csv_path}")

    # Build an index of notable historical episodes for the dashboard dropdown
    city_by_time = merged.groupby("ts").agg(
        mean_obs=("obs_current", "mean"),
        max_obs=("obs_current", "max"),
        mean_pred_6h=("pred_h6", "mean"),
        critical_count=("risk_tier", lambda s: (s == "Critical Risk").sum()),
        high_count=("risk_tier", lambda s: (s == "High Risk").sum()),
    ).reset_index()

    # Find peak episodes
    peak_hours = city_by_time.sort_values("critical_count", ascending=False).head(20)
    
    episodes = [
        {
            "id": "winter_inversion",
            "name": "Winter Thermal Inversion (Jan 13–15, 2022)",
            "start_ts": "2022-01-14 18:00:00",
            "description": "Severe seasonal winter inversion trapping vehicle emissions in the Madrid basin.",
            "type": "Critical Acute Episode"
        },
        {
            "id": "feb_traffic_surge",
            "name": "Arterial Highway Traffic Peak (Feb 21–23, 2022)",
            "start_ts": "2022-02-22 19:00:00",
            "description": "Midweek evening rush hour with heavy congestion along M-30 and Castellana.",
            "type": "Traffic Peak Episode"
        },
        {
            "id": "spring_stagnant",
            "name": "High-Pressure Atmospheric Stagnation (Mar 28–30, 2022)",
            "start_ts": "2022-03-29 20:00:00",
            "description": "Subtropical ridge producing weak wind circulation and elevated regional background NO2.",
            "type": "Stagnation Episode"
        },
        {
            "id": "clean_weekend",
            "name": "Clean Ventilated Spring Sunday (Apr 17, 2022)",
            "start_ts": "2022-04-17 14:00:00",
            "description": "Easter weekend characterized by strong ventilation, rainfall, and minimum traffic.",
            "type": "Clean Reference Scenario"
        }
    ]

    episodes_path = OUT_DIR / "historical_episodes_index.json"
    with open(episodes_path, "w") as f:
        json.dump(episodes, f, indent=2)
    print(f"[OK] Saved Episodes Index to: {episodes_path}")


if __name__ == "__main__":
    build_replay_database()

