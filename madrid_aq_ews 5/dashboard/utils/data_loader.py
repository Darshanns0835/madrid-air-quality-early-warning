"""Cached Data Loaders for Madrid Air Quality Dashboard."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

import dashboard.config as cfg


@st.cache_data
def load_station_master():
    """Loads complete 24-station spatial master table with coords, pollution stats, and model errors."""
    path = cfg.SPATIAL_DIR / "station_master_spatial_table.csv"
    if path.exists():
        df = pd.read_csv(path)
        return df
    # Fallback to coords if master does not exist
    c_path = cfg.DATA_DIR / "station_coords.csv"
    if c_path.exists():
        return pd.read_csv(c_path)
    return pd.DataFrame()


@st.cache_data
def load_station_summary():
    """Loads station pollution summary statistics."""
    path = cfg.SPATIAL_DIR / "station_pollution_summary.csv"
    if path.exists():
        return pd.read_csv(path)
    return load_station_master()


@st.cache_data
def load_cluster_comparison():
    """Loads K-Means / DBSCAN cluster comparison summary."""
    path = cfg.SPATIAL_DIR / "cluster_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_station_model_perf():
    """Loads station-wise 6h model forecasting errors."""
    path = cfg.SPATIAL_DIR / "station_model_performance.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_pairwise_distance():
    """Loads 276 station pairwise distances and Pearson correlation coefficients."""
    path = cfg.SPATIAL_DIR / "pairwise_distance_correlation.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_spatial_correlation_matrix():
    """Loads 24x24 station spatial correlation matrix."""
    path = cfg.SPATIAL_DIR / "spatial_correlation_matrix.csv"
    if path.exists():
        df = pd.read_csv(path, index_col=0)
        return df
    return pd.DataFrame()


@st.cache_data
def load_r2_registry():
    """Loads leak-free R2 experiment registry."""
    path = cfg.R2_DIR / "registry.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_final_results(h=6):
    """Loads final model benchmark results for horizon h (1, 6, 24)."""
    path = cfg.R2_DIR / "final" / f"h{h}_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_station_rmse(h=6):
    """Loads station-wise RMSE table for horizon h."""
    path = cfg.R2_DIR / "final" / f"h{h}_station_rmse.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_hotspot_eval(h=6):
    """Loads hotspot early-warning classification results for horizon h."""
    path = cfg.HOTSPOT_DIR / f"h{h}_hotspot.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_hotspot_tradeoff(h=6):
    """Loads operating recall-target trade-off table for horizon h."""
    path = cfg.HOTSPOT_DIR / f"h{h}_tradeoff.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_shap_direction(h=6):
    """Loads SHAP direction and feature importance table for horizon h."""
    path = cfg.SHAP_DIR / f"h{h}" / "shap_direction.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_diurnal_and_weekly_aggregates():
    """
    Computes diurnal and day-of-week NO2 patterns from raw panel data.
    Aggregated and cached for instant dashboard rendering.
    """
    try:
        files = {
            2019: ("Mad_Station_2019.csv", 4344, "2019-01-01"),
            2022: ("Mad_Station_2022.csv", 4343, "2022-01-01")
        }
        N_ST = 24
        dfs = []
        for year, (fname, T, start) in files.items():
            p = cfg.DATA_DIR / fname
            if p.exists():
                d = pd.read_csv(p, usecols=["NO2"]).iloc[:T * N_ST].copy()
                d["station"] = np.tile(np.arange(N_ST), T)
                d["ts"] = pd.Timestamp(start) + pd.to_timedelta(np.repeat(np.arange(T), N_ST), unit="h")
                d["year"] = year
                d.loc[d["NO2"] <= 0, "NO2"] = np.nan
                dfs.append(d)

        if not dfs:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        df = pd.concat(dfs, ignore_index=True)
        df["hour"] = df["ts"].dt.hour
        df["dow"] = df["ts"].dt.day_name()
        df["month"] = df["ts"].dt.month_name()
        
        # Diurnal (hourly) aggregate
        diurnal = df.groupby(["hour", "year"])["NO2"].agg(["mean", "median", "std"]).reset_index()
        
        # Day of week aggregate
        days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekly = df.groupby(["dow", "year"])["NO2"].mean().unstack().reindex(days_order).reset_index()
        
        # Station-hour profile
        stn_diurnal = df.groupby(["station", "hour"])["NO2"].mean().reset_index()
        
        return diurnal, weekly, stn_diurnal
    except Exception as e:
        print(f"Error computing temporal aggregates: {e}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


@st.cache_data
def load_v7_forecasting():
    """Loads V7 multi-horizon forecasting benchmark results."""
    path = cfg.V7_DIR / "v7_forecasting_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_v7_hotspot():
    """Loads V7 multi-horizon hotspot classification benchmark results."""
    path = cfg.V7_DIR / "v7_hotspot_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_v7_shap():
    """Loads V7 TreeSHAP cross-model feature attribution rankings."""
    path = cfg.V7_DIR / "v7_shap_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_v7_weights():
    """Loads V7 learned ensemble weights."""
    path = cfg.V7_DIR / "v7_forecasting_ensemble_weights.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_replay_database():
    """Loads V8 multi-horizon historical replay database for the 2022 test set."""
    pq_path = cfg.V8_DIR / "historical_replay_data.parquet"
    if pq_path.exists():
        df = pd.read_parquet(pq_path)
        df["ts"] = pd.to_datetime(df["ts"])
        return df
    csv_path = cfg.V8_DIR / "historical_replay_data.csv.gz"
    if csv_path.exists():
        df = pd.read_csv(csv_path, compression="gzip")
        df["ts"] = pd.to_datetime(df["ts"])
        return df
    return pd.DataFrame()


@st.cache_data
def load_replay_episodes():
    """Loads V8 curated historical pollution episodes index."""
    path = cfg.V8_DIR / "historical_episodes_index.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


@st.cache_data
def get_replay_timestamps():
    """Loads unique sorted timestamps from the replay database."""
    df = load_replay_database()
    if not df.empty:
        return sorted(df["ts"].unique())
    return []

