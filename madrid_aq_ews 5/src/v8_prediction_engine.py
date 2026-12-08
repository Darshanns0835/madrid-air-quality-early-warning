"""
V8 Intelligent Air Quality Early-Warning Engine.
Loads the actual saved best models from V7 benchmarking:
- 1-hour NO2 Forecast: V7 Tree Ensemble (LGBM V7 + XGBoost + CatBoost)
- 6-hour NO2 Forecast: XGBoost
- 24-hour NO2 Forecast: Extra Trees
- 1-hour Hotspot: XGBoost (Calibrated, Isotonic)
- 6-hour Hotspot: V7 Tree Ensemble (Calibrated blend)
- 24-hour Hotspot: Extra Trees (Calibrated, Isotonic)

Implements multi-tier risk classification, rate-of-increase detection,
persistent episode tracking, and actionable municipal early-warning recommendations.
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

# Suppress matplotlib warnings
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "outputs" / "v7_benchmark" / "models"
V7_OUT = ROOT / "outputs" / "v7_benchmark"


class IntelligentEarlyWarningEngine:
    """
    Production-grade prediction and early-warning engine for Greater Madrid.
    """
    def __init__(self, models_dir=MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.thresholds = {}
        self.weights_fc = {}
        self.weights_hs = {}
        self._load_models_and_config()

    def _load_models_and_config(self):
        """Loads all selected winning models, calibrators, and decision thresholds."""
        print("  [V8 Engine] Loading selected best models...")

        # 1. 1h Forecasting: V7 Tree Ensemble (LGBM V7 + XGB + CatB)
        self.models["fc_h1_lgb"] = joblib.load(self.models_dir / "forecasting_h1_lightgbm_v7_optimized.joblib")
        self.models["fc_h1_xgb"] = joblib.load(self.models_dir / "forecasting_h1_xgboost.joblib")
        self.models["fc_h1_cat"] = joblib.load(self.models_dir / "forecasting_h1_catboost.joblib")

        # 2. 6h Forecasting: XGBoost
        self.models["fc_h6_xgb"] = joblib.load(self.models_dir / "forecasting_h6_xgboost.joblib")

        # 3. 24h Forecasting: Extra Trees
        self.models["fc_h24_et"] = joblib.load(self.models_dir / "forecasting_h24_extra_trees.joblib")

        # 4. 1h Hotspot: XGBoost Calibrated
        h1_dict = joblib.load(self.models_dir / "hotspot_h1_xgboost_calibrated.joblib")
        self.models["hs_h1_xgb"] = h1_dict["model"]
        self.models["hs_h1_xgb_cal"] = h1_dict["calibrator"]
        self.thresholds["hs_h1"] = float(h1_dict["threshold"])

        # 5. 6h Hotspot: V7 Tree Ensemble (LGBM V7 + XGB + CatB)
        h6_lgb = joblib.load(self.models_dir / "hotspot_h6_lightgbm_v7_optimized.joblib")
        h6_xgb = joblib.load(self.models_dir / "hotspot_h6_xgboost_calibrated.joblib")
        h6_cat = joblib.load(self.models_dir / "hotspot_h6_catboost_calibrated.joblib")
        self.models["hs_h6_lgb"] = h6_lgb["model"]
        self.models["hs_h6_lgb_cal"] = h6_lgb["calibrator"]
        self.models["hs_h6_xgb"] = h6_xgb["model"]
        self.models["hs_h6_xgb_cal"] = h6_xgb["calibrator"]
        self.models["hs_h6_cat"] = h6_cat["model"]
        self.models["hs_h6_cat_cal"] = h6_cat["calibrator"]
        self.thresholds["hs_h6"] = 0.1588  # Tuned OOF ensemble threshold

        # 6. 24h Hotspot: Extra Trees Calibrated
        h24_dict = joblib.load(self.models_dir / "hotspot_h24_extra_trees_calibrated.joblib")
        self.models["hs_h24_et"] = h24_dict["model"]
        self.models["hs_h24_et_cal"] = h24_dict["calibrator"]
        self.thresholds["hs_h24"] = float(h24_dict["threshold"])

        # Weights
        w_fc_path = V7_OUT / "v7_forecasting_ensemble_weights.json"
        if w_fc_path.exists():
            with open(w_fc_path) as f:
                w_all = json.load(f)
                self.weights_fc["h1"] = w_all.get("h1", {"LightGBM (V7 Optimized)": 0.7235, "XGBoost": 0.1453, "CatBoost": 0.1312})
        else:
            self.weights_fc["h1"] = {"LightGBM (V7 Optimized)": 0.7235, "XGBoost": 0.1453, "CatBoost": 0.1312}

        print("  [V8 Engine] Ready with 6 multi-horizon prediction pipelines.")

    def _clean_input(self, X):
        """
        Safely sanitizes input matrices: converts to 2D numpy array,
        replaces NaNs with column medians or zeros, and clips infinities.
        Prevents model crashes caused by missing sensor telemetry.
        """
        if X is None:
            return np.zeros((1, 10))
        X_arr = np.array(X, dtype=float, copy=True)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if np.isnan(X_arr).any() or np.isinf(X_arr).any():
            # Replace NaNs with column medians if available, otherwise 0.0
            with np.errstate(all="ignore"):
                col_medians = np.nanmedian(X_arr, axis=0)
                col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
            inds = np.where(np.isnan(X_arr))
            X_arr[inds] = np.take(col_medians, inds[1])
            X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=1000.0, neginf=0.0)
        return X_arr

    def predict_forecasts(self, X_h1, X_h6, X_h24):
        """
        Generates continuous NO2 concentration forecasts across 1h, 6h, and 24h horizons.
        """
        X_h1_c = self._clean_input(X_h1)
        X_h6_c = self._clean_input(X_h6)
        X_h24_c = self._clean_input(X_h24)

        # Horizon 1h: V7 Tree Ensemble
        p_lgb = self.models["fc_h1_lgb"].predict(X_h1_c)
        p_xgb = self.models["fc_h1_xgb"].predict(X_h1_c)
        p_cat = self.models["fc_h1_cat"].predict(X_h1_c)
        w = self.weights_fc["h1"]
        w_lgb = w.get("LightGBM (V7 Optimized)", 0.7235)
        w_xgb = w.get("XGBoost", 0.1453)
        w_cat = w.get("CatBoost", 0.1312)
        pred_h1 = (w_lgb * p_lgb) + (w_xgb * p_xgb) + (w_cat * p_cat)

        # Horizon 6h: XGBoost
        pred_h6 = self.models["fc_h6_xgb"].predict(X_h6_c)

        # Horizon 24h: Extra Trees
        pred_h24 = self.models["fc_h24_et"].predict(X_h24_c)

        return np.maximum(0.0, pred_h1), np.maximum(0.0, pred_h6), np.maximum(0.0, pred_h24)

    def predict_hotspot_probabilities(self, X_h1, X_h6, X_h24):
        """
        Generates out-of-fold calibrated hotspot probabilities (NO2 >= 80 ug/m3).
        """
        X_h1_c = self._clean_input(X_h1)
        X_h6_c = self._clean_input(X_h6)
        X_h24_c = self._clean_input(X_h24)

        # Horizon 1h: XGBoost Calibrated
        raw_h1 = self.models["hs_h1_xgb"].predict_proba(X_h1_c)[:, 1]
        prob_h1 = self.models["hs_h1_xgb_cal"].predict(raw_h1)

        # Horizon 6h: V7 Tree Ensemble Blend
        raw_lgb = self.models["hs_h6_lgb"].predict_proba(X_h6_c)[:, 1]
        cal_lgb = self.models["hs_h6_lgb_cal"].predict(raw_lgb)

        raw_xgb = self.models["hs_h6_xgb"].predict_proba(X_h6_c)[:, 1]
        cal_xgb = self.models["hs_h6_xgb_cal"].predict(raw_xgb)

        raw_cat = self.models["hs_h6_cat"].predict_proba(X_h6_c)[:, 1]
        cal_cat = self.models["hs_h6_cat_cal"].predict(raw_cat)

        prob_h6 = (cal_lgb + cal_xgb + cal_cat) / 3.0

        # Horizon 24h: Extra Trees Calibrated
        raw_h24 = self.models["hs_h24_et"].predict_proba(X_h24_c)[:, 1]
        prob_h24 = self.models["hs_h24_et_cal"].predict(raw_h24)

        return (
            np.clip(prob_h1, 0.0, 1.0),
            np.clip(prob_h6, 0.0, 1.0),
            np.clip(prob_h24, 0.0, 1.0),
        )

    @staticmethod
    def assess_risk(prob_h1, prob_h6, prob_h24, pred_h1, pred_h6, pred_h24, current_no2=None):
        """
        Synthesizes multi-horizon probabilities and levels into a 4-Tier Risk Assessment:
        - Low Risk (Green)
        - Moderate Risk (Cyan/Amber)
        - High Risk (Orange)
        - Critical Risk (Red)
        """
        max_prob = max(prob_h1, prob_h6, prob_h24)
        max_pred = max(pred_h1, pred_h6, pred_h24)

        # 4-Tier Determination
        if max_prob >= 0.50 or max_pred >= 80.0:
            tier = "Critical Risk"
            color = "#ef4444"
            badge = "badge-rose"
        elif max_prob >= 0.25 or max_pred >= 60.0:
            tier = "High Risk"
            color = "#f97316"
            badge = "badge-amber"
        elif max_prob >= 0.12 or max_pred >= 40.0:
            tier = "Moderate Risk"
            color = "#00d2ff"
            badge = "badge-cyan"
        else:
            tier = "Low Risk"
            color = "#10b981"
            badge = "badge-emerald"

        # Rate of increase indicator
        if current_no2 is not None and not np.isnan(current_no2):
            delta_6h = pred_h6 - current_no2
            rapid_increase = delta_6h >= 15.0
        else:
            delta_6h = pred_h6 - pred_h1
            rapid_increase = delta_6h >= 15.0

        # Persistent episode indicator: multi-horizon exceedance
        persistent_episode = (pred_h1 >= 75.0 and pred_h6 >= 75.0) or (prob_h1 >= 0.4 and prob_h6 >= 0.4)

        return {
            "tier": tier,
            "color": color,
            "badge": badge,
            "max_probability": max_prob,
            "max_concentration": max_pred,
            "delta_6h": delta_6h,
            "rapid_increase": rapid_increase,
            "persistent_episode": persistent_episode,
            "recommended_actions": IntelligentEarlyWarningEngine.get_recommended_actions(tier, rapid_increase),
        }

    @staticmethod
    def get_recommended_actions(tier, rapid_increase=False):
        """Returns protocol-driven municipal precautionary actions."""
        actions = []
        if tier == "Critical Risk":
            actions.append("🚨 Emergency Protocol: Restrict high-emission heavy goods vehicles on M-30 and radial arteries.")
            actions.append("🚌 Public Transit: Deploy supplemental electric bus shuttles along congested central axes.")
            actions.append("🏥 Public Health Advisory: Children, elderly, and asthmatic residents avoid prolonged outdoor physical exertion.")
            actions.append("🅿️ Speed Limit & Parking: Enforce 70 km/h speed limit on arterial expressways; suspend on-street non-resident parking.")
        elif tier == "High Risk":
            actions.append("⚠️ Precautionary Traffic Alert: Activate dynamic VMS message signs advising peripheral bypasses.")
            actions.append("🌿 Low-Emission Enforcement: Strict enforcement of Madrid Central LEZ access permits.")
            actions.append("🏫 School Advisory: Recommend indoor physical education activities during peak late afternoon hours.")
        elif tier == "Moderate Risk":
            actions.append("🔍 Enhanced Monitoring: Heighten telemetry sampling frequency across arterial corridor stations.")
            actions.append("🚲 Modal Shift Incentive: Promote public bike-share (BiciMAD) and regional metro utilization.")
        else:
            actions.append("✅ Routine Operations: Air quality meets standard urban background guidelines. Continue standard monitoring.")

        if rapid_increase and tier != "Critical Risk":
            actions.insert(0, "⚡ Surge Warning: Rapid pollution increase detected (>15 µg/m³ rise within 6 hours). Pre-position traffic management.")

        return actions

