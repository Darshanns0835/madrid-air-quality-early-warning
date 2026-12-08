# Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data

**Degree / Program:** MSc Data Science Research Project  
**Author:** Darshan NS  
**Location:** Greater Madrid, Spain  
**Version:** V8 – Operational Intelligent Early-Warning Platform (Frozen for Journal Submission)  
**Status:** Completed, Verified, and Ready for Journal Manuscript Preparation  

---

## 1. Project Overview

This research study establishes an operational, explainable spatiotemporal machine learning early-warning framework for predicting acute Nitrogen Dioxide ($\text{NO}_2$) pollution hotspots in the Municipality of Madrid. 

The framework fuses multi-source urban telemetry—including regulatory air-quality monitoring stations, urban traffic induction loop detectors, and boundary-layer meteorological observations—to deliver:
1. **Multi-Horizon Continuous Forecasting:** Hourly $\text{NO}_2$ concentrations across $1$-hour (reactive), $6$-hour (tactical early warning), and $24$-hour (day-ahead planning) lead times.
2. **Calibrated Acute Hotspot Early Warning:** Probabilistic exceedance warning ($\text{NO}_2 \ge 80\,\mu\text{g/m}^3$) utilizing out-of-fold Isotonic Regression calibration and asymmetric $F_2$-score threshold optimization (weighting recall twice as heavily as precision to protect public health).
3. **Dynamic Threat Detection:** Automated identification of rapid pollution surges ($\Delta \text{NO}_2 \ge +15\,\mu\text{g/m}^3$ within 6 hours) and persistent multi-hour exceedance episodes.
4. **Explainable AI (TreeSHAP):** Physics-consistent attribution of spatiotemporal memory, atmospheric dispersion, and local traffic forcing across diverse tree architectures.
5. **Interactive Environmental Intelligence Dashboard:** An 8-page command center featuring high-contrast geospatial maps, historical replay simulation, station dossiers, and municipal protocol recommendations.

---

## 2. Software & Hardware Requirements

### Core Dependencies:
* **Python:** 3.10 to 3.14
* **Data Processing & Scientific Computing:** `pandas>=2.0`, `numpy>=1.24`, `scipy>=1.10`, `joblib>=1.3`
* **Machine Learning & Boosting:** `scikit-learn>=1.3`, `lightgbm>=4.0`, `xgboost>=2.0`, `catboost>=1.2`
* **Deep Learning Framework (Benchmarking Worker):** `torch>=2.0`
* **Model Explainability:** `shap>=0.44`
* **Dashboard & Geospatial Visualization:** `streamlit>=1.30`, `plotly>=5.18`, `leaflet.js` (integrated via components)

### Environment Setup:
```bash
# Clone or navigate to the project directory
cd "madrid_aq_ews 5"

# Install dependencies
pip install -r requirements.txt
```

---

## 3. Dataset Description

The empirical study is conducted across the official regulatory monitoring network of the City of Madrid:
* **Monitoring Stations:** 24 regulatory air-quality monitoring stations (official codes `28079004` through `28079060`) classified into Urban Background, Urban Traffic, and Suburban / Peripheral archetypes.
* **Temporal Horizon:** Two high-contrast historical periods comprising **208,488 hourly observations**:
  * **Development Set (Jan–Jun 2019):** 103,123 hourly rows used for model training, expanding-window temporal cross-validation, hyperparameter optimization, probability calibration, and threshold selection.
  * **Evaluation Period (Jan–Jun 2022):** 100,528 hourly rows representing post-COVID low-emission zone conditions, used for multi-model empirical benchmarking and historical replay simulation.
* **Target Pollutant:** Nitrogen Dioxide ($\text{NO}_2$, $\mu\text{g/m}^3$).
* **Hotspot Definition:** $\text{NO}_2 \ge 80\,\mu\text{g/m}^3$ (acute municipal threshold indicating severe urban exposure).
* **Multi-Modal Feature Sets:**
  * **Spatiotemporal Autoregressive Memory:** Lags ($t-1, \dots, t-72$), rolling windows (3h, 6h, 12h, 24h, 48h min/max/mean/std), 7-day same-hour cyclical statistics (`x_samehour_mean7d`).
  * **Traffic Sensor Telemetry:** Real-time intensity, vehicle load, and occupancy collocated from municipal induction loops.
  * **Meteorological Boundary Conditions:** Wind speed, wind components ($u, v$), temperature, relative humidity, solar radiation, and barometric pressure.
  * **Geospatial & Calendar Indicators:** Station coordinates, elevation, hour-of-day sine/cosine harmonics, day of week, and holiday flags.

---

## 4. Deployed Model Architecture (V8 System)

Based on comprehensive V7 empirical benchmarking across 12 candidate architectures with $B = 1,000$ paired day-block bootstrap confidence intervals, the following winning models are deployed:

| Operational Pipeline | Horizon | Deployed Architecture | Empirical Performance & Selection Justification |
| :--- | :---: | :--- | :--- |
| **Continuous Forecast** | **$1\text{h}$** | **V7 Tree Ensemble** | **Winner:** RMSE $8.2839\,\mu\text{g/m}^3$ ($R^2 = 0.8753$), blending LightGBM ($72.35\%$), XGBoost ($14.53\%$), and CatBoost ($13.12\%$). Statistically significantly outperforms baseline ($p < 0.001$). |
| **Continuous Forecast** | **$6\text{h}$** | **XGBoost** | **Winner:** RMSE $15.5243\,\mu\text{g/m}^3$ ($R^2 = 0.5625$), outperforming V6 LightGBM ($15.6974\,\mu\text{g/m}^3$, 95% CI $[-0.294, -0.053]$). |
| **Continuous Forecast** | **$24\text{h}$** | **Extra Trees** | **Winner:** RMSE $17.4478\,\mu\text{g/m}^3$ ($R^2 = 0.4444$); extreme split threshold randomization regularizes against noisy multi-lag diurnal decay. |
| **Hotspot Classification** | **$1\text{h}$** | **XGBoost (Calibrated)** | **Winner:** Peak $F_2 = 0.7925$, Recall $92.68\%$, Precision $50.17\%$, and only $37.1$ false alarms per 1,000 hours ($\tau^* = 0.1769$). |
| **Hotspot Classification** | **$6\text{h}$** | **V7 Tree Ensemble** | **Winner:** Peak $F_2 = 0.5661$, PR-AUC $0.4638$, capturing $85.86\%$ of acute exceedances under Isotonic probability calibration ($\tau^* = 0.1588$). |
| **Hotspot Classification** | **$24\text{h}$** | **Extra Trees (Calibrated)** | **Deployed Tabular Champion:** $F_2 = 0.4973$, Recall $80.36\%$, Precision $19.70\%$ ($\tau^* = 0.1263$). *(TCN neural model achieved $F_2 = 0.5171$ in PyTorch benchmarks; Extra Trees was serialized as the standalone zero-dependency production model).* |

---

## 5. Dashboard Launch Instructions

To launch the interactive early-warning command center:

```bash
# From within the madrid_aq_ews 5 directory:
streamlit run app.py
```

*(If launching from the parent repository directory: `streamlit run "madrid_aq_ews 5/app.py"`)*

### Available Dashboard Modules:
1. **Executive Overview (`p1_overview`):** High-density network metrics, city-wide exposure KPIs, and station rankings.
2. **Advanced Geospatial Map (`p2_madrid_map`):** Interactive Esri Dark Gray canvas map featuring hourly historical replay time-scrubbing, animation steppers (`⏪ -1h`, `⏩ +1h`), 4-tier risk layers, and station dossiers.
3. **Multi-Horizon Forecasting Studio (`p3_forecasting`):** Simultaneous continuous forecast curves (1h, 6h, 24h vs ground truth) and parity scatter diagnostics.
4. **Early-Warning Center (`p4_hotspot_warning`):** 4-tier threat console, configurable risk sensitivity postures ($F_2$ vs $F_1$), and statutory legal threshold comparisons.
5. **Station Intelligence & TreeSHAP (`p5_explainable_ai`):** 24-station deep-dive dossiers, local historical risk profiles, and cross-model Shapley attribution comparisons.
6. **Spatial Intelligence (`p6_spatial_intel`):** Geostatistical distance-decay curve ($\rho(d) = 0.18e^{-0.145d} + 0.73$), $24 \times 24$ spatial correlation grid, and cluster archetypes.
7. **Temporal Dynamics (`p7_temporal_analysis`):** Diurnal rush-hour signatures and weekend suppression profiles.
8. **Scientific Benchmark Results (`p8_model_results`):** Complete 12-architecture benchmark tables, bootstrap confidence intervals, and municipal recommendations.

---

## 6. Directory Structure & Key Deliverables

```
madrid_aq_ews 5/
├── app.py                                  # Primary Streamlit launcher
├── dashboard/                              # Production dashboard application
│   ├── app.py
│   ├── config.py
│   ├── components/                         # Header, KPIs, sidebar, Esri Leaflet map
│   ├── pages_impl/                         # 8 modular functional pages
│   └── utils/                              # Cached data loaders & Plotly helpers
├── outputs/
│   ├── v8_intelligence/                    # V8 operational artifacts & test reports
│   │   ├── historical_replay_data.parquet  # 99,653 aligned test observations
│   │   ├── historical_replay_data.csv.gz
│   │   ├── historical_episodes_index.json  # Curated historical scenario presets
│   │   ├── v8_functional_test_report.md    # Master functional test report (100% pass)
│   │   ├── v8_model_integration_test.csv   # Model verification & dimension specs
│   │   ├── v8_station_validation.csv       # 24-station audit & coordinates
│   │   ├── v8_replay_validation.md         # Temporal target alignment verification
│   │   ├── v8_risk_engine_test.csv         # 13 boundary value test cases
│   │   ├── v8_dashboard_test_report.md     # Page-by-page render validation
│   │   └── final_v8_project_closure.md     # Final academic closure documentation
│   ├── v7_benchmark/                       # V7 model benchmarking
│   │   ├── models/                         # 45 trained model artifacts (.joblib)
│   │   ├── v7_benchmarking_report.md       # Empirical report answering all 8 core questions
│   │   ├── v7_forecasting_comparison.csv
│   │   ├── v7_hotspot_comparison.csv
│   │   ├── v7_shap_comparison.csv
│   │   └── v7_station_performance_h6.csv
│   ├── spatial_analysis/                   # Geostatistical reports, distance decay, HTML maps
│   ├── publication_audit/                  # Academic audits and methodology scrutinies
│   └── peer_review/                        # Mock peer reviews and rebuttal matrix
├── src/
│   ├── v8_prediction_engine.py             # Operational prediction & early-warning engine
│   ├── v8_build_replay_cache.py            # Aligned test replay pre-computation
│   ├── v7_benchmark_forecasting.py         # Multi-horizon continuous forecasting pipeline
│   ├── v7_benchmark_hotspot.py             # Hotspot classification & calibration pipeline
│   ├── v7_shap_explainability.py           # TreeSHAP feature attribution pipeline
│   ├── v7_dl_worker.py                     # Isolated PyTorch worker (GRU, TCN, LSTM)
│   └── v7_common.py                        # Common metrics, purging, bootstrap CI
└── tests/
    └── test_v8_comprehensive.py            # Automated 7-category functional test suite
```

---

## 7. Known Limitations & Research Boundaries

1. **Retrospective Evaluation Context:** The historical replay mode executes across the January–June 2022 evaluation dataset. While the interface replicates an operational control room, it functions as an offline evaluation environment. Real-time physical deployment requires integrating active municipal REST APIs.
2. **2022 Evaluation Panel Status:** In accordance with rigorous scientific reporting standards, the 2022 panel served as the comparative benchmarking dataset across candidate models in V7. Consequently, the final model selections were informed by these comparative results. Prospective evaluation on an external period (e.g. 2023–2024 or an external urban center) represents the next phase of research.
3. **Traffic Sensor Heterogeneity:** Three stations (Station 8, 17, and 23) lack collocated induction loop sensors, relying on city-wide median proxies. Installing dedicated loop sensors at these nodes would further resolve localized traffic gradients.
4. **Statistical Association vs Causality:** Spatiotemporal feature importances derived from TreeSHAP quantify predictive contributions under atmospheric boundary conditions and must not be interpreted as proven causal mechanisms without formal counterfactual or structural causal modeling.
