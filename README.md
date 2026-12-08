# Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data

**Author:** Darshan NS  
**Study Domain:** Municipality of Madrid, Spain (24 Regulatory Air-Quality Monitoring Stations)  
**Target Pollutant:** Nitrogen Dioxide ($\text{NO}_2$, $\mu\text{g/m}^3$)  
**Forecasting Horizons:** $1\text{h}$ (reactive), $6\text{h}$ (tactical early warning), and $24\text{h}$ (day-ahead planning)  
**Hotspot Threshold:** $\text{NO}_2 \ge 80\,\mu\text{g/m}^3$

---

## Overview

This repository contains the modeling pipeline, leakage-free evaluation scripts, explainability experiments, and interactive Streamlit command center for predicting hourly $\text{NO}_2$ concentrations and acute pollution hotspots across Madrid's 24-station monitoring network.

Key capabilities implemented across the codebase:
- **Leakage-Free Spatiotemporal Pipelines (`madrid_aq_ews 5/src/`):** Forward-chaining temporal validation with 24-hour purge buffers, training-only scalers/imputers, and out-of-fold probability calibration (`IsotonicRegression`, Platt scaling) with $F_2$-optimized alerting thresholds.
- **Multi-Model Benchmarking (`scripts_paper/` & `src/`):** Tree ensembles (`LightGBM`, `XGBoost`, `CatBoost`, `ExtraTrees`, `RandomForest`), deep sequence benchmarks (`LSTM`, `GRU`, `TCN` in isolated PyTorch workers), and classical baselines (`Persistence`, `Seasonal Naive`).
- **Explainable AI (`TreeSHAP`):** Feature attributions across meteorological forcing, traffic induction-loop telemetry, and autoregressive sensor memory.
- **Spatial & Calibration Diagnostics:** Global Moran's $I$, Mantel dyadic permutation tests across 276 station pairs, $k=4$ station clustering, and 10-bin calibration reliability audits.
- **Interactive Dashboard (`app.py` & `madrid_aq_ews 5/dashboard/`):** 8-page Streamlit application for historical replay, geospatial station risk mapping, multi-horizon forecasts, and SHAP diagnostics.

---

## Dataset Summary & External Sources

Raw datasets and serialized model weights are excluded from Git tracking via [`.gitignore`](.gitignore) (`data/`, `outputs/`, `PAPER_OUTPUTS/`, `backups/`, `*.zip`).

- **Air Quality & Traffic Telemetry:** 24 Madrid stations (`28079004`–`28079060`), Jan–Jun 2019 development panel (`Mad_Station_2019.csv`: 104,256 raw station-hours; 103,889 valid) and Jan–Jun 2022 holdout evaluation panel (`Mad_Station_2022.csv`: 104,232 raw station-hours; 101,363 valid; 208,488 combined rows).
  - Zenodo archive DOI: `10.5281/zenodo.7308425`
  - Municipality of Madrid Open Data Portal: `https://datos.madrid.es`
- **Meteorological Variables:** ERA5 reanalysis (`10.24381/cds.adbb2d47`) and AEMET meteorological observations.

To run the scripts or dashboard locally, place the raw data files under `madrid_aq_ews 5/data/` and trained artifacts under `madrid_aq_ews 5/outputs/`.

---

## Repository Structure

```text
.
├── app.py                              # Root Streamlit launcher (delegates to madrid_aq_ews 5/dashboard/app.py)
├── README.md                           # Project documentation
├── .gitignore                          # Excludes raw data, model binaries, caches, and archives
├── madrid_aq_ews 5/
│   ├── app.py                          # Local Streamlit launcher
│   ├── requirements.txt                # Core Python dependencies
│   ├── README.md                       # Detailed system & V8 architecture notes
│   ├── dashboard/                      # 8-page Streamlit intelligence platform
│   │   ├── app.py                      # Main Streamlit page router
│   │   ├── config.py                   # Dashboard settings & styling
│   │   ├── assets/custom.css           # Custom UI styles
│   │   ├── components/                 # Header, KPI cards, sidebar, Leaflet map embed
│   │   ├── pages_impl/                 # p1_overview through p8_model_results
│   │   └── utils/                      # Data loaders and Plotly helpers
│   ├── src/                            # Feature engineering, training, calibration & replay engine
│   │   ├── v6_leakfree.py              # Leakage-free feature blocks & temporal splits
│   │   ├── v7_common.py                # Dataset loader, metrics & paired day-block bootstrap
│   │   ├── v7_benchmark_forecasting.py # Multi-horizon regression benchmark
│   │   ├── v7_benchmark_hotspot.py     # Calibrated hotspot classification benchmark
│   │   ├── v7_dl_worker.py             # Isolated PyTorch LSTM/GRU/TCN worker
│   │   ├── v7_shap_explainability.py   # TreeSHAP attribution computation
│   │   ├── v8_build_replay_cache.py    # Historical replay dataset builder
│   │   ├── v8_prediction_engine.py     # Operational scoring & warning engine
│   │   └── ...                         # Earlier pipeline stages & spatial modules
│   └── tests/
│       └── test_v8_comprehensive.py    # Functional validation suite
└── scripts_paper/                      # Reproducibility & manuscript audit scripts
    ├── part_a_consistency.py           # Station audit, model reconciliation, bootstrap, clusters & episodes
    ├── part_b_feature_selection.py     # Multi-stage feature selection pipeline
    ├── part_c_model_comparison.py      # Forward-chaining CV, 2022 test benchmarks & PIIA
    ├── part_d_robustness.py            # Noise perturbation & residual Z-score checks
    ├── part_e_generalization.py        # Spatial LOSO & reverse temporal generalization
    ├── part_f_shap.py                  # Global, monthly, station-type & interaction SHAP
    ├── parts_g_h_spatial_calibration.py# Moran's I, Mantel test, calibration & threshold sweeps
    ├── part_i_figures.py               # 300 DPI publication figure generation
    ├── part_j_summary.py               # Summary manifest generation
    ├── run_all_9_items.py              # Supplemental statistical & figure verification
    ├── run_items_1_to_6_supplement.py  # Missingness audit, clean DL OOF calibration & reliability bins
    ├── run_item_5_reliability_bins.py  # Subprocess worker for LightGBM 10-bin reliability data
    └── run_items_5_to_9.py             # Episode tracking, distance decay, Moran's I & SHA256 audit
```

---

## Installation & Quick Start

### 1. Install Dependencies

Core pipeline requirements are listed in [`madrid_aq_ews 5/requirements.txt`](madrid_aq_ews%205/requirements.txt):

```bash
pip install -r "madrid_aq_ews 5/requirements.txt"
```

For full benchmarking and the interactive Streamlit dashboard, also ensure the extended ML and visualization stack is installed:

```bash
pip install xgboost catboost scipy seaborn joblib streamlit plotly
```

### 2. Launch the Interactive Dashboard

From the repository root:

```bash
streamlit run app.py
```

Or from inside `madrid_aq_ews 5/`:

```bash
cd "madrid_aq_ews 5"
streamlit run app.py
```

#### Dashboard Modules (`madrid_aq_ews 5/dashboard/pages_impl/`)
1. `p1_overview.py` — Executive overview & station KPIs
2. `p2_madrid_map.py` — Interactive Esri/Leaflet geospatial map with hourly historical replay
3. `p3_forecasting.py` — Multi-horizon ($1\text{h}, 6\text{h}, 24\text{h}$) forecasting curves & diagnostics
4. `p4_hotspot_warning.py` — Early-warning threat console & threshold postures
5. `p5_explainable_ai.py` — Station dossiers & TreeSHAP feature attributions
6. `p6_spatial_intel.py` — Spatial distance-decay, inter-station correlation & cluster profiling
7. `p7_temporal_analysis.py` — Diurnal rush-hour & weekday/weekend signatures
8. `p8_model_results.py` — Cross-model empirical benchmark comparisons

### 3. Run Reproducibility & Audit Scripts

Execute individual modules from the repository root (`PAPER_OUTPUTS/` will be populated automatically when the raw dataset is present under `madrid_aq_ews 5/data/`):

```bash
python3 scripts_paper/part_a_consistency.py
python3 scripts_paper/part_b_feature_selection.py
python3 scripts_paper/part_c_model_comparison.py
python3 scripts_paper/part_d_robustness.py
python3 scripts_paper/part_e_generalization.py
python3 scripts_paper/part_f_shap.py
python3 scripts_paper/parts_g_h_spatial_calibration.py
python3 scripts_paper/part_i_figures.py
python3 scripts_paper/part_j_summary.py
```

And for supplemental calibration, deep-learning out-of-fold verification, and missingness audits:

```bash
python3 scripts_paper/run_items_1_to_6_supplement.py
python3 scripts_paper/run_items_5_to_9.py
```

> **macOS Note:** `run_items_1_to_6_supplement.py` delegates LightGBM reliability binning to `run_item_5_reliability_bins.py` in a clean subprocess to prevent macOS `libomp` OpenMP runtime conflicts between PyTorch and LightGBM.

---

## Citation & Contact

If you use this codebase in academic research, please cite the accompanying study:

> Darshan NS (2026). *Explainable Spatiotemporal Early-Warning System for Urban Air-Quality Hotspot Prediction Using Traffic, Weather, and Sensor Data.*
