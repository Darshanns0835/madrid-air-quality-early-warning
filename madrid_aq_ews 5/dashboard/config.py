"""Configuration and paths for Madrid Air Quality Early Warning System Dashboard."""
from pathlib import Path

# Paths
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DASHBOARD_DIR.parent
ROOT = PROJECT_DIR
DATA_DIR = PROJECT_DIR / "data" / "raw" / "zenodo"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
SPATIAL_DIR = OUTPUTS_DIR / "spatial_analysis"
R2_DIR = OUTPUTS_DIR / "r2_improvement"
HOTSPOT_DIR = R2_DIR / "hotspot"
SHAP_DIR = HOTSPOT_DIR / "shap"
FIGURES_DIR = SPATIAL_DIR / "figures"
ASSETS_DIR = DASHBOARD_DIR / "assets"
V7_DIR = OUTPUTS_DIR / "v7_benchmark"
V8_DIR = OUTPUTS_DIR / "v8_intelligence"

# Research Constants
HOTSPOT_THRESHOLD = 80.0  # ug/m3
N_STATIONS = 24
HORIZONS = [1, 6, 24]

# Theme Colors
COLORS = {
    "background": "#080c14",
    "card_bg": "rgba(17, 24, 39, 0.75)",
    "card_border": "rgba(255, 255, 255, 0.08)",
    "primary": "#00d2ff",
    "secondary": "#8b5cf6",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "rose": "#ef4444",
    "purple": "#a855f7",
    "text": "#e2e8f0",
    "text_muted": "#94a3b8",
    "grid": "rgba(255, 255, 255, 0.05)",
}

# Cluster Archetypes metadata
CLUSTER_META = {
    0: {
        "name": "Arterial Highway Corridors",
        "color": "#ef4444",
        "desc": "High traffic volume & freight radial highways (M-30, A-6). Maximum baseline NO2 and highest peak risks.",
        "badge": "badge-rose",
    },
    1: {
        "name": "Urban Canyon & Commercial Core",
        "color": "#f59e0b",
        "desc": "Dense street canyons with street-level diesel transit and thermal trapping.",
        "badge": "badge-amber",
    },
    2: {
        "name": "Residential & Green Buffer",
        "color": "#10b981",
        "desc": "Suburban periphery and park adjacent monitoring. Low background pollution, minimal exceedances.",
        "badge": "badge-emerald",
    },
    3: {
        "name": "Controlled / Low-Emission Zone",
        "color": "#00d2ff",
        "desc": "Central Madrid LEZ ('Madrid Central') and ventilated peripheral nodes. Lowest hotspot frequency.",
        "badge": "badge-cyan",
    },
}

