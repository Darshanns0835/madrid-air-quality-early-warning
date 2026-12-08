"""
Master Entry Point for the Madrid Urban Air-Quality Hotspot Intelligence Dashboard.
"""
import sys
from pathlib import Path
import streamlit as st

# Setup module paths
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DASHBOARD_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

# Streamlit Page Config
st.set_page_config(
    page_title="Madrid Air Quality Early-Warning Platform",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Custom CSS
css_file = DASHBOARD_DIR / "assets" / "custom.css"
if css_file.exists():
    with open(css_file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Import Components & Pages
from dashboard.components.sidebar import render_sidebar
from dashboard.pages_impl import (
    p1_overview,
    p2_madrid_map,
    p3_forecasting,
    p4_hotspot_warning,
    p5_explainable_ai,
    p6_spatial_intel,
    p7_temporal_analysis,
    p8_model_results,
)


def main():
    selected_page = render_sidebar()

    if selected_page == "overview":
        p1_overview.render()
    elif selected_page == "map":
        p2_madrid_map.render()
    elif selected_page == "forecasting":
        p3_forecasting.render()
    elif selected_page == "hotspots":
        p4_hotspot_warning.render()
    elif selected_page == "shap":
        p5_explainable_ai.render()
    elif selected_page == "spatial":
        p6_spatial_intel.render()
    elif selected_page == "temporal":
        p7_temporal_analysis.render()
    elif selected_page == "benchmarks":
        p8_model_results.render()
    else:
        p1_overview.render()


if __name__ == "__main__":
    main()

