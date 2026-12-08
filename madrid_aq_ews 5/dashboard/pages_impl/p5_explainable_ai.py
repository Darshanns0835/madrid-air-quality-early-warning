"""Page 5: Station Intelligence & Explainable AI (SHAP)."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from dashboard.components.header import render_header
from dashboard.components.kpi_cards import render_kpi
from dashboard.utils.data_loader import (
    load_station_master,
    load_v7_shap,
    load_replay_database,
    load_station_model_perf,
)
from dashboard.utils.plot_helpers import apply_dark_theme


def render():
    render_header(
        page_title="Station Intelligence & Explainable AI (SHAP)",
        page_subtitle="Station-wise environmental dossiers, multi-horizon trajectories, and rigorous Shapley Additive Explanations uncovering pollution drivers",
    )

    df_master = load_station_master()
    df_shap_v7 = load_v7_shap()
    df_replay = load_replay_database()
    df_perf = load_station_model_perf()

    tab_station, tab_global_shap = st.tabs([
        "🏢 Station Intelligence Dossiers (All 24 Nodes)",
        "🧬 Cross-Model TreeSHAP Feature Attribution",
    ])

    with tab_station:
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 12px;">
                Inspect individual station profiles, real-time-like multi-horizon forecasting curves, risk history, and local model accuracy across Greater Madrid.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Station Selector
        stn_labels = [f"#{row.station}: {row.station_name} ({row.station_type})" for _, row in df_master.iterrows()]
        sel_label = st.selectbox("Select Regulatory Monitoring Station:", stn_labels, index=3)  # default to Escuelas Aguirre (#4)
        stn_id = int(sel_label.split(":")[0].replace("#", ""))
        stn_row = df_master[df_master["station"] == stn_id].iloc[0]

        # Station slice from replay data
        stn_history = pd.DataFrame()
        latest_row = {}
        if not df_replay.empty:
            stn_history = df_replay[df_replay["station"] == stn_id].sort_values("ts").copy()
            if not stn_history.empty:
                latest_row = stn_history.iloc[-1]

        # Station KPI Row
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi("Functional Type", stn_row.station_type, f"Cluster: {stn_row.cluster_label}", "ARCHETYPE", "badge-cyan")
        with k2:
            current_val = latest_row.get("obs_current", stn_row.mean_NO2)
            render_kpi("Current NO₂ (t)", f"{current_val:.1f} µg/m³", f"Mean: {stn_row.mean_NO2:.1f} • Max: {stn_row.max_NO2:.1f}", "AIR QUALITY", "badge-amber")
        with k3:
            pred_6h = latest_row.get("pred_h6", stn_row.mean_NO2)
            prob_6h = latest_row.get("prob_h6", 0.0)
            render_kpi("6h Forecast & Risk", f"{pred_6h:.1f} µg/m³", f"Hotspot Prob: {prob_6h*100:.1f}%", "TACTICAL WARNING", "badge-rose" if pred_6h >= 80 else "badge-emerald")
        with k4:
            rmse_val = stn_row.get("RMSE", 15.0)
            render_kpi("6h Forecast RMSE", f"{rmse_val:.2f} µg/m³", f"Traffic Sensor: {'Yes' if stn_row.get('has_traffic_sensor', True) else 'Fallback'}", "ACCURACY", "badge-emerald" if rmse_val < 15 else "badge-amber")

        # Historical Trajectory Curve & Forecast Curves
        if not stn_history.empty:
            st.markdown("---")
            st.subheader(f"Pollution Episode Trajectory & Multi-Horizon Verification: #{stn_id} {stn_row.station_name}")

            # Show a 7-day representative window or allow date range
            recent_stn = stn_history.tail(168).copy()  # Last 7 days of 2022 test set

            fig_ts = go.Figure()
            # Ground truth
            fig_ts.add_trace(go.Scatter(
                x=recent_stn["ts"],
                y=recent_stn["obs_current"],
                name="Observed Sensor Telemetry (t)",
                line=dict(color="#94a3b8", width=1.8),
                mode="lines",
            ))
            # 1h Forecast
            fig_ts.add_trace(go.Scatter(
                x=recent_stn["ts"],
                y=recent_stn["pred_h1"],
                name="1h Forecast (V7 Tree Ensemble)",
                line=dict(color="#10b981", width=1.5, dash="dot"),
                mode="lines",
            ))
            # 6h Forecast
            fig_ts.add_trace(go.Scatter(
                x=recent_stn["ts"],
                y=recent_stn["pred_h6"],
                name="6h Tactical Forecast (XGBoost)",
                line=dict(color="#00d2ff", width=2.2),
                mode="lines",
            ))
            # Threshold line
            fig_ts.add_hline(y=80.0, line_dash="dash", line_color="#ef4444", annotation_text="Hotspot Alert Level (80 µg/m³)")
            fig_ts = apply_dark_theme(fig_ts, title=f"Historical Observation vs 1h & 6h Forecasts (Last 7 Days of Test Panel)", height=380)
            st.plotly_chart(fig_ts, use_container_width=True)

        # Station Risk Profile & Station Error Comparison
        c_prof1, c_prof2 = st.columns([1, 1])

        with c_prof1:
            st.subheader("Historical Exceedance & Risk Distribution")
            if not stn_history.empty:
                risk_counts = stn_history["risk_tier"].value_counts().reset_index()
                risk_counts.columns = ["Risk Tier", "Total Hours"]
                fig_pie = px.pie(
                    risk_counts,
                    names="Risk Tier",
                    values="Total Hours",
                    color="Risk Tier",
                    color_discrete_map={
                        "Critical Risk": "#ef4444",
                        "High Risk": "#f97316",
                        "Moderate Risk": "#00d2ff",
                        "Low Risk": "#10b981",
                    },
                    hole=0.45,
                )
                fig_pie = apply_dark_theme(fig_pie, title="2022 Test Hours in Each Risk Tier", height=300)
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("Station risk profile data loading...")

        with c_prof2:
            st.subheader("Station Local Model Verification")
            st_card = f"""
            <div class="glass-card" style="font-size: 0.85rem; line-height: 1.6; color: #cbd5e1;">
                <b>Station Metadata & Characteristics:</b><br>
                • <b>Code:</b> {stn_row.get('station_code', 'N/A')}<br>
                • <b>Coordinates:</b> {stn_row.lat:.4f}°N, {stn_row.lon:.4f}°W<br>
                • <b>Cluster Archetype:</b> {stn_row.cluster_label}<br>
                • <b>Traffic Sensor Proximity:</b> {'Dedicated Collocated Sensor' if stn_row.get('has_traffic_sensor', True) else 'City-Wide Median Proxy'}<br>
                • <b>2022 Mean NO₂:</b> {stn_row.mean_NO2:.1f} µg/m³<br>
                • <b>Hotspot Exceedance Rate:</b> {stn_row.hotspot_rate_pct:.1f}%<br>
                • <b>6h Forecast Error:</b> RMSE {stn_row.get('RMSE', 0.0):.2f} µg/m³
            </div>
            """
            st.markdown(st_card, unsafe_allow_html=True)

    with tab_global_shap:
        st.subheader("Cross-Model TreeSHAP Explainability Benchmark")
        st.markdown(
            """
            <div class="sci-callout">
                <b>Shapley Additive Explanations (TreeSHAP):</b> Computed over <b>2,000 background test samples</b> 
                for the 6-hour tactical forecasting models. Uncovers physical consensus and feature attribution shifts across 
                tree architectures (LightGBM, XGBoost, CatBoost, Extra Trees).
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not df_shap_v7.empty:
            models_list = sorted(df_shap_v7["model"].unique())
            sel_model = st.selectbox("Select Model Architecture for Detailed Attribution:", models_list, index=models_list.index("XGBoost") if "XGBoost" in models_list else 0)

            sub_m = df_shap_v7[df_shap_v7["model"] == sel_model].head(15).copy()

            c_sh1, c_sh2 = st.columns([1.1, 0.9])

            with c_sh1:
                fig_m_bar = px.bar(
                    sub_m,
                    x="mean_abs_shap",
                    y="feature",
                    orientation="h",
                    color="mean_abs_shap",
                    color_continuous_scale="Viridis",
                    labels={"mean_abs_shap": "Mean |SHAP Value| (µg/m³ Impact)", "feature": ""},
                )
                fig_m_bar.update_layout(yaxis=dict(autorange="reversed"))
                fig_m_bar = apply_dark_theme(fig_m_bar, title=f"Top 15 Predictive Features: {sel_model} (h=6h)", height=440)
                st.plotly_chart(fig_m_bar, use_container_width=True)

            with c_sh2:
                st.markdown("#### Feature Category Distribution")
                def categorize(f):
                    if "wx_" in f: return "Meteorology & Dispersion"
                    if "tr_" in f: return "Traffic Sensors"
                    if "cal_" in f: return "Calendar & Diurnal Cycle"
                    if "samehour" in f or "lag" in f or "roll" in f: return "Spatiotemporal NO₂ Memory"
                    return "Spatial Station ID"

                sub_m["category"] = sub_m["feature"].apply(categorize)
                cat_summary = sub_m.groupby("category")["mean_abs_shap"].sum().reset_index()

                fig_cat = px.pie(
                    cat_summary,
                    names="category",
                    values="mean_abs_shap",
                    color="category",
                    color_discrete_map={
                        "Spatiotemporal NO₂ Memory": "#00d2ff",
                        "Meteorology & Dispersion": "#10b981",
                        "Traffic Sensors": "#f97316",
                        "Calendar & Diurnal Cycle": "#a855f7",
                        "Spatial Station ID": "#ec4899",
                    },
                    hole=0.4,
                )
                fig_cat = apply_dark_theme(fig_cat, title="Attribution by Physical Domain", height=320)
                st.plotly_chart(fig_cat, use_container_width=True)

                st.markdown(
                    """
                    <div style="font-size:0.82rem; color:#94a3b8; line-height:1.5;">
                        <b>Physical Domain Interpretation:</b><br>
                        • <b>Spatiotemporal Memory (55–65%):</b> Cyclical rolling averages (<code>x_samehour_mean7d</code>) establish baseline urban diurnal expectations.<br>
                        • <b>Boundary Layer Meteorology (20–25%):</b> Wind speed, relative humidity, and surface pressure dictate atmospheric dilution and thermal inversion entrapment.<br>
                        • <b>Traffic Sensing (10–15%):</b> Collocated vehicle intensity loops provide decisive acute surge detection.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
