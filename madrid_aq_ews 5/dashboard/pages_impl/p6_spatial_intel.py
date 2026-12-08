"""Page 6: Spatial Intelligence."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

from dashboard.components.header import render_header
from dashboard.components.kpi_cards import render_kpi
from dashboard.utils.data_loader import (
    load_cluster_comparison,
    load_pairwise_distance,
    load_spatial_correlation_matrix,
    load_station_master,
)
from dashboard.utils.plot_helpers import apply_dark_theme, plot_distance_decay
import dashboard.config as cfg


def render():
    render_header(
        page_title="Spatial Intelligence & Geostatistical Modeling",
        page_subtitle="Spatiotemporal clustering, distance decay dynamics, and cross-station spatial correlation matrices",
    )

    df_cluster = load_cluster_comparison()
    df_pairs = load_pairwise_distance()
    df_corr_matrix = load_spatial_correlation_matrix()
    df_master = load_station_master()

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Spatial Archetypes", "4 Clusters", "K-Means (k=4) + DBSCAN", "UNSUPERVISED", "badge-cyan")
    with k2:
        render_kpi("Mean Spatial Autocorr", "r = 0.815", "Across all 276 station pairs", "REGIONAL FORCING", "badge-emerald")
    with k3:
        render_kpi("Spatial Range Asymptote", "0.730 r", "Regional background floor", "DECAY FLOOR", "badge-amber")
    with k4:
        render_kpi("DBSCAN Boundary Nodes", "2 Outliers", "Tres Olivos & Casa de Campo", "ISOLATED", "badge-rose")

    # Geostatistical Callout
    st.markdown(
        """
        <div class="sci-callout">
            <b>Geostatistical Synthesis:</b> Analysis of 276 station pairings confirms strong regional coherence driven by Madrid's 
            basin topography and meteorological inversions, fitted by the non-linear distance decay model: 
            <code>ρ(d) = 0.18 · exp(-0.145 · d) + 0.73</code>. 
            Even at maximum inter-station separation (24 km), correlation never drops below <b>r = 0.73</b>. 
            However, local micro-environments create massive absolute gradient disparities: Arterial Highway stations suffer 
            <b>50.81 µg/m³</b> mean exposure, while Residential / LEZ stations operate at <b>14.68 – 19.66 µg/m³</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Cluster Archetypes & Distance Decay Curve
    c_left, c_right = st.columns([1.1, 0.9])

    with c_left:
        st.subheader("Functional Spatial Cluster Archetypes")
        if not df_cluster.empty:
            display_cols = [c for c in ["cluster_label", "n_stations", "avg_mean_NO2", "avg_p95_NO2", "avg_hotspot_pct", "avg_traffic", "stations_list"] if c in df_cluster.columns]
            df_cl_show = df_cluster[display_cols].copy()
            df_cl_show.columns = ["Archetype Description", "Stations", "Mean NO₂", "95th Percentile", "Hotspot Rate", "Mean Traffic", "Station Members"]
            
            st.dataframe(
                df_cl_show.style.format({
                    "Mean NO₂": "{:.1f} µg/m³",
                    "95th Percentile": "{:.1f} µg/m³",
                    "Hotspot Rate": "{:.2f}%",
                    "Mean Traffic": "{:.1f}",
                }),
                use_container_width=True,
                height=190,
            )
        
        st.subheader("Cluster NO₂ Level vs Hotspot Risk")
        fig_cl_bar = px.bar(
            df_cluster,
            x="cluster_label",
            y="avg_hotspot_pct",
            color="avg_mean_NO2",
            color_continuous_scale="Viridis",
            labels={"avg_hotspot_pct": "Hotspot Frequency (%)", "cluster_label": ""},
        )
        fig_cl_bar.update_xaxes(tickangle=-25)
        fig_cl_bar = apply_dark_theme(fig_cl_bar, title="Hotspot Rate by Urban Functional Archetype", height=280)
        st.plotly_chart(fig_cl_bar, use_container_width=True)

    with c_right:
        st.subheader("Spatial Distance Decay Curve (276 Pairs)")
        if not df_pairs.empty:
            fig_decay = plot_distance_decay(df_pairs, title="Pearson Correlation (r) vs Euclidean Distance (km)")
            st.plotly_chart(fig_decay, use_container_width=True)
        else:
            st.info("Distance decay data loading...")

    # Spatial Correlation Heatmap
    st.markdown("---")
    st.subheader("Inter-Station Spatial Correlation Matrix (24 × 24)")

    if not df_corr_matrix.empty:
        # Prettify labels with station names
        id_to_name = dict(zip(df_master["station"], df_master["station_name"]))
        clean_labels = [f"#{col} {id_to_name.get(int(col), '')}" for col in df_corr_matrix.columns]
        
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=df_corr_matrix.values,
                x=clean_labels,
                y=clean_labels,
                colorscale="Viridis",
                zmin=0.6,
                zmax=1.0,
                colorbar=dict(title="Pearson r"),
                hovertemplate="Station A: %{y}<br>Station B: %{x}<br>Correlation: %{z:.3f}<extra></extra>",
            )
        )
        fig_corr.update_xaxes(tickangle=-45)
        fig_corr = apply_dark_theme(fig_corr, title="Cross-Station Pearson Correlation Grid", height=650)
        st.plotly_chart(fig_corr, use_container_width=True)

    # Scientific Publication Figures Gallery
    st.markdown("---")
    st.subheader("Publication-Grade Scientific Visual Deliverables (300 DPI)")
    st.markdown(
        """
        <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 12px;">
            The spatial pipeline automatically generated five camera-ready vector-quality figures saved in <code>outputs/spatial_analysis/figures/</code>:
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_tabs = st.tabs([
        "Fig 1: Station Ranking",
        "Fig 2: Clustering (K-Means/DBSCAN)",
        "Fig 3: Temporal Dynamics",
        "Fig 4: Distance Decay",
        "Fig 5: Error Analysis",
    ])

    fig_files = [
        ("fig1_station_pollution_ranking.png", "Figure 1: Complete 24-Station NO₂ Pollution and Hotspot Risk Hierarchy"),
        ("fig2_spatial_clustering_kmeans_dbscan.png", "Figure 2: Spatial Clustering, PCA Projection, and DBSCAN Spatial Noise"),
        ("fig3_diurnal_weekly_temporal_dynamics.png", "Figure 3: Diurnal Double-Peak Rush Hour Cycle and Weekly Drop Dynamics"),
        ("fig4_spatial_correlation_distance_decay.png", "Figure 4: Spatial Autocorrelation Decay Model and Regional Base Floor"),
        ("fig5_station_model_error_analysis.png", "Figure 5: Station-Wise Model Predictability and Correlation with Pollution Variance"),
    ]

    for tab, (fname, caption) in zip(fig_tabs, fig_files):
        with tab:
            img_path = cfg.FIGURES_DIR / fname
            if img_path.exists():
                st.image(str(img_path), caption=caption, use_container_width=True)
            else:
                st.info(f"Figure file {fname} not found on disk.")

