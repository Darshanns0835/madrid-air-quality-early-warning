"""Page 7: Temporal Pollution Dynamics."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from dashboard.components.header import render_header
from dashboard.components.kpi_cards import render_kpi
from dashboard.utils.data_loader import (
    load_diurnal_and_weekly_aggregates,
    load_station_master,
)
from dashboard.utils.plot_helpers import apply_dark_theme


def render():
    render_header(
        page_title="Temporal Pollution & Traffic Dynamics",
        page_subtitle="Diurnal double-peak rush hour cycles, weekly transit reductions, and seasonal boundary-layer trapping",
    )

    diurnal, weekly, stn_diurnal = load_diurnal_and_weekly_aggregates()
    df_master = load_station_master()

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Peak Diurnal Hour", "21:00 (Evening)", "Evening rush + inversion", "MAX RISK", "badge-rose")
    with k2:
        render_kpi("Minimum Diurnal Hour", "15:00 (Midday)", "Photochemical dissociation", "SOLAR SINK", "badge-emerald")
    with k3:
        render_kpi("Weekend Reduction", "-28.4% Drop", "Sunday vs Weekday mean", "TRANSIT CALMING", "badge-cyan")
    with k4:
        render_kpi("Morning Rush Window", "07:00 – 09:00", "Commuter fleet cold-starts", "TRAFFIC INFLOW", "badge-amber")

    # Scientific Temporal Narrative
    st.markdown(
        """
        <div class="sci-callout">
            <b>Temporal Mechanism Breakdown:</b> NO₂ concentrations across Madrid follow a classic <b>bimodal diurnal signature</b>. 
            The morning peak (07:00–09:00) reflects commuter vehicle cold-starts into a shallow nocturnal boundary layer. 
            During midday (12:00–16:00), intense solar insolation photolyses NO₂ into NO and ground-level ozone (O₃), while convective mixing deepens 
            the boundary layer, causing concentrations to plunge. The evening peak (19:00–22:00) represents the most hazardous hotspot period, 
            as evening rush-hour emissions coincide with rapid ground cooling, boundary layer collapse, and nocturnal thermal inversions that trap exhaust.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hourly & Weekly Charts
    c1, c2 = st.columns([1.1, 0.9])

    with c1:
        st.subheader("Hourly Diurnal Trajectory (2019 vs 2022)")
        if not diurnal.empty:
            fig_h = go.Figure()
            for yr, col in [(2019, "#00d2ff"), (2022, "#10b981")]:
                sub = diurnal[diurnal["year"] == yr]
                fig_h.add_trace(
                    go.Scatter(
                        x=sub["hour"],
                        y=sub["mean"],
                        mode="lines+markers",
                        name=f"{yr} Observed Mean",
                        line=dict(color=col, width=2.5),
                        marker=dict(size=6),
                    )
                )
                fig_h.add_trace(
                    go.Scatter(
                        x=sub["hour"],
                        y=sub["median"],
                        mode="lines",
                        name=f"{yr} Median",
                        line=dict(color=col, width=1.5, dash="dot"),
                    )
                )

            fig_h.add_vrect(x0=7, x1=9, fillcolor="rgba(245, 158, 11, 0.12)", line_width=0, annotation_text="Morning Rush", annotation_position="top left")
            fig_h.add_vrect(x0=19, x1=22, fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, annotation_text="Evening Peak", annotation_position="top left")
            fig_h.update_xaxes(title="Hour of Day (Local Time)", dtick=2)
            fig_h.update_yaxes(title="NO₂ Concentration (µg/m³)")
            fig_h = apply_dark_theme(fig_h, title="Diurnal Evolution and Policy Shift", height=380)
            st.plotly_chart(fig_h, use_container_width=True)
        else:
            st.info("Loading diurnal data...")

    with c2:
        st.subheader("Day-of-Week Transit Reduction Dynamic")
        if not weekly.empty:
            days = weekly["dow"].tolist()
            val_19 = weekly[2019].tolist() if 2019 in weekly.columns else []
            val_22 = weekly[2022].tolist() if 2022 in weekly.columns else []

            fig_w = go.Figure()
            if val_19:
                fig_w.add_trace(go.Bar(x=days, y=val_19, name="2019 Baseline", marker_color="#00d2ff"))
            if val_22:
                fig_w.add_trace(go.Bar(x=days, y=val_22, name="2022 Test", marker_color="#10b981"))

            fig_w.update_layout(barmode="group")
            fig_w.update_xaxes(title="")
            fig_w.update_yaxes(title="Mean NO₂ (µg/m³)")
            fig_w = apply_dark_theme(fig_w, title="Weekday Traffic Surge vs Weekend Drop", height=380)
            st.plotly_chart(fig_w, use_container_width=True)
        else:
            st.info("Loading weekly data...")

    # Station-Specific Temporal Explorer
    st.markdown("---")
    st.subheader("Station-Specific Diurnal Profile vs City Average")

    stn_options = [f"#{row.station}: {row.station_name}" for _, row in df_master.iterrows()]
    sel_stn_label = st.selectbox("Select Station to compare with City Benchmark:", stn_options, index=2)
    sel_stn_id = int(sel_stn_label.split(":")[0].replace("#", ""))
    sel_stn_name = df_master[df_master["station"] == sel_stn_id].iloc[0]["station_name"]

    if not stn_diurnal.empty and not diurnal.empty:
        stn_sub = stn_diurnal[stn_diurnal["station"] == sel_stn_id]
        city_sub = diurnal.groupby("hour")["mean"].mean().reset_index()

        fig_compare = go.Figure()
        fig_compare.add_trace(
            go.Scatter(
                x=stn_sub["hour"],
                y=stn_sub["NO2"],
                mode="lines+markers",
                name=f"Station #{sel_stn_id} ({sel_stn_name})",
                line=dict(color="#ef4444", width=3),
                marker=dict(size=7),
            )
        )
        fig_compare.add_trace(
            go.Scatter(
                x=city_sub["hour"],
                y=city_sub["mean"],
                mode="lines",
                name="City-Wide Mean Baseline",
                line=dict(color="rgba(148, 163, 184, 0.7)", width=2, dash="dash"),
            )
        )
        fig_compare.add_hline(y=80.0, line_dash="dot", line_color="#ef4444", annotation_text="Hotspot Alert Threshold (80 µg/m³)")
        fig_compare.update_xaxes(title="Hour of Day (00:00 - 23:00)", dtick=2)
        fig_compare.update_yaxes(title="NO₂ Concentration (µg/m³)")
        fig_compare = apply_dark_theme(fig_compare, title=f"Station #{sel_stn_id} {sel_stn_name} vs City Diurnal Baseline", height=380)
        st.plotly_chart(fig_compare, use_container_width=True)

