"""Page 4: Intelligent Early-Warning Centre & Operational Alert Console."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from dashboard.components.header import render_header
from dashboard.components.kpi_cards import render_kpi
from dashboard.utils.data_loader import (
    load_v7_hotspot,
    load_replay_database,
    load_replay_episodes,
)
from dashboard.utils.plot_helpers import apply_dark_theme
from src.v8_prediction_engine import IntelligentEarlyWarningEngine


def render():
    render_header(
        page_title="Intelligent Early-Warning & Decision Support Center",
        page_subtitle="Autonomous early-warning system for acute air pollution hotspots (NO₂ ≥ 80 µg/m³) with 4-tier risk classification and actionable municipal protocols",
    )

    df_hs = load_v7_hotspot()
    df_replay = load_replay_database()
    episodes = load_replay_episodes()

    tab_console, tab_evaluation, tab_regulatory = st.tabs([
        "🚨 Operational Early-Warning Console",
        "📈 Calibrated Model Performance & Tradeoffs",
        "⚖️ Regulatory vs Research Threshold Standards",
    ])

    with tab_console:
        st.markdown(
            """
            <div style="background: rgba(15, 23, 42, 0.9); border-left: 4px solid #f97316; padding: 10px 16px; border-radius: 6px; margin-bottom: 14px; font-size: 0.85rem; color: #cbd5e1;">
                <b style="color: #f97316;">OPERATIONAL STATUS:</b> Active 4-Tier Early Warning Engine running on the 2022 test evaluation stream. 
                Monitors rapid pollution acceleration (Δ > +15 µg/m³), multi-station simultaneous threats, and persistent multi-hour episodes.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not df_replay.empty:
            unique_ts = sorted(df_replay["ts"].unique())

            # Top controls
            c_time, c_sens = st.columns([1.5, 1.0])

            with c_time:
                # Episode selector
                ep_options = ["Default / Latest Hour"] + [ep["name"] for ep in episodes]
                sel_ep = st.selectbox("Historical Pollution Episode Scenario:", ep_options, index=1 if len(episodes) > 0 else 0)

                target_idx = 0
                if sel_ep != "Default / Latest Hour" and episodes:
                    for ep in episodes:
                        if ep["name"] == sel_ep:
                            target_ts = pd.to_datetime(ep["start_ts"])
                            ts_diffs = [abs((pd.to_datetime(t) - target_ts).total_seconds()) for t in unique_ts]
                            target_idx = int(np.argmin(ts_diffs))
                            break

                t_idx = st.slider("Select Observation Hour (Replay Time):", 0, len(unique_ts)-1, target_idx, format="%d")
                active_ts = unique_ts[t_idx]
                active_ts_str = pd.to_datetime(active_ts).strftime("%A, %d %B %Y at %H:00 UTC")

            with c_sens:
                st.markdown("<div style='font-size:0.85rem; font-weight:700; color:#e2e8f0; margin-bottom:6px;'>Configurable Risk Sensitivity:</div>", unsafe_allow_html=True)
                sens_mode = st.radio(
                    "Warning Posture:",
                    ["Public Health Conservative (F₂: High Recall)", "Balanced Operational (F₁)", "High Specificity (Minimal False Alarms)"],
                    index=0,
                )

            # Filter data for active timestamp
            slice_df = df_replay[df_replay["ts"] == active_ts].copy()

            # Dynamic threshold adjustment based on sensitivity
            if "High Specificity" in sens_mode:
                prob_crit_thresh = 0.65
                prob_high_thresh = 0.40
            elif "Balanced" in sens_mode:
                prob_crit_thresh = 0.50
                prob_high_thresh = 0.30
            else:
                prob_crit_thresh = 0.40
                prob_high_thresh = 0.20

            # Re-evaluate tiers dynamically
            def compute_tier(row):
                p = max(row["prob_h1"], row["prob_h6"], row["prob_h24"])
                c = max(row["pred_h1"], row["pred_h6"], row["pred_h24"])
                if p >= prob_crit_thresh or c >= 80.0:
                    return "Critical Risk"
                if p >= prob_high_thresh or c >= 60.0:
                    return "High Risk"
                if p >= 0.10 or c >= 40.0:
                    return "Moderate Risk"
                return "Low Risk"

            slice_df["dyn_risk_tier"] = slice_df.apply(compute_tier, axis=1)

            # High-level Risk Counters
            n_crit = (slice_df["dyn_risk_tier"] == "Critical Risk").sum()
            n_high = (slice_df["dyn_risk_tier"] == "High Risk").sum()
            n_mod = (slice_df["dyn_risk_tier"] == "Moderate Risk").sum()
            n_low = (slice_df["dyn_risk_tier"] == "Low Risk").sum()

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi("Critical Warning (Red)", f"{n_crit} Stations", "Immediate Interventions", "EMERGENCY", "badge-rose" if n_crit > 0 else "badge-emerald")
            with k2:
                render_kpi("High Threat (Orange)", f"{n_high} Stations", "Precautionary Diversion", "TACTICAL", "badge-amber" if n_high > 0 else "badge-cyan")
            with k3:
                render_kpi("Moderate Risk (Cyan)", f"{n_mod} Stations", "Vigilance & Monitoring", "ELEVATED", "badge-cyan")
            with k4:
                render_kpi("Nominal / Low Risk", f"{n_low} Stations", "Normal Urban State", "CLEAN", "badge-emerald")

            # Active Threat Table
            st.markdown(f"#### Active Station Risk Dossier ({active_ts_str})")
            
            # Sort by highest risk first
            tier_order = {"Critical Risk": 0, "High Risk": 1, "Moderate Risk": 2, "Low Risk": 3}
            slice_df["sort_key"] = slice_df["dyn_risk_tier"].map(tier_order)
            sorted_slice = slice_df.sort_values(["sort_key", "pred_h6"], ascending=[True, False]).copy()

            show_cols = [
                "station", "station_name", "dyn_risk_tier", "obs_current",
                "pred_h1", "pred_h6", "pred_h24", "prob_h6", "delta_6h", "rapid_increase"
            ]
            display_df = sorted_slice[[c for c in show_cols if c in sorted_slice.columns]].copy()
            display_df.columns = [
                "ID", "Monitoring Station", "Warning Level", "Current Obs (t)",
                "1h Forecast", "6h Forecast", "24h Forecast", "6h Hotspot Prob", "6h Change (Δ)", "Surge Alert"
            ]

            st.dataframe(
                display_df.style.format({
                    "Current Obs (t)": "{:.1f} µg/m³",
                    "1h Forecast": "{:.1f} µg/m³",
                    "6h Forecast": "{:.1f} µg/m³",
                    "24h Forecast": "{:.1f} µg/m³",
                    "6h Hotspot Prob": lambda p: f"{p*100:.1f}%",
                    "6h Change (Δ)": lambda d: f"{d:+.1f} µg/m³",
                    "Surge Alert": lambda b: "🚨 Rapid Rise" if b else "Normal",
                }),
                use_container_width=True,
                height=340,
            )

            # Recommended Actions Dispatch
            st.markdown("#### Recommended Municipal Precautionary Interventions")
            dominant_tier = "Critical Risk" if n_crit > 0 else ("High Risk" if n_high > 0 else ("Moderate Risk" if n_mod > 0 else "Low Risk"))
            actions = IntelligentEarlyWarningEngine.get_recommended_actions(dominant_tier, any(slice_df["rapid_increase"]))

            for act in actions:
                st.markdown(f"- {act}")

    with tab_evaluation:
        st.subheader("V7 Benchmark Hotspot Classification & Calibration Performance")
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 12px;">
                All models evaluated on the untouched 2022 test set (4,055 hotspot hours at h=1; 4,053 at h=6; 3,982 at h=24). 
                Probabilities calibrated with out-of-fold Isotonic Regression; decision thresholds tuned on 2019 development data.
            </div>
            """,
            unsafe_allow_html=True,
        )

        h_tab_choice = st.radio("Lead Time Horizon:", ["1-Hour", "6-Hours", "24-Hours"], horizontal=True, key="hs_eval_tab")
        h_sel = 1 if "1-Hour" in h_tab_choice else (6 if "6-Hours" in h_tab_choice else 24)

        sub_hs = df_hs[df_hs["horizon"] == h_sel].sort_values("F2", ascending=False).copy() if not df_hs.empty else pd.DataFrame()

        if not sub_hs.empty:
            c_p1, c_p2 = st.columns([1.1, 0.9])

            with c_p1:
                # PR-AUC & F2 Comparison Bar Chart
                fig_comp = go.Figure()
                fig_comp.add_trace(go.Bar(
                    x=sub_hs["model"],
                    y=sub_hs["F2"],
                    name="F₂-Score (Public Health)",
                    marker_color="#00d2ff",
                    text=[f"{v:.3f}" for v in sub_hs["F2"]],
                    textposition="outside",
                ))
                fig_comp.add_trace(go.Bar(
                    x=sub_hs["model"],
                    y=sub_hs["PR_AUC"],
                    name="PR-AUC (Discrimination)",
                    marker_color="#10b981",
                    text=[f"{v:.3f}" for v in sub_hs["PR_AUC"]],
                    textposition="outside",
                ))
                fig_comp.update_xaxes(tickangle=-25)
                fig_comp = apply_dark_theme(fig_comp, title=f"Hotspot Classification Performance (h={h_sel}h)", height=380)
                st.plotly_chart(fig_comp, use_container_width=True)

            with c_p2:
                # False Alarms vs Recall Tradeoff
                fig_fa = px.scatter(
                    sub_hs,
                    x="false_alarms_per_1000",
                    y="recall",
                    size="precision",
                    color="model_family",
                    text="model",
                    labels={"false_alarms_per_1000": "False Alarms per 1,000 Hours", "recall": "Recall (Detection Rate)"},
                )
                fig_fa.update_traces(textposition="top center")
                fig_fa = apply_dark_theme(fig_fa, title=f"Municipal Cost Frontier (h={h_sel}h)", height=380)
                st.plotly_chart(fig_fa, use_container_width=True)

            st.dataframe(
                sub_hs[["model", "model_family", "threshold", "recall", "precision", "F1", "F2", "PR_AUC", "brier", "false_alarms_per_1000"]].style.format({
                    "threshold": "{:.4f}",
                    "recall": "{:.1%}",
                    "precision": "{:.1%}",
                    "F1": "{:.3f}",
                    "F2": "{:.3f}",
                    "PR_AUC": "{:.3f}",
                    "brier": "{:.4f}",
                    "false_alarms_per_1000": "{:.1f}",
                }),
                use_container_width=True,
                height=260,
            )

    with tab_regulatory:
        st.subheader("Regulatory Context: Research Thresholds vs Official EU / WHO Alert Standards")
        st.markdown(
            """
            <div class="sci-callout">
                <b>Academic Transparency & Municipal Governance:</b> It is vital for evaluators and authorities to distinguish 
                the <b>operational research early-warning threshold</b> employed in this project from statutory 
                European Union legal alert levels.
            </div>
            """,
            unsafe_allow_html=True,
        )

        reg_data = [
            {
                "Standard / Framework": "Project Research Hotspot Threshold",
                "NO₂ Value": "≥ 80 µg/m³",
                "Time Averaging": "Hourly Mean",
                "Regulatory Status": "Operational Research Benchmark",
                "Intended Action": "Early proactive traffic metering, dynamic VMS warning, and transit shuttle dispatch before acute health degradation.",
            },
            {
                "Standard / Framework": "WHO Global Air Quality Guideline (2021)",
                "NO₂ Value": "25 µg/m³",
                "Time Averaging": "24-Hour Mean",
                "Regulatory Status": "Health Guideline (Non-binding)",
                "Intended Action": "Target background ceiling for public health protection and chronic cardiovascular prevention.",
            },
            {
                "Standard / Framework": "EU Directive 2008/50/EC Hourly Limit",
                "NO₂ Value": "200 µg/m³",
                "Time Averaging": "Hourly Mean",
                "Regulatory Status": "Binding EU Legal Standard",
                "Intended Action": "Statutory limit value; cannot be exceeded more than 18 hours per calendar year at any single station.",
            },
            {
                "Standard / Framework": "EU Directive 2008/50/EC Alert Threshold",
                "NO₂ Value": "400 µg/m³",
                "Time Averaging": "Exceeded 3 consecutive hours",
                "Regulatory Status": "Mandatory Emergency Legal Alert",
                "Intended Action": "Mandatory emergency protocols, immediate city-wide traffic bans, and public lockdown warnings.",
            },
            {
                "Standard / Framework": "Madrid Protocol Stage 3/4 Action",
                "NO₂ Value": "≥ 250 µg/m³",
                "Time Averaging": "Hourly Mean across ≥2 stations",
                "Regulatory Status": "Municipal Ordinance",
                "Intended Action": "Prohibition of non-resident parking in SER zones, 50% restriction on license plates into M-30.",
            },
        ]

        st.dataframe(pd.DataFrame(reg_data), use_container_width=True, height=260)
