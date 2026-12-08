"""Page 3: NO2 Multi-Horizon Forecasting Centre & Trajectory Verification."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from dashboard.components.header import render_header
from dashboard.components.kpi_cards import render_kpi
from dashboard.utils.data_loader import (
    load_final_results,
    load_station_rmse,
    load_station_master,
    load_v7_forecasting,
    load_replay_database,
)
from dashboard.utils.plot_helpers import apply_dark_theme


def render():
    render_header(
        page_title="NO₂ Multi-Horizon Forecasting Centre",
        page_subtitle="Continuous NO₂ concentration forecasting across 1h, 6h, and 24h lead times evaluated on the untouched 2022 test set",
    )

    df_v7_fc = load_v7_forecasting()
    df_replay = load_replay_database()
    df_master = load_station_master()

    # Top KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("1h Forecast Champion", "RMSE 8.28 µg/m³", "V7 Tree Ensemble (R² = 0.875)", "REACTIVE", "badge-emerald")
    with k2:
        render_kpi("6h Tactical Champion", "RMSE 15.52 µg/m³", "XGBoost (R² = 0.563)", "TACTICAL", "badge-cyan")
    with k3:
        render_kpi("24h Planning Champion", "RMSE 17.45 µg/m³", "Extra Trees (R² = 0.444)", "STRATEGIC", "badge-amber")
    with k4:
        render_kpi("Deep Learning Champion", "TCN 15.93 µg/m³", "Beats LSTM & GRU at 6h", "NEURAL", "badge-rose")

    tab_trajectory, tab_h1, tab_h6, tab_h24 = st.tabs([
        "📈 Multi-Horizon Forecast Curves (Actual vs 1h / 6h / 24h)",
        "⚡ Horizon 1h Evaluation (Tree Ensemble)",
        "🎯 Horizon 6h Evaluation (XGBoost)",
        "📅 Horizon 24h Evaluation (Extra Trees)",
    ])

    with tab_trajectory:
        st.subheader("Multi-Horizon Continuous Forecasting Curves & Parity Verification")
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 12px;">
                Simultaneously compare continuous predictions from the three winning architectures against actual ground truth 
                across any of the 24 regulatory stations in Greater Madrid.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not df_replay.empty:
            c_stn, c_range = st.columns([1.2, 1.0])
            with c_stn:
                stn_names = [f"#{row.station}: {row.station_name}" for _, row in df_master.iterrows()]
                sel_stn_label = st.selectbox("Select Station for Time-Series Inspection:", stn_names, index=3)  # Escuelas Aguirre default
                stn_id = int(sel_stn_label.split(":")[0].replace("#", ""))

            with c_range:
                window_choice = st.selectbox("Inspection Window:", ["Last 7 Days (June 2022)", "Winter Inversion Week (Jan 10–17, 2022)", "Spring Traffic Week (Mar 21–28, 2022)", "Complete Month (May 2022)"])

            stn_data = df_replay[df_replay["station"] == stn_id].sort_values("ts").copy()

            if "Winter" in window_choice:
                plot_data = stn_data[(stn_data["ts"] >= "2022-01-10") & (stn_data["ts"] <= "2022-01-17")]
            elif "Spring" in window_choice:
                plot_data = stn_data[(stn_data["ts"] >= "2022-03-21") & (stn_data["ts"] <= "2022-03-28")]
            elif "Month" in window_choice:
                plot_data = stn_data[(stn_data["ts"] >= "2022-05-01") & (stn_data["ts"] <= "2022-05-31")]
            else:
                plot_data = stn_data.tail(168)

            fig_multi = go.Figure()

            # Observed sensor
            fig_multi.add_trace(go.Scatter(
                x=plot_data["ts"],
                y=plot_data["obs_current"],
                name="Observed Telemetry (t)",
                line=dict(color="#cbd5e1", width=2.0),
                mode="lines",
            ))

            # 1h Forecast
            fig_multi.add_trace(go.Scatter(
                x=plot_data["ts"],
                y=plot_data["pred_h1"],
                name="1h Forecast (V7 Tree Ensemble)",
                line=dict(color="#10b981", width=1.5, dash="dot"),
                mode="lines",
            ))

            # 6h Forecast
            fig_multi.add_trace(go.Scatter(
                x=plot_data["ts"],
                y=plot_data["pred_h6"],
                name="6h Forecast (XGBoost)",
                line=dict(color="#00d2ff", width=2.2),
                mode="lines",
            ))

            # 24h Forecast
            fig_multi.add_trace(go.Scatter(
                x=plot_data["ts"],
                y=plot_data["pred_h24"],
                name="24h Forecast (Extra Trees)",
                line=dict(color="#f59e0b", width=1.5, dash="dash"),
                mode="lines",
            ))

            fig_multi.add_hline(y=80.0, line_dash="dash", line_color="#ef4444", annotation_text="Hotspot Warning Threshold (80 µg/m³)")
            fig_multi = apply_dark_theme(fig_multi, title=f"Actual vs Multi-Horizon Forecast Curves: #{stn_id} ({window_choice})", height=420)
            st.plotly_chart(fig_multi, use_container_width=True)

            # Two Column Parity & Error Breakdown
            c_p1, c_p2 = st.columns([1, 1])

            with c_p1:
                st.subheader("6h Forecast Parity Scatter (Actual vs Predicted)")
                # Sample 400 points for crisp interactive rendering
                sample_pts = plot_data.sample(min(len(plot_data), 400), random_state=42)
                fig_par = px.scatter(
                    sample_pts,
                    x="target_h6",
                    y="pred_h6",
                    color="risk_tier",
                    color_discrete_map={
                        "Critical Risk": "#ef4444",
                        "High Risk": "#f97316",
                        "Moderate Risk": "#00d2ff",
                        "Low Risk": "#10b981",
                    },
                    labels={"target_h6": "Actual Target NO₂ at t+6h (µg/m³)", "pred_h6": "Predicted NO₂ at t+6h (µg/m³)"},
                )
                # 1:1 Parity line
                max_v = max(sample_pts["target_h6"].max(), sample_pts["pred_h6"].max(), 100)
                fig_par.add_trace(go.Scatter(
                    x=[0, max_v],
                    y=[0, max_v],
                    mode="lines",
                    name="1:1 Perfect Parity",
                    line=dict(color="#64748b", dash="dash"),
                ))
                fig_par = apply_dark_theme(fig_par, title="Parity Accuracy (XGBoost 6h)", height=340)
                st.plotly_chart(fig_par, use_container_width=True)

            with c_p2:
                st.subheader("Multi-Horizon Station Error Metrics")
                err_h1_rmse = np.sqrt(np.mean((plot_data["pred_h1"] - plot_data["target_h1"])**2))
                err_h6_rmse = np.sqrt(np.mean((plot_data["pred_h6"] - plot_data["target_h6"])**2))
                err_h24_rmse = np.sqrt(np.mean((plot_data["pred_h24"] - plot_data["target_h24"])**2))

                st_df = pd.DataFrame([
                    {"Horizon": "1-Hour (Ensemble)", "RMSE": f"{err_h1_rmse:.2f} µg/m³", "MAE": f"{np.mean(np.abs(plot_data['pred_h1'] - plot_data['target_h1'])):.2f} µg/m³", "Correlation": f"{np.corrcoef(plot_data['pred_h1'], plot_data['target_h1'])[0,1]:.3f}"},
                    {"Horizon": "6-Hour (XGBoost)", "RMSE": f"{err_h6_rmse:.2f} µg/m³", "MAE": f"{np.mean(np.abs(plot_data['pred_h6'] - plot_data['target_h6'])):.2f} µg/m³", "Correlation": f"{np.corrcoef(plot_data['pred_h6'], plot_data['target_h6'])[0,1]:.3f}"},
                    {"Horizon": "24-Hour (Extra Trees)", "RMSE": f"{err_h24_rmse:.2f} µg/m³", "MAE": f"{np.mean(np.abs(plot_data['pred_h24'] - plot_data['target_h24'])):.2f} µg/m³", "Correlation": f"{np.corrcoef(plot_data['pred_h24'], plot_data['target_h24'])[0,1]:.3f}"},
                ])
                st.dataframe(st_df, use_container_width=True, height=160)

    for tab, h_val in zip([tab_h1, tab_h6, tab_h24], [1, 6, 24]):
        with tab:
            render_horizon_evaluation(h_val, df_v7_fc)


def render_horizon_evaluation(h, df_fc):
    sub = df_fc[df_fc["horizon"] == h].sort_values("RMSE").copy() if not df_fc.empty else pd.DataFrame()
    if sub.empty:
        st.info("Evaluation data pending.")
        return

    st.subheader(f"Full Model Benchmark Hierarchy: Horizon h = {h} Hour{'s' if h>1 else ''}")

    c_t, c_b = st.columns([1.1, 0.9])
    with c_t:
        st.dataframe(
            sub[["model", "model_family", "RMSE", "MAE", "R2", "dRMSE_vs_V6", "ci_lo", "ci_hi"]].style.format({
                "RMSE": "{:.2f}",
                "MAE": "{:.2f}",
                "R2": "{:.3f}",
                "dRMSE_vs_V6": lambda x: f"{x:+.3f}" if pd.notnull(x) else "-",
                "ci_lo": lambda x: f"{x:+.3f}" if pd.notnull(x) else "-",
                "ci_hi": lambda x: f"{x:+.3f}" if pd.notnull(x) else "-",
            }),
            use_container_width=True,
            height=340,
        )

    with c_b:
        fig = px.bar(
            sub,
            x="RMSE",
            y="model",
            orientation="h",
            color="model_family",
            labels={"RMSE": "RMSE (µg/m³)", "model": ""},
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        fig = apply_dark_theme(fig, title=f"Ranking by Prediction Error (h={h}h)", height=340)
        st.plotly_chart(fig, use_container_width=True)
