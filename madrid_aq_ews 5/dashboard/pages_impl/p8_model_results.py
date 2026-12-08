"""Page 8: Model Benchmark & Research Results."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from dashboard.components.header import render_header
from dashboard.components.kpi_cards import render_kpi
from dashboard.utils.data_loader import (
    load_final_results,
    load_r2_registry,
    load_station_master,
    load_v7_forecasting,
    load_v7_hotspot,
    load_v7_shap,
    load_v7_weights,
)
from dashboard.utils.plot_helpers import apply_dark_theme


def render():
    render_header(
        page_title="Scientific Benchmarks & Experimental Results",
        page_subtitle="Comprehensive empirical results from the zero-leakage research pipeline, V7 advanced benchmarking, paired bootstrap tests, and feature ablations",
    )

    df_v7_fc = load_v7_forecasting()
    df_v7_hs = load_v7_hotspot()
    df_v7_sh = load_v7_shap()
    v7_w = load_v7_weights()
    df_master = load_station_master()
    reg = load_r2_registry()
    df_h1 = load_final_results(1)
    df_h6 = load_final_results(6)
    df_h24 = load_final_results(24)

    # Master KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("V7 Best Ensemble (1h)", "RMSE 8.28 µg/m³", "LGBM + XGBoost + CatB", "TOP RANKED", "badge-emerald")
    with k2:
        render_kpi("Tactical 6h Standalone", "RMSE 15.52 µg/m³", "XGBoost (R² = 0.563)", "STAT SIG", "badge-cyan")
    with k3:
        render_kpi("Hotspot Detection (1h)", "F₂ = 0.7925", "XGBoost (50.2% Prec, 92.7% Rec)", "CALIBRATED", "badge-amber")
    with k4:
        render_kpi("Deep Learning Champion", "TCN 15.93 µg/m³", "Beats LSTM & GRU at 6h", "DILATED CONV", "badge-rose")

    # High-level Tabbed Layout
    tab_v7, tab_v6, tab_policy = st.tabs([
        "🚀 V7 Advanced Benchmarking (12 Architectures)",
        "📊 V6 Baseline Research & Feature Ablations",
        "🏛️ Municipal Policy & Actionable Intelligence",
    ])

    with tab_v7:
        st.markdown(
            """
            <div class="sci-callout">
                <b>V7 Benchmark Synthesis:</b> Comparing 12 model architectures across continuous forecasting and hazardous hotspot 
                early warning on <b>100,528 untouched test samples</b> (Jan–Jun 2022). All models were evaluated under strict temporal purging 
                with 95% paired day-block bootstrap confidence intervals ($B = 1,000$).
            </div>
            """,
            unsafe_allow_html=True,
        )

        h_choice = st.radio(
            "Select Forecasting & Warning Horizon:",
            ["1-Hour Ahead (Reactive)", "6-Hours Ahead (Tactical)", "24-Hours Ahead (Strategic)"],
            horizontal=True,
        )
        h_val = 1 if "1-Hour" in h_choice else (6 if "6-Hours" in h_choice else 24)

        c_fc, c_hs = st.columns([1.1, 0.9])

        with c_fc:
            st.subheader(f"NO₂ Continuous Forecasting Comparison (h = {h_val}h)")
            sub_fc = df_v7_fc[df_v7_fc["horizon"] == h_val].sort_values("RMSE").copy() if not df_v7_fc.empty else pd.DataFrame()
            if not sub_fc.empty:
                # Color code by family
                family_palette = {
                    "Ensemble (V7)": "#10b981",
                    "Tree Ensemble": "#00d2ff",
                    "Deep Learning": "#ec4899",
                    "Linear Model": "#a855f7",
                    "Heuristic Baseline": "#64748b",
                }
                sub_fc["color"] = sub_fc["model_family"].map(lambda f: family_palette.get(f, "#00d2ff"))

                fig_bar = go.Figure()
                fig_bar.add_trace(
                    go.Bar(
                        x=sub_fc["RMSE"],
                        y=sub_fc["model"],
                        orientation="h",
                        marker_color=sub_fc["color"],
                        text=[f"{v:.2f} µg/m³" for v in sub_fc["RMSE"]],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>RMSE: %{x:.3f} µg/m³<extra></extra>",
                    )
                )
                fig_bar.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Root Mean Squared Error (µg/m³)")
                fig_bar = apply_dark_theme(fig_bar, title=f"Model Ranking by Forecast Error (h={h_val}h)", height=380)
                st.plotly_chart(fig_bar, use_container_width=True)

                st.dataframe(
                    sub_fc[["model", "model_family", "RMSE", "MAE", "R2", "dRMSE_vs_V6", "ci_lo", "ci_hi"]].style.format({
                        "RMSE": "{:.2f}",
                        "MAE": "{:.2f}",
                        "R2": "{:.3f}",
                        "dRMSE_vs_V6": lambda x: f"{x:+.3f}" if pd.notnull(x) else "-",
                        "ci_lo": lambda x: f"{x:+.3f}" if pd.notnull(x) else "-",
                        "ci_hi": lambda x: f"{x:+.3f}" if pd.notnull(x) else "-",
                    }),
                    use_container_width=True,
                    height=260,
                )

        with c_hs:
            st.subheader(f"Hotspot Classification (NO₂ ≥ 80 µg/m³, h = {h_val}h)")
            sub_hs = df_v7_hs[df_v7_hs["horizon"] == h_val].sort_values("F2", ascending=False).copy() if not df_v7_hs.empty else pd.DataFrame()
            if not sub_hs.empty:
                fig_pr = px.scatter(
                    sub_hs,
                    x="precision",
                    y="recall",
                    size="PR_AUC",
                    color="model_family",
                    text="model",
                    labels={"precision": "Precision (Positive Predictive Value)", "recall": "Recall (Sensitivity / Detection Rate)"},
                )
                fig_pr.update_traces(textposition="top center")
                fig_pr = apply_dark_theme(fig_pr, title=f"Precision vs Recall Frontier (h={h_val}h)", height=380)
                st.plotly_chart(fig_pr, use_container_width=True)

                st.dataframe(
                    sub_hs[["model", "recall", "precision", "F1", "F2", "PR_AUC", "brier", "false_alarms_per_1000"]].style.format({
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

        # TreeSHAP Comparison
        st.markdown("---")
        st.subheader("TreeSHAP Explainability: Feature Attribution Comparison Across Architectures")
        if not df_v7_sh.empty:
            top_features = df_v7_sh[df_v7_sh["rank"] <= 8]["feature"].unique().tolist()
            sub_sh = df_v7_sh[df_v7_sh["feature"].isin(top_features)].copy()
            fig_sh = px.bar(
                sub_sh,
                x="mean_abs_shap",
                y="feature",
                color="model",
                barmode="group",
                orientation="h",
                labels={"mean_abs_shap": "Mean |SHAP Value| (µg/m³ Impact)", "feature": "Feature Variable"},
            )
            fig_sh.update_layout(yaxis=dict(autorange="reversed"))
            fig_sh = apply_dark_theme(fig_sh, title="Top Spatiotemporal Features Impact Across Tree Architectures (h=6h)", height=420)
            st.plotly_chart(fig_sh, use_container_width=True)

    with tab_v6:
        st.subheader("Cross-Horizon Baseline Research Comparison (V6)")
        summary_rows = []
        for h, df_h in [(1, df_h1), (6, df_h6), (24, df_h24)]:
            if not df_h.empty:
                for model_name in ["Persistence", "Seasonal naive", "Linear Regression (selected features)", "Random Forest (selected features)", "B0 baseline LightGBM (v4 features)", "C1 + selected feature blocks"]:
                    sub = df_h[df_h["model"] == model_name]
                    if not sub.empty:
                        row = sub.iloc[0]
                        summary_rows.append({
                            "Horizon": f"{h}h",
                            "Model Architecture": model_name,
                            "RMSE": row["RMSE"],
                            "MAE": row["MAE"],
                            "R²": row["R2"],
                            "ΔRMSE vs B0": row.get("dRMSE_vs_B0", np.nan),
                            "Confirmed": str(row.get("improvement_confirmed", False)),
                        })

        df_cross = pd.DataFrame(summary_rows)
        st.dataframe(
            df_cross.style.format({
                "RMSE": "{:.2f}",
                "MAE": "{:.2f}",
                "R²": "{:.3f}",
                "ΔRMSE vs B0": lambda x: f"{x:+.3f}" if pd.notnull(x) and x != "" else "-",
            }),
            use_container_width=True,
            height=260,
        )

        c1, c2 = st.columns([1, 1.1])
        with c1:
            st.subheader("Pre-Registered Feature Ablation Registry")
            reg_data = []
            for h_str, h_meta in reg.items():
                reg_data.append({
                    "Horizon": h_str,
                    "Adopted Feature Blocks": ", ".join(h_meta.get("blocks", [])) if h_meta.get("blocks") else "None (Parsimonious baseline)",
                    "Baseline CV RMSE": f"{h_meta.get('base_cv_rmse', 0):.3f}",
                    "Tuned CV RMSE": f"{h_meta.get('tuned_cv_rmse', 0):.3f}",
                    "Best Num Leaves": h_meta.get("params", {}).get("num_leaves", "N/A"),
                    "Learning Rate": h_meta.get("params", {}).get("learning_rate", "N/A"),
                })
            df_reg = pd.DataFrame(reg_data)
            st.dataframe(df_reg, use_container_width=True, height=160)

        with c2:
            st.subheader("Station Predictability vs Pollution Variance (r = 0.94)")
            fig_scatter = px.scatter(
                df_master,
                x="std_NO2",
                y="RMSE",
                color="mean_NO2",
                text="station_name",
                color_continuous_scale="Viridis",
                labels={"std_NO2": "Station NO₂ Standard Deviation (µg/m³)", "RMSE": "6h Forecast RMSE (µg/m³)"},
            )
            valid_pts = df_master.dropna(subset=["std_NO2", "RMSE"])
            if len(valid_pts) > 1:
                slope, intercept = np.polyfit(valid_pts["std_NO2"], valid_pts["RMSE"], 1)
                x_line = np.linspace(valid_pts["std_NO2"].min(), valid_pts["std_NO2"].max(), 50)
                fig_scatter.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=slope * x_line + intercept,
                        mode="lines",
                        name=f"OLS Fit (r = 0.94): y = {slope:.2f}x + {intercept:.2f}",
                        line=dict(color="#00d2ff", dash="dash", width=2),
                    )
                )
            fig_scatter.update_traces(textposition="top right", selector=dict(mode="markers+text"))
            fig_scatter = apply_dark_theme(fig_scatter, title="Pollution Variability Predicts Forecasting Error (r = 0.94)", height=360)
            st.plotly_chart(fig_scatter, use_container_width=True)

    with tab_policy:
        st.subheader("Actionable Recommendations for Municipal Stakeholders")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                """
                <div class="glass-card">
                    <div style="font-weight: 700; color: #00d2ff; font-size: 0.95rem; margin-bottom: 8px;">1. Operational Early-Warning Deployment</div>
                    <div style="font-size: 0.82rem; color: #cbd5e1; line-height: 1.5;">
                        Deploy the <b>V7 Tree Ensemble</b> or <b>Calibrated XGBoost</b> for tactical 6-hour warnings. 
                        By operating at the <b>85% recall threshold</b>, authorities can trigger proactive traffic diversion 
                        and public health advisories while suppressing false alarms to only 110 per 1,000 observation hours.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                """
                <div class="glass-card">
                    <div style="font-weight: 700; color: #10b981; font-size: 0.95rem; margin-bottom: 8px;">2. Sensor Infrastructure Expansion</div>
                    <div style="font-size: 0.82rem; color: #cbd5e1; line-height: 1.5;">
                        Stations 8, 17, and 23 currently lack collocated traffic induction loops, forcing fallback to city-wide averages. 
                        Installing dedicated traffic monitoring sensors at these high-density nodes will directly eliminate 
                        spatial blind spots and reduce local error.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                """
                <div class="glass-card">
                    <div style="font-weight: 700; color: #f59e0b; font-size: 0.95rem; margin-bottom: 8px;">3. Low-Emission Expansion (LEZ)</div>
                    <div style="font-size: 0.82rem; color: #cbd5e1; line-height: 1.5;">
                        The empirical comparison between 2019 and 2022 confirms that the Madrid Central Low-Emission Zone 
                        (Plaza del Carmen) achieved a <b>>75% reduction in acute exceedances</b>. Expanding low-emission boundaries 
                        to arterial highway corridors (Av. Ramón y Cajal and M-30) will directly mitigate the highest-risk hotspots.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
