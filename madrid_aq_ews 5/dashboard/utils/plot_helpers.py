"""Plotly styling helpers for dark-mode Bloomberg/Palantir aesthetics."""
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import dashboard.config as cfg


def apply_dark_theme(fig, title=None, height=450, margin=None):
    """Applies high-density dark UI styling to any Plotly figure."""
    m = margin or dict(l=40, r=30, t=50 if title else 25, b=40)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.5)",
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif", color="#e2e8f0", size=12),
        height=height,
        margin=m,
        title=dict(
            text=title or "",
            font=dict(size=14, color="#f8fafc"),
            x=0.01,
            y=0.96,
        ) if title else None,
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.8)",
            bordercolor="rgba(255, 255, 255, 0.1)",
            borderwidth=1,
            font=dict(size=11, color="#cbd5e1"),
        ),
        hoverlabel=dict(
            bgcolor="#1e293b",
            bordercolor="#334155",
            font=dict(color="#f8fafc", size=12),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="rgba(255, 255, 255, 0.12)",
        linecolor="rgba(255, 255, 255, 0.12)",
        tickfont=dict(color="#94a3b8", size=11),
    )
    fig.update_yaxes(
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="rgba(255, 255, 255, 0.12)",
        linecolor="rgba(255, 255, 255, 0.12)",
        tickfont=dict(color="#94a3b8", size=11),
    )
    return fig


def plot_ranked_bars(df, x_col, y_col, color_col=None, title=None, height=520, orientation="h"):
    """Horizontal bar chart ranked by value."""
    if orientation == "h":
        df_sorted = df.sort_values(x_col, ascending=True)
        fig = px.bar(
            df_sorted,
            x=x_col,
            y=y_col,
            color=color_col,
            orientation="h",
            color_continuous_scale="Viridis",
            labels={x_col: x_col.replace("_", " ").title(), y_col: ""},
        )
    else:
        df_sorted = df.sort_values(y_col, ascending=False)
        fig = px.bar(
            df_sorted,
            x=x_col,
            y=y_col,
            color=color_col,
            labels={y_col: y_col.replace("_", " ").title(), x_col: ""},
        )
    return apply_dark_theme(fig, title=title, height=height)


def plot_confusion_matrix(tp, fp, fn, tn, title="Confusion Matrix"):
    """Plots a 2x2 confusion matrix with counts and percentages."""
    z = [[tn, fp], [fn, tp]]
    x = ["Predicted Negative", "Predicted Hotspot (≥80)"]
    y = ["Actual Clean", "Actual Hotspot (≥80)"]

    total = tp + fp + fn + tn
    annotations = []
    labels = [
        [f"True Negatives<br><b>{tn:,}</b><br>({tn/total:.1%})", f"False Alarms<br><b>{fp:,}</b><br>({fp/total:.1%})"],
        [f"Missed Hotspots<br><b>{fn:,}</b><br>({fn/total:.1%})", f"Hits (Detected)<br><b>{tp:,}</b><br>({tp/total:.1%})"],
    ]

    for i in range(2):
        for j in range(2):
            annotations.append(
                dict(
                    x=x[j],
                    y=y[i],
                    text=labels[i][j],
                    showarrow=False,
                    font=dict(color="#ffffff", size=13),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale=[[0, "#1e293b"], [0.5, "#0284c7"], [1.0, "#00d2ff"]],
            showscale=False,
        )
    )
    fig.update_layout(annotations=annotations)
    return apply_dark_theme(fig, title=title, height=360)


def plot_shap_direction(df_shap, top_n=20, title="SHAP Direction Analysis"):
    """Creates signed horizontal bar chart showing positive vs negative risk factors."""
    df_top = df_shap.head(top_n).copy()
    df_top = df_top.sort_values("mean_shap", ascending=True)

    colors = []
    for d in df_top["direction"]:
        if d == "positive risk":
            colors.append("#ef4444")  # Red: elevates hotspot risk
        elif d == "negative risk":
            colors.append("#00d2ff")  # Cyan: suppresses hotspot risk
        else:
            colors.append("#64748b")  # Gray: neutral

    fig = go.Figure(
        go.Bar(
            x=df_top["mean_shap"],
            y=df_top["label"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.15)", width=1)),
            hovertemplate="<b>%{y}</b><br>Mean SHAP: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    fig.update_xaxes(title="Mean SHAP (Positive = Elevates Hotspot Probability)")
    return apply_dark_theme(fig, title=title, height=540)


def plot_distance_decay(df_pairs, title="Spatial Correlation Distance Decay"):
    """Plots station pairwise distance vs Pearson correlation with exponential fit."""
    if df_pairs is None or df_pairs.empty:
        fig = go.Figure()
        return apply_dark_theme(fig, title=title, height=420)
    
    df_p = df_pairs.copy()
    corr_col = None
    for cand in ["pearson_correlation", "correlation_r", "correlation", "r"]:
        if cand in df_p.columns:
            corr_col = cand
            break
    if corr_col is None:
        corr_col = df_p.columns[3] if len(df_p.columns) > 3 else df_p.columns[-1]

    dist_col = None
    for cand in ["distance_km", "distance", "dist_km", "dist"]:
        if cand in df_p.columns:
            dist_col = cand
            break
    if dist_col is None:
        dist_col = df_p.columns[2] if len(df_p.columns) > 2 else df_p.columns[0]

    df_p[corr_col] = pd.to_numeric(df_p[corr_col], errors="coerce")
    df_p[dist_col] = pd.to_numeric(df_p[dist_col], errors="coerce")
    df_p = df_p.dropna(subset=[corr_col, dist_col])

    if "pair_label" not in df_p.columns and "station_a" in df_p.columns and "station_b" in df_p.columns:
        df_p["pair_label"] = df_p["station_a"].astype(str) + " ↔ " + df_p["station_b"].astype(str)
    elif "pair_label" not in df_p.columns:
        df_p["pair_label"] = "Station Pair"

    fig = go.Figure()

    # Scatter points
    fig.add_trace(
        go.Scatter(
            x=df_p[dist_col],
            y=df_p[corr_col],
            mode="markers",
            marker=dict(
                size=7,
                color=df_p[corr_col],
                colorscale="Viridis",
                opacity=0.75,
                line=dict(color="rgba(255,255,255,0.2)", width=1),
            ),
            text=df_p["pair_label"],
            hovertemplate="<b>%{text}</b><br>Distance: %{x:.2f} km<br>Correlation: %{y:.3f}<extra></extra>",
            name="Station Pairs (276)",
        )
    )

    # Exponential decay curve
    d_vals = np.linspace(0, df_p[dist_col].max() * 1.05, 100)
    # rho(d) = 0.18 * exp(-0.145 * d) + 0.73
    fit_vals = 0.18 * np.exp(-0.145 * d_vals) + 0.73
    fig.add_trace(
        go.Scatter(
            x=d_vals,
            y=fit_vals,
            mode="lines",
            line=dict(color="#00d2ff", width=2.5),
            name="Decay Fit: ρ(d) = 0.18·e^(-0.145d) + 0.73",
        )
    )

    fig.update_xaxes(title="Euclidean Distance (km)")
    fig.update_yaxes(title="Pearson Correlation (r)")
    return apply_dark_theme(fig, title=title, height=420)

