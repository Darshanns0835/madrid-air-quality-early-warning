"""Glassmorphic KPI Card component."""
import streamlit as st


def render_kpi(title, value, subtext="", badge_text="", badge_class="badge-cyan"):
    """Renders a single high-density glassmorphic KPI card."""
    badge_html = f'<span class="{badge_class}">{badge_text}</span>' if badge_text else ""
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi-title">
                <span>{title}</span>
                {badge_html}
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

