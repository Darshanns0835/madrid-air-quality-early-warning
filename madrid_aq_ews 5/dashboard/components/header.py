"""Header banner component for the dashboard."""
import streamlit as st


def render_header(page_title=None, page_subtitle=None):
    """Renders the top executive header banner."""
    title = page_title or "Urban Air-Quality Hotspot Intelligence Platform"
    subtitle = (
        page_subtitle
        or "Explainable Spatiotemporal Early-Warning System Using Traffic, Weather & Sensor Networks • Madrid 24-Station Grid"
    )

    st.markdown(
        f"""
        <div class="header-container">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px;">
                <div>
                    <h1 class="header-title">
                        <span style="color: #00d2ff;">✦</span> {title}
                    </h1>
                    <div class="header-subtitle">{subtitle}</div>
                </div>
                <div style="display: flex; gap: 10px; align-items: center;">
                    <div class="status-pill">
                        <span class="status-dot"></span>
                        <span>LEAK-FREE VERIFIED</span>
                    </div>
                    <div style="background: rgba(255,255,255,0.06); padding: 4px 10px; border-radius: 20px; font-size: 0.75rem; color: #94a3b8; border: 1px solid rgba(255,255,255,0.08);">
                        24 STATIONS • 208K HRS
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

