"""Navigation sidebar component."""
import streamlit as st


PAGES = [
    ("📊 Executive Overview", "overview"),
    ("🗺️ Interactive Madrid Map", "map"),
    ("⏱️ NO₂ Forecasting Centre", "forecasting"),
    ("🚨 Hotspot Early-Warning Centre", "hotspots"),
    ("🧠 Explainable AI (SHAP)", "shap"),
    ("🌐 Spatial Intelligence", "spatial"),
    ("📈 Temporal Pollution Dynamics", "temporal"),
    ("🔬 Model Benchmark & Research", "benchmarks"),
]


def render_sidebar():
    """Renders the navigation sidebar and returns the selected page identifier."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 12px 4px 20px 4px;">
                <div style="font-size: 0.72rem; letter-spacing: 0.12em; color: #00d2ff; font-weight: 700; text-transform: uppercase;">
                    Environmental AI Platform
                </div>
                <div style="font-size: 1.15rem; font-weight: 800; color: #f8fafc; margin-top: 4px;">
                    Madrid AQ-EWS v5.0
                </div>
                <div style="font-size: 0.78rem; color: #64748b;">
                    MSc Data Science Research Platform
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='font-size: 0.75rem; color: #94a3b8; font-weight: 600; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.05em;'>Navigation</div>",
            unsafe_allow_html=True,
        )

        page_labels = [p[0] for p in PAGES]
        selected_label = st.radio(
            "Select Section",
            page_labels,
            label_visibility="collapsed",
            index=0,
        )
        selected_page = dict(PAGES)[selected_label]

        st.markdown("---")

        st.markdown(
            """
            <div style="padding: 10px 4px;">
                <div style="font-size: 0.72rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px;">
                    Research Rigour
                </div>
                <div style="font-size: 0.78rem; color: #94a3b8; line-height: 1.5;">
                    <div style="display: flex; gap: 6px; margin-bottom: 4px;">
                        <span style="color: #10b981;">✓</span>
                        <span><b>Zero-Leakage:</b> 2022 test set strictly held out</span>
                    </div>
                    <div style="display: flex; gap: 6px; margin-bottom: 4px;">
                        <span style="color: #10b981;">✓</span>
                        <span><b>Threshold:</b> NO₂ ≥ 80 µg/m³</span>
                    </div>
                    <div style="display: flex; gap: 6px; margin-bottom: 4px;">
                        <span style="color: #10b981;">✓</span>
                        <span><b>Purging:</b> Forward-chaining time purge</span>
                    </div>
                    <div style="display: flex; gap: 6px;">
                        <span style="color: #10b981;">✓</span>
                        <span><b>Significance:</b> 2,000-fold day bootstrap</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="margin-top: 24px; padding: 12px; background: rgba(255,255,255,0.03); border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); font-size: 0.72rem; color: #64748b;">
                Built for Municipal Environmental Authorities & Research Evaluators.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page

