"""Leaflet Interactive Map Embedder for Madrid Air Quality Intelligence."""
import streamlit as st
import streamlit.components.v1 as components
import json


def render_leaflet_map(df_stations, color_by="risk_tier", height=600, replay_timestamp=None):
    """
    Renders an interactive Leaflet.js map with Esri Dark Gray canvas,
    supporting both static spatial analysis and dynamic V8 historical early-warning replay.
    """
    stations_data = []
    for _, row in df_stations.iterrows():
        stn = {
            "id": int(row.get("station", 0)),
            "code": str(row.get("station_code", "")),
            "name": str(row.get("station_name", f"Station #{row.get('station', 0)}")),
            "lat": float(row.get("lat", 40.4168)),
            "lon": float(row.get("lon", -3.7038)),
            "type": str(row.get("station_type", "Urban Background")),
            "mean_NO2": float(row.get("mean_NO2", row.get("obs_current", 0.0))),
            "obs_current": float(row.get("obs_current", row.get("mean_NO2", 0.0))),
            "pred_h1": float(row.get("pred_h1", 0.0)),
            "pred_h6": float(row.get("pred_h6", 0.0)),
            "pred_h24": float(row.get("pred_h24", 0.0)),
            "prob_h1": float(row.get("prob_h1", 0.0)),
            "prob_h6": float(row.get("prob_h6", 0.0)),
            "prob_h24": float(row.get("prob_h24", 0.0)),
            "risk_tier": str(row.get("risk_tier", "Low Risk")),
            "delta_6h": float(row.get("delta_6h", 0.0)),
            "rapid_increase": bool(row.get("rapid_increase", False)),
            "persistent_episode": bool(row.get("persistent_episode", False)),
            "hotspot_rate": float(row.get("hotspot_rate_pct", 0.0)),
            "cluster_label": str(row.get("cluster_label", "Urban Corridor")),
            "cluster_id": int(row.get("kmeans_cluster", 0)),
            "rmse": float(row.get("RMSE", 0.0)),
            "has_traffic": bool(row.get("has_traffic_sensor", True)),
        }
        stations_data.append(stn)

    stations_json = json.dumps(stations_data)
    replay_label = f"HISTORICAL REPLAY: {replay_timestamp}" if replay_timestamp else "OFFLINE HISTORICAL INTELLIGENCE"

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <style>
            body {{
                margin: 0;
                padding: 0;
                background-color: #0b0f19;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }}
            #map {{
                width: 100%;
                height: {height}px;
                background: #0b0f19;
                border-radius: 12px;
                border: 1px solid rgba(255,255,255,0.1);
            }}
            .leaflet-popup-content-wrapper {{
                background: rgba(15, 23, 42, 0.96);
                backdrop-filter: blur(14px);
                color: #e2e8f0;
                border: 1px solid rgba(255,255,255,0.18);
                border-radius: 10px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.7);
            }}
            .leaflet-popup-tip {{
                background: rgba(15, 23, 42, 0.96);
            }}
            .popup-title {{
                font-size: 15px;
                font-weight: 700;
                color: #00d2ff;
                margin-bottom: 6px;
                border-bottom: 1px solid rgba(255,255,255,0.1);
                padding-bottom: 4px;
            }}
            .popup-row {{
                display: flex;
                justify-content: space-between;
                gap: 14px;
                font-size: 12px;
                margin: 3px 0;
                color: #cbd5e1;
            }}
            .popup-val {{
                font-weight: 600;
                color: #f8fafc;
                font-family: ui-monospace, Menlo, Consolas, monospace;
            }}
            .risk-badge {{
                display: inline-block;
                padding: 2px 8px;
                border-radius: 4px;
                font-size: 11px;
                font-weight: 700;
            }}
            .badge-critical {{ background: rgba(239,68,68,0.25); color: #fca5a5; border: 1px solid #ef4444; }}
            .badge-high {{ background: rgba(249,115,22,0.25); color: #fdba74; border: 1px solid #f97316; }}
            .badge-moderate {{ background: rgba(0,210,255,0.25); color: #7dd3fc; border: 1px solid #00d2ff; }}
            .badge-low {{ background: rgba(16,185,129,0.25); color: #6ee7b7; border: 1px solid #10b981; }}
            
            .watermark-banner {{
                position: absolute;
                top: 12px;
                left: 55px;
                background: rgba(15, 23, 42, 0.9);
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 6px;
                padding: 5px 12px;
                color: #38bdf8;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.05em;
                z-index: 1000;
                box-shadow: 0 4px 12px rgba(0,0,0,0.5);
                pointer-events: none;
            }}
            .legend-box {{
                position: absolute;
                bottom: 20px;
                right: 20px;
                background: rgba(15, 23, 42, 0.92);
                backdrop-filter: blur(10px);
                padding: 12px 16px;
                border-radius: 8px;
                border: 1px solid rgba(255,255,255,0.15);
                color: #e2e8f0;
                font-size: 11px;
                z-index: 1000;
                pointer-events: auto;
            }}
            .legend-item {{
                display: flex;
                align-items: center;
                gap: 8px;
                margin: 4px 0;
            }}
            .legend-dot {{
                width: 10px;
                height: 10px;
                border-radius: 50%;
            }}
        </style>
    </head>
    <body>
        <div id="map"></div>
        <div class="watermark-banner">⚡ {replay_label}</div>
        <div class="legend-box" id="legend"></div>

        <script>
            const stations = {stations_json};
            const colorBy = "{color_by}";

            const map = L.map('map', {{
                center: [40.428, -3.695],
                zoom: 12,
                zoomControl: true
            }});

            // Esri High-Contrast Dark Gray Canvas (Clean, Free, Zero Watermark)
            L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
                attribution: '&copy; Esri, DeLorme, NAVTEQ',
                maxZoom: 16
            }}).addTo(map);

            L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
                attribution: '',
                maxZoom: 16
            }}).addTo(map);

            function getColor(stn) {{
                if (colorBy === "risk_tier") {{
                    if (stn.risk_tier === "Critical Risk") return "#ef4444";
                    if (stn.risk_tier === "High Risk") return "#f97316";
                    if (stn.risk_tier === "Moderate Risk") return "#00d2ff";
                    return "#10b981";
                }} else if (colorBy === "prob_h6") {{
                    const val = stn.prob_h6;
                    if (val >= 0.50) return "#ef4444";
                    if (val >= 0.25) return "#f97316";
                    if (val >= 0.12) return "#00d2ff";
                    return "#10b981";
                }} else if (colorBy === "pred_h6") {{
                    const val = stn.pred_h6;
                    if (val >= 80) return "#ef4444";
                    if (val >= 60) return "#f97316";
                    if (val >= 40) return "#00d2ff";
                    return "#10b981";
                }} else if (colorBy === "obs_current") {{
                    const val = stn.obs_current;
                    if (val >= 80) return "#ef4444";
                    if (val >= 60) return "#f97316";
                    if (val >= 40) return "#00d2ff";
                    return "#10b981";
                }} else if (colorBy === "cluster") {{
                    const cid = stn.cluster_id;
                    const cColors = ["#ef4444", "#f97316", "#10b981", "#00d2ff"];
                    return cColors[cid % cColors.length];
                }} else if (colorBy === "RMSE") {{
                    const val = stn.rmse;
                    if (val > 18) return "#ef4444";
                    if (val > 15) return "#f97316";
                    if (val > 12) return "#00d2ff";
                    return "#10b981";
                }} else {{
                    const val = stn.obs_current || stn.mean_NO2;
                    if (val > 45) return "#ef4444";
                    if (val > 35) return "#f97316";
                    if (val > 25) return "#00d2ff";
                    return "#10b981";
                }}
            }}

            function getRadius(stn) {{
                if (stn.risk_tier === "Critical Risk") return 11;
                if (stn.risk_tier === "High Risk") return 9;
                return 7;
            }}

            stations.forEach(stn => {{
                const color = getColor(stn);
                const radius = getRadius(stn);

                const circle = L.circleMarker([stn.lat, stn.lon], {{
                    radius: radius,
                    fillColor: color,
                    color: stn.risk_tier === "Critical Risk" ? "#ff4d4d" : "#ffffff",
                    weight: stn.risk_tier === "Critical Risk" ? 2.5 : 1.2,
                    opacity: 1.0,
                    fillOpacity: 0.85
                }}).addTo(map);

                let badgeClass = "badge-low";
                if (stn.risk_tier === "Critical Risk") badgeClass = "badge-critical";
                else if (stn.risk_tier === "High Risk") badgeClass = "badge-high";
                else if (stn.risk_tier === "Moderate Risk") badgeClass = "badge-moderate";

                let surgeAlert = "";
                if (stn.rapid_increase) {{
                    surgeAlert = `<div style="color: #f97316; font-size: 11px; font-weight: 700; margin-top: 4px;">⚡ Rapid Pollution Surge: +${{stn.delta_6h.toFixed(1)}} µg/m³</div>`;
                }}

                const popupHtml = `
                    <div class="popup-title">#${{stn.id}} ${{stn.name}}</div>
                    <div style="margin-bottom: 6px;">
                        <span class="risk-badge ${{badgeClass}}">${{stn.risk_tier}}</span>
                    </div>
                    <div class="popup-row"><span>Current Observed (t):</span><span class="popup-val">${{stn.obs_current ? stn.obs_current.toFixed(1) + ' µg/m³' : 'N/A'}}</span></div>
                    <div class="popup-row"><span>1h Forecast (Ensemble):</span><span class="popup-val">${{stn.pred_h1 ? stn.pred_h1.toFixed(1) + ' µg/m³' : 'N/A'}}</span></div>
                    <div class="popup-row"><span>6h Forecast (XGBoost):</span><span class="popup-val" style="color:#00d2ff">${{stn.pred_h6 ? stn.pred_h6.toFixed(1) + ' µg/m³' : 'N/A'}}</span></div>
                    <div class="popup-row"><span>24h Forecast (Extra Trees):</span><span class="popup-val">${{stn.pred_h24 ? stn.pred_h24.toFixed(1) + ' µg/m³' : 'N/A'}}</span></div>
                    <div class="popup-row"><span>6h Hotspot Probability:</span><span class="popup-val" style="color:${{stn.prob_h6 > 0.25 ? '#ef4444' : '#10b981'}}">${{(stn.prob_h6 * 100).toFixed(1)}}%</span></div>
                    <div class="popup-row"><span>Station Archetype:</span><span class="popup-val">${{stn.cluster_label}}</span></div>
                    ${{surgeAlert}}
                `;

                circle.bindPopup(popupHtml);
                circle.bindTooltip(`<b>${{stn.name}}</b>: ${{stn.obs_current ? stn.obs_current.toFixed(1) + ' µg/m³' : ''}} [${{stn.risk_tier}}]`, {{ direction: 'top', className: 'map-tooltip' }});
            }});

            // Build dynamic legend
            const leg = document.getElementById("legend");
            if (colorBy === "risk_tier") {{
                leg.innerHTML = `
                    <div style="font-weight:700; margin-bottom:6px; color:#f8fafc;">Early-Warning Risk Tier</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#ef4444"></div> Critical Risk (NO₂ ≥ 80 / P ≥ 50%)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#f97316"></div> High Risk (NO₂ ≥ 60 / P ≥ 25%)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#00d2ff"></div> Moderate Risk (NO₂ ≥ 40 / P ≥ 12%)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#10b981"></div> Low Risk (< 40 µg/m³)</div>
                `;
            }} else if (colorBy === "prob_h6") {{
                leg.innerHTML = `
                    <div style="font-weight:700; margin-bottom:6px; color:#f8fafc;">6h Hotspot Probability</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#ef4444"></div> ≥ 50% (Hazardous Imminent)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#f97316"></div> 25% – 50% (Elevated Threat)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#00d2ff"></div> 12% – 25% (Guarded)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#10b981"></div> < 12% (Nominal)</div>
                `;
            }} else {{
                leg.innerHTML = `
                    <div style="font-weight:700; margin-bottom:6px; color:#f8fafc;">NO₂ Concentration</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#ef4444"></div> ≥ 80 µg/m³ (Hotspot Exceedance)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#f97316"></div> 60 – 80 µg/m³ (Heavy)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#00d2ff"></div> 40 – 60 µg/m³ (Moderate)</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#10b981"></div> < 40 µg/m³ (Low/Clean)</div>
                `;
            }}
        </script>
    </body>
    </html>
    """

    components.html(html_content, height=height + 20)
