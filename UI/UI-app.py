import streamlit as st
import json
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HVAC Anomaly Diagnostic System",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .stApp {
        background-color: #faf8f4;
        color: #2c2c2c;
    }

    .metric-card {
        border-radius: 8px;
        padding: 20px 24px;
        text-align: center;
    }
    .metric-card-total    { background: #4a4540; }
    .metric-card-critical { background: #c0392b; }
    .metric-card-warning  { background: #c87700; }

    .metric-label {
        font-size: 24px;
        font-weight: 600;
        letter-spacing: 0.04em;
        font-family: 'IBM Plex Mono', monospace;
        color: rgba(255,255,255,0.85);
        margin-bottom: 6px;
    }

    .metric-value {
        font-size: 36px;
        font-weight: 600;
        font-family: 'IBM Plex Mono', monospace;
        line-height: 1;
        color: #ffffff;
    }

    .event-card {
        background: #ffffff;
        border-left: 4px solid;
        border-radius: 6px;
        padding: 16px 20px;
        margin-bottom: 10px;
        border-top: 1px solid #e8e2d9;
        border-right: 1px solid #e8e2d9;
        border-bottom: 1px solid #e8e2d9;
    }
    .event-card.critical { border-left-color: #c0392b; }
    .event-card.warning  { border-left-color: #c87700; }
    .event-card.normal   { border-left-color: #2e7d52; }

    .event-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }

    .event-id {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 13px;
        font-weight: 600;
        color: #2c2c2c;
    }

    .severity-badge {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.08em;
        padding: 3px 10px;
        border-radius: 3px;
    }
    .badge-critical { background: #fdecea; color: #c0392b; }
    .badge-warning  { background: #fef3e2; color: #c87700; }
    .badge-normal   { background: #e8f5ee; color: #2e7d52; }

    .event-meta {
        font-size: 12px;
        color: #8a8278;
        margin-bottom: 6px;
    }

    .driver-tag {
        display: inline-block;
        background: #f2ede6;
        color: #6b6560;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10px;
        padding: 2px 8px;
        border-radius: 3px;
        margin-right: 4px;
        margin-top: 4px;
    }

    .section-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.1em;
        color: #8a8278;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 1px solid #e8e2d9;
    }

    .detail-label {
        font-size: 11px;
        letter-spacing: 0.08em;
        color: #8a8278;
        font-family: 'IBM Plex Mono', monospace;
    }

    .detail-value {
        font-size: 15px;
        color: #2c2c2c;
        font-weight: 400;
        margin-top: 2px;
    }

    .ai-placeholder {
        background: #ffffff;
        border: 1px dashed #e8e2d9;
        border-radius: 6px;
        padding: 24px;
        color: #b0a89e;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        text-align: center;
    }

    div[data-testid="stButton"] button {
        background: #ffffff;
        color: #6b6560;
        border: 1px solid #e8e2d9;
        border-radius: 4px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 9px;
        letter-spacing: 0.06em;
        padding: 4px 10px;
        width: 100%;
    }

    div[data-testid="stButton"] button:hover {
        border-color: #b0a89e;
        color: #2c2c2c;
    }

    .back-btn button {
        background: transparent;
        border: 1px solid #e8e2d9;
        color: #8a8278;
        width: auto;
    }

    h1 {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 20px;
        font-weight: 600;
        color: #2c2c2c;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data(path: str):
    with open(path, "r") as f:
        raw = json.load(f)

    records = []
    for item in raw:
        tb   = item["temporal_boundaries"]
        sens = item["raw_sensor_vital_signs"]
        drivers = item["catboost_model_reasoning"]["top_prediction_drivers"]

        duration = tb["total_duration_hours"]
        n_increasing = sum(
            1 for d in drivers
            if d["impact_direction"] == "Increased fault probability"
        )

        # Severity logic: duration + number of fault-increasing drivers
        if duration > 8 and n_increasing >= 3:
            severity = "Critical"
        elif duration > 4 or n_increasing >= 2:
            severity = "Warning"
        else:
            severity = "Normal"

        records.append({
            "event_id":       item["event_id"],
            "rtu_id":         item["rtu_id"],
            "start_time":     tb["start_time"],
            "end_time":       tb["end_time"],
            "duration_hours": duration,
            "severity":       severity,
            "supply_air_temp_mean_F":  sens.get("supply_air_temp_mean_F"),
            "supply_air_temp_min_F":   sens.get("supply_air_temp_min_F"),
            "supply_air_temp_max_F":   sens.get("supply_air_temp_max_F"),
            "zone_temp_mean_F":        sens.get("zone_temp_mean_F"),
            "zone_temp_max_F":         sens.get("zone_temp_max_F"),
            "outside_air_temp_mean_F": sens.get("outside_air_temp_mean_F"),
            "outside_humidity_mean_pct": sens.get("outside_humidity_mean_pct"),
            "stage_1_active_pct":      sens.get("stage_1_active_pct"),
            "stage_2_active_pct":      sens.get("stage_2_active_pct"),
            "stage_pattern":           sens.get("stage_pattern", ""),
            "drivers":                 drivers,
        })

    df = pd.DataFrame(records)
    severity_order = {"Critical": 0, "Warning": 1, "Normal": 2}
    df["_sev_order"] = df["severity"].map(severity_order)
    df["start_dt"] = pd.to_datetime(df["start_time"])
    df = df.sort_values(["_sev_order", "start_dt"], ascending=[True, False])
    df = df.drop(columns=["_sev_order", "start_dt"])
    return df


# ─── Session State ─────────────────────────────────────────────────────────────
if "view" not in st.session_state:
    st.session_state.view = "dashboard"
if "selected_event" not in st.session_state:
    st.session_state.selected_event = None


# ─── Helper: Severity Badge HTML ───────────────────────────────────────────────
def badge(severity: str) -> str:
    cls = severity.lower()
    return f'<span class="severity-badge badge-{cls}">{severity}</span>'


def severity_color(severity: str) -> str:
    return {"Critical": "#ef4444", "Warning": "#f59e0b", "Normal": "#22c55e"}.get(severity, "#9ca3af")


# ─── Load Data ─────────────────────────────────────────────────────────────────
DATA_PATH = "O25_summary.json"

try:
    df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Data file not found: `{DATA_PATH}`. Make sure the JSON file is in the same folder as app.py.")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD VIEW
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.view == "dashboard":

    # Header
    st.markdown("# 🌡️ HVAC FAULT DIAGNOSTIC SYSTEM")
    st.markdown(
        f"<span style='font-family:IBM Plex Mono;font-size:12px;color:#4b5563;'>"
        f"RTU O25 &nbsp;·&nbsp; {len(df)} anomaly events detected</span>",
        unsafe_allow_html=True
    )
    st.markdown("<div style='margin-bottom:28px'></div>", unsafe_allow_html=True)

    # Summary metrics
    n_total    = len(df)
    n_critical = len(df[df["severity"] == "Critical"])
    n_warning  = len(df[df["severity"] == "Warning"])

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card metric-card-total">
            <div class="metric-label">Total events</div>
            <div class="metric-value">{n_total}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card metric-card-critical">
            <div class="metric-label">Critical</div>
            <div class="metric-value">{n_critical}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card metric-card-warning">
            <div class="metric-label">Warning</div>
            <div class="metric-value">{n_warning}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:32px'></div>", unsafe_allow_html=True)

    # ── Filter + Pagination controls ──────────────────────────────────────────
    st.markdown('<div class="section-title">Anomaly events — sorted by severity and recency</div>', unsafe_allow_html=True)

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 4])
    with ctrl1:
        filter_opt = st.selectbox(
            "Filter by severity",
            ["All", "Critical", "Warning"],
            label_visibility="collapsed"
        )
    with ctrl2:
        per_page = st.selectbox(
            "Events per page",
            [5, 10, 15],
            label_visibility="collapsed"
        )

    # Apply filter
    if filter_opt == "All":
        df_filtered = df
    else:
        df_filtered = df[df["severity"] == filter_opt]

    total_events = len(df_filtered)
    total_pages  = max(1, -(-total_events // per_page))  # ceiling division

    if "page" not in st.session_state:
        st.session_state.page = 0
    # Reset page when filter changes
    if "last_filter" not in st.session_state or st.session_state.last_filter != filter_opt:
        st.session_state.page = 0
        st.session_state.last_filter = filter_opt

    # Pagination controls
    pg_col1, pg_col2, pg_col3 = st.columns([1, 4, 1])
    with pg_col1:
        if st.button("←", disabled=(st.session_state.page == 0)):
            st.session_state.page -= 1
            st.rerun()
    with pg_col2:
        start_idx = st.session_state.page * per_page + 1
        end_idx   = min((st.session_state.page + 1) * per_page, total_events)
        st.markdown(
            f"<div style='text-align:center;font-family:IBM Plex Mono;font-size:12px;"
            f"color:#8a8278;padding-top:8px'>"
            f"Showing {start_idx}–{end_idx} of {total_events} events &nbsp;·&nbsp; "
            f"Page {st.session_state.page + 1} of {total_pages}</div>",
            unsafe_allow_html=True
        )
    with pg_col3:
        if st.button("→", disabled=(st.session_state.page >= total_pages - 1)):
            st.session_state.page += 1
            st.rerun()

    st.markdown("<div style='margin-bottom:8px'></div>", unsafe_allow_html=True)

    # Slice current page
    page_df = df_filtered.iloc[
        st.session_state.page * per_page : (st.session_state.page + 1) * per_page
    ]

    # ── Event cards ────────────────────────────────────────────────────────────
    for _, row in page_df.iterrows():
        sev   = row["severity"]
        cls   = sev.lower()

        increasing_drivers = [
            d["feature"].replace("_scaled", "").replace("_", " ")
            for d in row["drivers"]
            if d["impact_direction"] == "Increased fault probability"
        ]
        driver_tags = "".join(
            f'<span class="driver-tag" style="font-size:14px;padding:3px 10px">↑ {d}</span>' for d in increasing_drivers
        )

        start_fmt = datetime.fromisoformat(row["start_time"]).strftime("%b %d, %Y  %H:%M")

        col_card, col_btn = st.columns([5, 1])

        with col_card:
            st.markdown(f"""
            <div class="event-card {cls}" style="padding:20px 24px">
                <div class="event-header">
                    <span class="event-id" style="font-size:15px">{row['event_id']} &nbsp;·&nbsp; {row['rtu_id']}</span>
                    {badge(sev)}
                </div>
                <div class="event-meta" style="font-size:14px">
                    \U0001f550 {start_fmt} &nbsp;&nbsp; \u23f1 {row['duration_hours']}h duration
                </div>
                <div style="display:flex;align-items:flex-start;gap:16px;margin-top:10px">
                    <div style="flex:1">{driver_tags}</div>
                    <div style="flex:1;background:#f7f4ef;border-radius:4px;padding:8px 12px;
                                font-size:14px;color:#8a8278;font-family:'IBM Plex Sans',sans-serif;
                                border-left:3px solid #d4cfc8">
                        <span style="font-weight:600;color:#6b6560;font-size:14px">
                            Maintenance suggestion
                        </span><br>
                        Pending AI diagnostic output. Technician action items will appear here once the pipeline is connected.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_btn:
            st.markdown("<div style='margin-top:22px'></div>", unsafe_allow_html=True)
            if st.button("View details", key=f"btn_{row['event_id']}"):
                st.session_state.selected_event = row["event_id"]
                st.session_state.view = "detail"
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  DETAIL VIEW
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.view == "detail":

    event_id = st.session_state.selected_event
    row = df[df["event_id"] == event_id].iloc[0]
    sev = row["severity"]

    # Back button
    st.markdown('<div class="back-btn">', unsafe_allow_html=True)
    if st.button("← Back to Dashboard"):
        st.session_state.view = "dashboard"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:16px'></div>", unsafe_allow_html=True)

    # Header
    col_title, col_badge = st.columns([4, 1])
    with col_title:
        st.markdown(f"## {event_id} — {row['rtu_id']}", unsafe_allow_html=True)
    with col_badge:
        st.markdown(
            f"<div style='margin-top:12px;text-align:right'>{badge(sev)}</div>",
            unsafe_allow_html=True
        )

    st.markdown("<div style='margin-bottom:24px'></div>", unsafe_allow_html=True)

    # Metadata
    st.markdown('<div class="section-title">Event metadata</div>', unsafe_allow_html=True)

    start_fmt = datetime.fromisoformat(row["start_time"]).strftime("%b %d, %Y  %H:%M")
    end_fmt   = datetime.fromisoformat(row["end_time"]).strftime("%b %d, %Y  %H:%M")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="detail-label">Start Time</div><div class="detail-value">{start_fmt}</div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="detail-label">End Time</div><div class="detail-value">{end_fmt}</div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="detail-label">Duration</div><div class="detail-value">{row["duration_hours"]} hours</div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="detail-label">Severity</div><div class="detail-value" style="color:{severity_color(sev)}">{sev}</div>', unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:28px'></div>", unsafe_allow_html=True)

    # AI Diagnostic Summary
    st.markdown('<div class="section-title">AI diagnostic summary</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="ai-placeholder">
        ⚙️ &nbsp; AI diagnostic summary not yet available for this event.<br>
        <span style='font-size:11px;margin-top:6px;display:block'>
        This section will display Claude-generated diagnosis once the pipeline is connected.
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:28px'></div>", unsafe_allow_html=True)

    # Sensor Readings
    st.markdown('<div class="section-title">Key sensor readings</div>', unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(f"""
        <div class="metric-card" style="background:#ffffff;border:1px solid #e8e2d9">
            <div style="font-size:11px;letter-spacing:0.08em;font-family:'IBM Plex Mono',monospace;color:#4a4540;margin-bottom:6px">Supply air temp (mean)</div>
            <div style="font-size:24px;font-weight:600;font-family:'IBM Plex Mono',monospace;color:#2563a8">{row['supply_air_temp_mean_F']:.1f} °F</div>
            <div style="font-size:11px;color:#b0a89e;margin-top:6px;font-family:'IBM Plex Mono'">
            min {row['supply_air_temp_min_F']:.1f} · max {row['supply_air_temp_max_F']:.1f}
            </div>
        </div>""", unsafe_allow_html=True)
    with s2:
        st.markdown(f"""
        <div class="metric-card" style="background:#ffffff;border:1px solid #e8e2d9">
            <div style="font-size:11px;letter-spacing:0.08em;font-family:'IBM Plex Mono',monospace;color:#4a4540;margin-bottom:6px">Zone temp (mean)</div>
            <div style="font-size:24px;font-weight:600;font-family:'IBM Plex Mono',monospace;color:#6d3fb5">{row['zone_temp_mean_F']:.1f} °F</div>
            <div style="font-size:11px;color:#b0a89e;margin-top:6px;font-family:'IBM Plex Mono'">
            max {row['zone_temp_max_F']:.1f}
            </div>
        </div>""", unsafe_allow_html=True)
    with s3:
        st.markdown(f"""
        <div class="metric-card" style="background:#ffffff;border:1px solid #e8e2d9">
            <div style="font-size:11px;letter-spacing:0.08em;font-family:'IBM Plex Mono',monospace;color:#4a4540;margin-bottom:6px">Outdoor air temp (mean)</div>
            <div style="font-size:24px;font-weight:600;font-family:'IBM Plex Mono',monospace;color:#1a7a4a">{row['outside_air_temp_mean_F']:.1f} °F</div>
            <div style="font-size:11px;color:#b0a89e;margin-top:6px;font-family:'IBM Plex Mono'">
            humidity {row['outside_humidity_mean_pct']:.1f}%
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:28px'></div>", unsafe_allow_html=True)

    # Compressor Stage Chart
    st.markdown('<div class="section-title">Compressor stage activity</div>', unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Stage 1",
        x=["Stage 1"],
        y=[row["stage_1_active_pct"]],
        marker_color="#5b8dd9",
        width=0.3
    ))
    fig.add_trace(go.Bar(
        name="Stage 2",
        x=["Stage 2"],
        y=[row["stage_2_active_pct"] if row["stage_2_active_pct"] else 0],
        marker_color="#9b7fd4",
        width=0.3
    ))
    fig.update_layout(
        height=220,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#faf8f4",
        font=dict(family="IBM Plex Mono", color="#6b6560", size=11),
        yaxis=dict(range=[0, 110], ticksuffix="%", gridcolor="#e8e2d9", zeroline=False),
        xaxis=dict(showgrid=False),
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=True,
        legend=dict(bgcolor="#ffffff", font=dict(size=11))
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"<div style='font-size:12px;color:#8a8278;font-family:IBM Plex Mono;margin-top:-8px'>"
        f"{row['stage_pattern']}</div>",
        unsafe_allow_html=True
    )

    st.markdown("<div style='margin-bottom:28px'></div>", unsafe_allow_html=True)

    # ML Model Drivers (expandable)
    with st.expander("ML model fault drivers"):
        for d in row["drivers"]:
            fname     = d["feature"].replace("_scaled", "").replace("_", " ").title()
            direction = d["impact_direction"]
            weight    = d["relative_weight"]
            color     = "#c0392b" if "Increased" in direction else "#2e7d52"
            arrow     = "↑" if "Increased" in direction else "↓"
            st.markdown(
                f"<div style='font-family:IBM Plex Mono;font-size:12px;margin-bottom:8px;"
                f"color:{color}'>{arrow} {fname} &nbsp;"
                f"<span style='color:#b0a89e'>weight: {weight:.3f}</span></div>",
                unsafe_allow_html=True
            )