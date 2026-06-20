import streamlit as st
import pandas as pd
import sys
from pathlib import Path
from datetime import datetime

# =============================================================================
# display.py
# HVAC Fault Diagnostic UI
# Reads AI diagnostic report .txt files from S3_Staging/LLM_output/
#
# Usage:
#   streamlit run app.py -- --mode bms
#   streamlit run app.py -- --mode forecast
#
# Report filename format (from main.py):
#   {unit_name}_{event_id}_{data_type}_diagnostic_report.txt
#   e.g. O25_EVT-106_bms_diagnostic_report.txt
#
# Each report txt has three sections:
#   DETECTION
#   DIAGNOSIS
#   RECOMMENDED ACTION
# =============================================================================

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HVAC Fault Diagnostic System",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .stApp { background-color: #faf8f4; color: #2c2c2c; }

    .metric-card { border-radius: 8px; padding: 20px 24px; text-align: center; }
    .metric-card-total    { background: #4a4540; }
    .metric-card-critical { background: #c0392b; }
    .metric-card-warning  { background: #c87700; }
    .metric-label {
        font-size: 24px; font-weight: 600; letter-spacing: 0.04em;
        font-family: 'IBM Plex Mono', monospace;
        color: rgba(255,255,255,0.85); margin-bottom: 6px;
    }
    .metric-value {
        font-size: 36px; font-weight: 600;
        font-family: 'IBM Plex Mono', monospace;
        line-height: 1; color: #ffffff;
    }

    .event-card {
        background: #ffffff; border-left: 4px solid; border-radius: 6px;
        padding: 16px 20px; margin-bottom: 10px;
        border-top: 1px solid #e8e2d9;
        border-right: 1px solid #e8e2d9;
        border-bottom: 1px solid #e8e2d9;
    }
    .event-card.critical { border-left-color: #c0392b; }
    .event-card.warning  { border-left-color: #c87700; }
    .event-card.normal   { border-left-color: #2e7d52; }

    .event-header {
        display: flex; justify-content: space-between;
        align-items: center; margin-bottom: 8px;
    }
    .event-id {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 13px; font-weight: 600; color: #2c2c2c;
    }
    .severity-badge {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10px; font-weight: 600;
        letter-spacing: 0.08em; padding: 3px 10px; border-radius: 3px;
    }
    .badge-critical { background: #fdecea; color: #c0392b; }
    .badge-warning  { background: #fef3e2; color: #c87700; }
    .badge-normal   { background: #e8f5ee; color: #2e7d52; }

    .event-meta { font-size: 12px; color: #8a8278; margin-bottom: 6px; }

    .section-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px; letter-spacing: 0.1em; color: #8a8278;
        margin-bottom: 16px; padding-bottom: 8px;
        border-bottom: 1px solid #e8e2d9;
    }
    .detail-label {
        font-size: 11px; letter-spacing: 0.08em; color: #8a8278;
        font-family: 'IBM Plex Mono', monospace;
    }
    .detail-value { font-size: 15px; color: #2c2c2c; font-weight: 400; margin-top: 2px; }

    .report-section {
        background: #ffffff; border: 1px solid #e8e2d9;
        border-radius: 6px; padding: 20px 24px; margin-bottom: 16px;
    }
    .report-section-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px; font-weight: 600; letter-spacing: 0.12em;
        color: #8a8278; margin-bottom: 12px;
        text-transform: uppercase;
    }
    .report-section-body {
        font-size: 14px; color: #2c2c2c; line-height: 1.7;
        font-family: 'IBM Plex Sans', sans-serif; white-space: pre-wrap;
    }
    .disclaimer-box {
        background: #f7f4ef; border-left: 3px solid #d4cfc8;
        border-radius: 4px; padding: 12px 16px; margin-top: 20px;
        font-size: 12px; color: #8a8278;
        font-family: 'IBM Plex Sans', sans-serif;
    }
    .mode-badge {
        display: inline-block;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px; font-weight: 600; letter-spacing: 0.08em;
        padding: 4px 12px; border-radius: 3px; margin-left: 12px;
    }
    .mode-bms      { background: #e8f0fe; color: #1a56db; }
    .mode-forecast { background: #e8f5ee; color: #2e7d52; }

    div[data-testid="stButton"] button {
        background: #4a4540; color: #ffffff; border: none;
        border-radius: 4px; font-family: 'IBM Plex Mono', monospace;
        font-size: 12px; font-weight: 600; letter-spacing: 0.06em;
        padding: 8px 20px; cursor: pointer;
    }
    div[data-testid="stButton"] button:hover { background: #6b6560; }

    .back-btn div[data-testid="stButton"] button {
        background: transparent; color: #8a8278; border: 1px solid #e8e2d9;
    }
    .back-btn div[data-testid="stButton"] button:hover {
        background: #f2ede6; color: #4a4540;
    }
</style>
""", unsafe_allow_html=True)


# ─── Mode from CLI ─────────────────────────────────────────────────────────────
def get_mode():
    """Reads --mode bms or --mode forecast from command line args."""
    args = sys.argv[1:]
    if "--mode" in args:
        idx = args.index("--mode")
        if idx + 1 < len(args):
            m = args[idx + 1].lower()
            if m in ("bms", "forecast"):
                return m
    return "bms"  # default


MODE = "bms"
LLM_OUTPUT_DIR = Path("S3_Staging/Demo_output")


# ─── Report Parser ─────────────────────────────────────────────────────────────
SECTION_KEYS = ["DETECTION", "DIAGNOSIS", "RECOMMENDED ACTION"]
DISCLAIMER_MARKER = "This report is for diagnostic support only."


def parse_report(txt: str) -> dict:
    """
    Splits a diagnostic report txt into its three sections and disclaimer.
    Returns dict with keys: DETECTION, DIAGNOSIS, RECOMMENDED ACTION, disclaimer.
    """
    sections = {k: "" for k in SECTION_KEYS}
    disclaimer = ""

    current_section = None
    buffer = []

    for line in txt.splitlines():
        stripped = line.strip()

        # Detect disclaimer
        if DISCLAIMER_MARKER in stripped:
            disclaimer = stripped
            continue

        # Detect section header — handle both "DETECTION" and "## DETECTION"
        clean = stripped.lstrip("#").strip()
        if clean in SECTION_KEYS:
            stripped = clean
        if stripped in SECTION_KEYS: 
            # Save previous buffer
            if current_section:
                sections[current_section] = "\n".join(buffer).strip()
            current_section = stripped
            buffer = []
            continue

        if current_section:
            buffer.append(line)

    # Save last section
    if current_section and buffer:
        sections[current_section] = "\n".join(buffer).strip()

    sections["disclaimer"] = disclaimer
    return sections


# ─── Data Loader ───────────────────────────────────────────────────────────────
def parse_filename(path: Path) -> dict | None:
    """
    Parses report filename: {unit_name}_{event_id}_{data_type}_diagnostic_report.txt
    Returns dict with rtu_id, event_id, data_type or None if not matching.
    """
    stem = path.stem  # e.g. O25_EVT-106_bms_diagnostic_report
    if not stem.endswith("_diagnostic_report"):
        return None
    stem = stem.replace("_diagnostic_report", "")
    # stem is now: O25_EVT-106_bms
    # Split from right: last part = data_type, second = event_id, first = rtu_id
    parts = stem.split("_")
    if len(parts) < 3:
        return None
    data_type = parts[-1]
    event_id  = parts[-2]
    rtu_id    = "_".join(parts[:-2])
    return {"rtu_id": rtu_id, "event_id": event_id, "data_type": data_type}


def load_all_reports(mode: str) -> pd.DataFrame:
    """
    Scans LLM_output/ for all *_{mode}_diagnostic_report.txt files.
    Returns a DataFrame with one row per report.
    """
    if not LLM_OUTPUT_DIR.exists():
        return pd.DataFrame()

    records = []
    for txt_path in sorted(LLM_OUTPUT_DIR.glob(f"*_{mode}_diagnostic_report.txt")):
        meta = parse_filename(txt_path)
        if meta is None:
            continue
        txt = txt_path.read_text(encoding="utf-8")
        sections = parse_report(txt)
        records.append({
            "rtu_id":    meta["rtu_id"],
            "event_id":  meta["event_id"],
            "data_type": meta["data_type"],
            "file_path": str(txt_path),
            "detection":           sections["DETECTION"],
            "diagnosis":           sections["DIAGNOSIS"],
            "recommended_action":  sections["RECOMMENDED ACTION"],
            "disclaimer":          sections["disclaimer"],
            "raw_txt":             txt,
        })

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records)


# ─── Helpers ───────────────────────────────────────────────────────────────────
def badge(severity: str) -> str:
    cls = severity.lower()
    return f'<span class="severity-badge badge-{cls}">{severity.upper()}</span>'


def infer_severity(detection_text: str) -> str:
    """Infers severity from detection section text."""
    t = detection_text.lower()
    if "critical" in t or "severe" in t:
        return "Critical"
    if any(k in t for k in ["warning", "anomaly", "suspected", "possible",
                             "above", "elevated", "exceeded", "flagged"]):
        return "Warning"
    return "Normal"


# ─── Session State ─────────────────────────────────────────────────────────────
if "view" not in st.session_state:
    st.session_state.view = "dashboard"
if "selected_key" not in st.session_state:
    st.session_state.selected_key = None
if "rtu_filter" not in st.session_state:
    st.session_state.rtu_filter = "All"

# ─── Load Data ─────────────────────────────────────────────────────────────────
df = load_all_reports(MODE)

# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD VIEW
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.view == "dashboard":

    # Header
    mode_label = "Fault Detection"
    mode_cls   = "mode-bms" if MODE == "bms" else "mode-forecast"
    st.markdown(
        f"<h2 style='margin-bottom:4px'>HVAC Fault Diagnostic System"
        f"<span class='mode-badge {mode_cls}'>{mode_label}</span></h2>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='color:#8a8278;font-size:13px;margin-top:0'>Amazon Fulfillment Center · Murfreesboro, TN</p>",
        unsafe_allow_html=True
    )
    st.markdown("<div style='margin-bottom:24px'></div>", unsafe_allow_html=True)

    if df.empty:
        st.warning(
            f"No diagnostic reports found in `{LLM_OUTPUT_DIR}` for mode `{MODE}`. "
            "Run the pipeline first to generate reports."
        )
        st.stop()

    # Infer severity for each row
    df["severity"] = df["detection"].apply(infer_severity)

    # ── Metrics ────────────────────────────────────────────────────────────────
    n_total    = len(df)
    n_critical = len(df[df["severity"] == "Critical"])
    n_warning  = len(df[df["severity"] == "Warning"])

    c1, c2, c3, _ = st.columns([1, 1, 1, 3])
    with c1:
        st.markdown(f"""
        <div class="metric-card metric-card-total">
            <div class="metric-label">TOTAL EVENTS</div>
            <div class="metric-value">{n_total}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card metric-card-critical">
            <div class="metric-label">CRITICAL</div>
            <div class="metric-value">{n_critical}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card metric-card-warning">
            <div class="metric-label">WARNING</div>
            <div class="metric-value">{n_warning}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:28px'></div>", unsafe_allow_html=True)

    # ── RTU Filter ─────────────────────────────────────────────────────────────
    rtu_options = ["All"] + sorted(df["rtu_id"].unique().tolist())
    col_filter, _ = st.columns([2, 5])
    with col_filter:
        st.session_state.rtu_filter = st.selectbox(
            "Filter by RTU", rtu_options,
            index=rtu_options.index(st.session_state.rtu_filter)
            if st.session_state.rtu_filter in rtu_options else 0
        )

    st.markdown("<div style='margin-bottom:16px'></div>", unsafe_allow_html=True)

    # ── Filter & Sort ──────────────────────────────────────────────────────────
    display_df = df.copy()
    if st.session_state.rtu_filter != "All":
        display_df = display_df[display_df["rtu_id"] == st.session_state.rtu_filter]

    severity_order = {"Critical": 0, "Warning": 1, "Normal": 2}
    display_df["_sev_order"] = display_df["severity"].map(severity_order)
    display_df = display_df.sort_values("_sev_order").drop(columns=["_sev_order"])

    # ── Event Cards ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">FAULT EVENTS</div>', unsafe_allow_html=True)

    for _, row in display_df.iterrows():
        sev = row["severity"]
        cls = sev.lower()
        key = f"{row['rtu_id']}_{row['event_id']}"

        # Show first line of detection as preview
        detection_preview = row["detection"].split("\n")[0][:120] if row["detection"] else ""

        col_card, col_btn = st.columns([5, 1])
        with col_card:
            st.markdown(f"""
            <div class="event-card {cls}" style="padding:20px 24px">
                <div class="event-header">
                    <span class="event-id" style="font-size:15px">
                        {row['event_id']} &nbsp;·&nbsp; {row['rtu_id']}
                    </span>
                    {badge(sev)}
                </div>
                <div class="event-meta" style="font-size:13px;margin-top:6px">
                    {detection_preview}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_btn:
            st.markdown("<div style='margin-top:22px'></div>", unsafe_allow_html=True)
            if st.button("View details", key=f"btn_{key}"):
                st.session_state.selected_key = key
                st.session_state.view = "detail"
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  DETAIL VIEW
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.view == "detail":

    key = st.session_state.selected_key
    if df.empty or key is None:
        st.session_state.view = "dashboard"
        st.rerun()

    # Find the row
    rtu_id, event_id = key.split("_", 1)
    matches = df[(df["rtu_id"] == rtu_id) & (df["event_id"] == event_id)]
    if matches.empty:
        st.session_state.view = "dashboard"
        st.rerun()

    row = matches.iloc[0]
    sev = infer_severity(row["detection"])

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
        st.markdown(f"## {row['event_id']} — {row['rtu_id']}", unsafe_allow_html=True)
    with col_badge:
        st.markdown(
            f"<div style='margin-top:12px;text-align:right'>{badge(sev)}</div>",
            unsafe_allow_html=True
        )

    st.markdown("<div style='margin-bottom:28px'></div>", unsafe_allow_html=True)

    # ── Report Sections ────────────────────────────────────────────────────────
    for section_key, section_label in [
        ("detection",          "DETECTION"),
        ("diagnosis",          "DIAGNOSIS"),
        ("recommended_action", "RECOMMENDED ACTION"),
    ]:
        content = row[section_key]
        if content:
            st.markdown(f"""
            <div class="report-section">
                <div class="report-section-title">{section_label}</div>
                <div class="report-section-body">{content}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="report-section">
                <div class="report-section-title">{section_label}</div>
                <div style="color:#b0a89e;font-family:'IBM Plex Mono',monospace;font-size:12px">
                    No content found for this section.
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Disclaimer ─────────────────────────────────────────────────────────────
    if row["disclaimer"]:
        st.markdown(
            f'<div class="disclaimer-box">⚠️ &nbsp;{row["disclaimer"]}</div>',
            unsafe_allow_html=True
        )
