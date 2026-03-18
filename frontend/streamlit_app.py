import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import cv2
import tempfile
import numpy as np
import plotly.graph_objects as go
import random
from collections import deque
from app.pipeline_realtime import RealtimeDetector, THRESHOLD, SEQ_LEN, yolo
from app.live_streams import LIVE_STREAMS
from app.stream_utils import open_stream

st.set_page_config(
    page_title="Stampede Detection",
    layout="wide",
    page_icon="🚨",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0d0d0f; color: #e8e6e0; }
  [data-testid="stSidebar"]          { background: #141416; border-right: 1px solid #2a2a2e; }
  .alert-banner {
    background: #3d0000; border: 1px solid #ff2222;
    border-radius: 6px; padding: 10px 16px;
    color: #ff6666; font-weight: 600; font-size: 15px;
    margin-bottom: 8px;
  }
  .safe-banner {
    background: #003d00; border: 1px solid #22ff22;
    border-radius: 6px; padding: 10px 16px;
    color: #66ff66; font-weight: 600;
    margin-bottom: 8px;
  }
  .stream-card {
    background: #1a1a1e; border: 1px solid #2a2a2e;
    border-radius: 8px; padding: 12px 16px; margin-bottom: 8px;
  }
</style>
""", unsafe_allow_html=True)

# ── Session state ──
for key, val in {
    "paused": False,
    "restart_triggered": False,
    "seek_value": 0,
    "stream_index": 0,
    "stream_cap": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Sidebar ──
with st.sidebar:
    st.markdown("## Settings")
    st.markdown("### Zone grid")
    n_cols = st.slider("Columns", 3, 8, 5)
    n_rows = st.slider("Rows", 2, 6, 4)
    st.caption(f"Total zones: {n_cols * n_rows}")
    st.markdown("---")
    skip_frames = st.slider("Process every N frames", 1, 5, 2)
    st.markdown("---")
    st.markdown("### Legend")
    st.markdown("🟢 Safe &nbsp; 🟠 Warning &nbsp; 🔴 Danger")
    st.markdown(f"Threshold: `{THRESHOLD:.3f}`")
    st.markdown("---")
    st.markdown("### Arrows")
    st.markdown("🔴 Red = compression direction")
    st.markdown("🟡 Yellow = relief / escape route")

st.markdown("# Crowd Stampede Detection")

tab_upload, tab_live = st.tabs(["📁 Upload Video", "🌍 Live CCTV Feed"])


# ════════════════════════════════════════════
# SHARED DASHBOARD HELPER
# ════════════════════════════════════════════
def render_dashboard(col_dash, n_cols, n_rows):
    with col_dash:
        st.markdown("### Zone map")
        st.caption("Mirrors video grid")
        progress_ph = st.progress(0)
        frame_ph    = st.empty()
        zone_ph     = []
        for row in range(n_rows):
            cols = st.columns(n_cols)
            for col in range(n_cols):
                with cols[col]:
                    zone_ph.append(st.empty())
        st.markdown("---")
        st.markdown("### Risk timeline")
        chart_ph = st.empty()
        st.markdown("---")
        st.markdown("### Alert log")
        log_ph = st.empty()
    return progress_ph, frame_ph, zone_ph, chart_ph, log_ph


def update_zone_map(zone_ph, zone_risks, alerts, n_cols, n_rows):
    for zone_id, ph in enumerate(zone_ph):
        risk    = zone_risks.get(zone_id, 0.0)
        col_idx = zone_id % n_cols
        row_idx = zone_id // n_cols
        rel_x   = int(col_idx / n_cols * 100)
        rel_y   = int(row_idx / n_rows * 100)
        emoji   = "🔴" if zone_id in alerts else ("🟠" if risk > THRESHOLD * 0.7 else "🟢")
        border  = "#ff2222" if zone_id in alerts else ("#ff8800" if risk > THRESHOLD * 0.7 else "#2a2a2e")
        ph.markdown(
            f"<div style='text-align:center;font-size:11px;background:#1a1a1e;"
            f"border-radius:4px;padding:3px 2px;border:1px solid {border}'>"
            f"{emoji}<br><b style='font-size:12px'>{risk:.2f}</b><br>"
            f"<span style='color:#666;font-size:9px'>({rel_x}%,{rel_y}%)</span></div>",
            unsafe_allow_html=True
        )


def update_chart(chart_ph, risk_hist):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=list(risk_hist), mode="lines",
        line=dict(color="#6366f1", width=2),
        fill="tozeroy", fillcolor="rgba(99,102,241,0.08)"
    ))
    fig.add_hline(y=THRESHOLD, line_dash="dash", line_color="#ef4444",
                  annotation_text="Threshold", annotation_font_color="#ef4444")
    fig.update_layout(
        height=160, margin=dict(l=0, r=0, t=4, b=0),
        yaxis_range=[0, 1],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e8e6e0", showlegend=False,
        yaxis=dict(gridcolor="#2a2a2e", tickfont=dict(size=9)),
        xaxis=dict(gridcolor="#2a2a2e", tickfont=dict(size=9))
    )
    chart_ph.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════
# TAB 1 — UPLOAD VIDEO
# ════════════════════════════════════════════
with tab_upload:
    uploaded = st.file_uploader("Upload surveillance video", type=["mp4", "avi", "mov"])

    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = cap.get(cv2.CAP_PROP_FPS) or 25
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        st.info(f"Video: {vid_w}x{vid_h} | {total_frames} frames | {fps:.0f} fps | {n_cols}x{n_rows} = {n_cols*n_rows} zones")

        c1, c2, c3, c4 = st.columns([1, 1, 1, 4])
        with c1: run     = st.button("▶ Play",     key="up_play")
        with c2: pause   = st.button("⏸ Pause",    key="up_pause")
        with c3: restart = st.button("↩ Restart",  key="up_restart")
        with c4:
            seek = st.slider("Seek", 0, max(total_frames-1, 1),
                             st.session_state.seek_value, step=10,
                             label_visibility="collapsed", key="up_seek")
            st.session_state.seek_value = seek

        if pause:   st.session_state.paused = True
        if run:     st.session_state.paused = False
        if restart:
            st.session_state.paused = False
            st.session_state.restart_triggered = True
            st.session_state.seek_value = 0
            st.rerun()

        col_vid, col_dash = st.columns([3, 1])
        with col_vid:
            st.markdown("### Live feed")
            video_ph = st.empty()
            alert_ph = st.empty()

        progress_ph, frame_ph, zone_ph, chart_ph, log_ph = render_dashboard(col_dash, n_cols, n_rows)

        MAX_W       = 960
        cap         = cv2.VideoCapture(tfile.name)
        detector    = RealtimeDetector(n_cols=n_cols, n_rows=n_rows)
        risk_hist   = deque(maxlen=300)
        alert_count = 0
        alert_log   = []
        frame_idx   = 0

        if st.session_state.restart_triggered:
            st.session_state.restart_triggered = False
            effective_seek = 0
        else:
            effective_seek = st.session_state.seek_value

        if effective_seek > 0:
            detector.reset_buffers()
            start_frame = max(0, effective_seek - SEQ_LEN * skip_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_idx = start_frame
            with st.spinner(f"Buffering {SEQ_LEN} frames..."):
                prefill = 0
                while prefill < SEQ_LEN and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    fh, fw = frame.shape[:2]
                    if fw > MAX_W:
                        frame = cv2.resize(frame, (MAX_W, int(fh * MAX_W / fw)))
                    detector.process_frame(frame)
                    frame_idx += 1
                    prefill   += 1
        else:
            detector.reset_buffers()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_idx = 0

        while cap.isOpened():
            if st.session_state.paused:
                alert_ph.warning("Paused — press Play to resume.")
                break
            ret, frame = cap.read()
            if not ret: break
            frame_idx += 1
            if frame_idx % skip_frames != 0: continue
            st.session_state.seek_value = frame_idx
            fh, fw = frame.shape[:2]
            if fw > MAX_W:
                frame = cv2.resize(frame, (MAX_W, int(fh * MAX_W / fw)))
            annotated, zone_risks, alerts = detector.process_frame(frame)
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            video_ph.image(rgb, channels="RGB", use_container_width=True)
            if alerts:
                alert_count += 1
                alert_log.append(f"Frame {frame_idx} — Zones {alerts}")
                alert_ph.markdown(
                    f'<div class="alert-banner">STAMPEDE RISK &mdash; Zone(s): {alerts} | Frame {frame_idx}</div>',
                    unsafe_allow_html=True)
            else:
                alert_ph.markdown('<div class="safe-banner">All zones normal</div>', unsafe_allow_html=True)
            progress_ph.progress(min(frame_idx / total_frames, 1.0))
            frame_ph.markdown(f"Frame `{frame_idx}/{total_frames}` &nbsp;|&nbsp; Alerts: `{alert_count}`")
            update_zone_map(zone_ph, zone_risks, alerts, n_cols, n_rows)
            risk_hist.append(max(zone_risks.values()) if zone_risks else 0.0)
            if frame_idx % 10 == 0 and len(risk_hist) > 1:
                update_chart(chart_ph, risk_hist)
            if alert_log:
                log_ph.markdown(
                    "<br>".join(f"<span style='color:#ff6666;font-size:11px'>&#9888; {e}</span>"
                                for e in alert_log[-8:]),
                    unsafe_allow_html=True)

        cap.release()
        os.remove(tfile.name)
        if not st.session_state.paused:
            st.success(f"Done — {alert_count} alerts across {frame_idx} frames")


# ════════════════════════════════════════════
# TAB 2 — LIVE CCTV FEED
# ════════════════════════════════════════════
with tab_live:
    st.markdown("### Live CCTV feeds from around the world")
    st.caption("Direct MJPEG streams — no login required. Detection runs in real time.")

    current = LIVE_STREAMS[st.session_state.stream_index]

    # Stream info + controls
    col_info, col_r, col_n = st.columns([4, 1, 1])
    with col_info:
        st.markdown(
            f'<div class="stream-card">'
            f'<b style="font-size:15px">📍 {current["name"]}</b><br>'
            f'<span style="color:#666;font-size:12px">{current["location"]}</span>'
            f'</div>',
            unsafe_allow_html=True
        )
    with col_r:
        if st.button("🔀 Random", key="live_random"):
            st.session_state.stream_index = random.randint(0, len(LIVE_STREAMS) - 1)
            st.rerun()
    with col_n:
        if st.button("⏭ Next", key="live_next"):
            st.session_state.stream_index = (st.session_state.stream_index + 1) % len(LIVE_STREAMS)
            st.rerun()

    # Stream picker pills
    st.markdown("**Pick a stream:**")
    pill_cols = st.columns(len(LIVE_STREAMS))
    for i, s in enumerate(LIVE_STREAMS):
        with pill_cols[i]:
            label = ("▶ " if i == st.session_state.stream_index else "") + s["name"].split(" ")[0]
            if st.button(label, key=f"pill_{i}",
                         type="primary" if i == st.session_state.stream_index else "secondary"):
                st.session_state.stream_index = i
                st.rerun()

    st.markdown("---")

    # Open stream
    with st.spinner(f"Connecting to {current['name']}..."):
        cap, resolved_url = open_stream(current)

    if cap is None:
        st.error(f"Could not connect to **{current['name']}**. Stream may be offline. Try another.")
        st.info("Click **Next** or **Random** to try a different stream.")
    else:
        st.success(f"Connected to {current['name']} — {current['location']}")

        col_live, col_live_dash = st.columns([3, 1])
        with col_live:
            st.markdown("### Live detection")
            live_video_ph = st.empty()
            live_alert_ph = st.empty()

        progress_ph, frame_ph, zone_ph, chart_ph, log_ph = render_dashboard(col_live_dash, n_cols, n_rows)

        stop_live = st.button("⏹ Stop feed", key="stop_live")

        detector    = RealtimeDetector(n_cols=n_cols, n_rows=n_rows)
        risk_hist   = deque(maxlen=300)
        alert_count = 0
        alert_log   = []
        live_frame  = 0
        MAX_W       = 960
        fail_count  = 0
        MAX_FAILS   = 10

        while cap.isOpened():
            if stop_live:
                live_alert_ph.info("Feed stopped.")
                break

            ret, frame = cap.read()
            if not ret:
                fail_count += 1
                if fail_count >= MAX_FAILS:
                    live_alert_ph.warning("Stream lost — try another camera.")
                    break
                continue

            fail_count  = 0
            live_frame += 1
            if live_frame % skip_frames != 0:
                continue

            fh, fw = frame.shape[:2]
            if fw > MAX_W:
                frame = cv2.resize(frame, (MAX_W, int(fh * MAX_W / fw)))

            annotated, zone_risks, alerts = detector.process_frame(frame)
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            live_video_ph.image(rgb, channels="RGB", use_container_width=True)

            if alerts:
                alert_count += 1
                alert_log.append(f"Frame {live_frame} — Zones {alerts}")
                live_alert_ph.markdown(
                    f'<div class="alert-banner">STAMPEDE RISK &mdash; Zone(s): {alerts}</div>',
                    unsafe_allow_html=True)
            else:
                live_alert_ph.markdown('<div class="safe-banner">All zones normal</div>', unsafe_allow_html=True)

            frame_ph.markdown(
                f"Frame `{live_frame}` &nbsp;|&nbsp; "
                f"📍 {current['name']} &nbsp;|&nbsp; Alerts: `{alert_count}`"
            )

            update_zone_map(zone_ph, zone_risks, alerts, n_cols, n_rows)
            risk_hist.append(max(zone_risks.values()) if zone_risks else 0.0)
            if live_frame % 10 == 0 and len(risk_hist) > 1:
                update_chart(chart_ph, risk_hist)

            if alert_log:
                log_ph.markdown(
                    "<br>".join(f"<span style='color:#ff6666;font-size:11px'>&#9888; {e}</span>"
                                for e in alert_log[-8:]),
                    unsafe_allow_html=True)

        cap.release()