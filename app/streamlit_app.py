"""ADAS showcase demo app.

Runs entirely from demo_assets/ (see scripts/export_demo_assets.py), so
it deploys unchanged to a free Hugging Face Space: INT8 detection runs
live on CPU per frame - the edge-inference story, demonstrated in the
browser.

Local run:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from perception.fast_path.detector import OnnxDetector, draw_detections
from perception.fusion.depth_fusion import attach_depth, closest_hazard

BASE = Path("demo_assets")

st.set_page_config(page_title="ADAS perception + drift monitoring",
                   layout="wide")
st.title("ADAS perception with agent-based drift monitoring")
st.caption("nuScenes mini | YOLOv8n INT8 on CPU | lidar-camera fusion | "
           "PSI drift agents | LangGraph incident response")


@st.cache_resource
def load_detector():
    return OnnxDetector(str(BASE / "yolov8n_int8.onnx"))


@st.cache_data
def load_meta():
    return json.loads((BASE / "metadata.json").read_text(encoding="utf-8"))


def show_bgr(slot, canvas_bgr, max_w: int = 960) -> None:
    """Stream a BGR frame to the browser efficiently: cap width and send
    JPEG instead of PNG - the difference between ~50KB and ~2MB per frame
    on cloud deployments."""
    h, w = canvas_bgr.shape[:2]
    if w > max_w:
        canvas_bgr = cv2.resize(canvas_bgr, (max_w, int(h * max_w / w)))
    slot.image(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB),
               width="stretch", output_format="JPEG")


def render_drift_results(res: dict, scene_label: str) -> None:
    """Chart + verdict + incident report for a video drift run."""
    ddf = pd.DataFrame(res["rows"])
    fig = px.line(ddf, x="frame", y="embedding_psi", hover_data=["state"],
                  title="Drift score over your video")
    fig.add_hline(y=res["warn"], line_dash="dash",
                  annotation_text="WARN (self-calibrated)")
    fig.add_hline(y=res["drift"], line_dash="dot", annotation_text="DRIFT")
    st.plotly_chart(fig, width="stretch")

    fired = ddf[ddf["state"] != "OK"]
    if fired.empty:
        st.success("Agent verdict: input distribution stable across the "
                   "monitored segment.")
        return
    first = fired.iloc[0]
    st.warning(f"Agent verdict: {first['state']} from frame "
               f"{first['frame']} - recommended action: {first['action']}")
    try:
        from agents.incident_graph import build_incident_graph
        final = build_incident_graph().invoke({
            "agent_name": "user_video",
            "scene": scene_label,
            "scene_notes": "User-uploaded footage; VLM scene description "
                           "not yet integrated.",
            "reports": fired.to_dict("records"),
        })
        with st.expander("Incident report (LangGraph agent)"):
            st.json(final["incident_report"])
    except ImportError:
        st.caption("Install langgraph + langchain-groq for LLM incident "
                   "reports.")


if not BASE.exists():
    st.error("demo_assets/ not found - run "
             "`python scripts/export_demo_assets.py` first.")
    st.stop()

tab_percept, tab_monitor, tab_bench, tab_try = st.tabs(
    ["Perception", "Monitoring", "Benchmarks", "Try your own"])

# ------------------------------------------------------------ perception
with tab_percept:
    meta = load_meta()
    det = load_detector()

    names = [s["name"] for s in meta["scenes"]]
    col_a, col_b = st.columns([1, 2])
    with col_a:
        scene_name = st.selectbox("Scene", names)
        scene = next(s for s in meta["scenes"] if s["name"] == scene_name)
        st.caption(scene["description"])
        frame_i = st.slider("Frame", 0, len(scene["frames"]) - 1, 0)
        conf = st.slider("Confidence threshold", 0.2, 0.7, 0.35, 0.05)
        show_lidar = st.checkbox("Show lidar projection", value=False)

    stem = scene["frames"][frame_i]
    img = cv2.cvtColor(cv2.imread(str(BASE / "frames" / f"{stem}.jpg")),
                       cv2.COLOR_BGR2RGB)
    lidar = np.load(BASE / "frames" / f"{stem}_lidar.npy")

    det.conf = conf
    detections = attach_depth(det.detect(img), lidar)
    canvas = draw_detections(img, detections)
    if show_lidar:
        for u, v, z in lidar:
            c = (0, 120, 255) if z < 20 else (255, 160, 0)
            cv2.circle(canvas, (int(u), int(v)), 1, c, -1)

    with col_b:
        st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB),
                 width="stretch")
        hazard = closest_hazard(detections)
        if hazard:
            st.metric("Closest object",
                      f"{hazard.label} @ {hazard.depth_m:.1f} m")

# ------------------------------------------------------------ monitoring
with tab_monitor:
    csv_path = BASE / "drift_demo.csv"
    if not csv_path.exists():
        st.info("Run scripts/drift_demo.py and re-export assets.")
    else:
        df = pd.read_csv(csv_path).reset_index(names="frame")
        thr = {}
        tj = BASE / "drift_thresholds.json"
        if tj.exists():
            thr = json.loads(tj.read_text(encoding="utf-8"))

        fig = px.line(df, x="frame", y="embedding_psi", color="phase",
                      hover_data=["scene", "state"],
                      title="Embedding PSI over the demo stream "
                            "(day control, then night)")
        if thr:
            fig.add_hline(y=thr["warn"], line_dash="dash",
                          annotation_text="WARN (calibrated)")
            fig.add_hline(y=thr["drift"], line_dash="dot",
                          annotation_text="DRIFT")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Agent state changes")
        changes = df[df["state"].ne(df["state"].shift())]
        st.dataframe(changes[["frame", "scene", "phase", "embedding_psi",
                              "state", "action"]],
                     width="stretch", hide_index=True)

        st.subheader("Incident reports (LangGraph agent)")
        inc = BASE / "incidents.json"
        if inc.exists():
            for report in json.loads(inc.read_text(encoding="utf-8")):
                label = (f"{report['timestamp']} | {report['scene']} | "
                         f"cause={report['diagnosis']['cause']} | "
                         f"auto_applied={report['auto_applied']}")
                with st.expander(label):
                    st.json(report)
        else:
            st.info("No incidents.json - run scripts/incident_demo.py.")

# ------------------------------------------------------------ benchmarks
with tab_bench:
    md = BASE / "results.md"
    if md.exists():
        st.markdown(md.read_text(encoding="utf-8"))
    st.markdown(
        "**Notes** - INT8 is statically quantized, calibrated on 64 real "
        "nuScenes frames; the detection head is kept FP32 (quantizing it "
        "zeroes all detections - see README). The Perception tab runs "
        "this INT8 model live on this machine's CPU.")

# ------------------------------------------------------------ try your own
with tab_try:
    st.caption("Run the INT8 fast path on your own footage. No lidar here, "
               "so detection only - depth needs the calibrated sensor rig.")
    det = load_detector()
    det.conf = st.slider("Confidence", 0.2, 0.7, 0.35, 0.05, key="try_conf")

    mode = st.radio("Input source", ["Upload image / video", "Camera"],
                    horizontal=True)

    if mode == "Upload image / video":
        st.subheader("Upload image or video")
        up = st.file_uploader("jpg / png / mp4",
                              type=["jpg", "jpeg", "png", "mp4"])
        if up is not None:
            if up.type.startswith("image"):
                data = np.frombuffer(up.read(), np.uint8)
                img = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR),
                                   cv2.COLOR_BGR2RGB)
                dets = det.detect(img)
                st.image(cv2.cvtColor(draw_detections(img, dets),
                                      cv2.COLOR_BGR2RGB), width="stretch")
                st.caption(f"{len(dets)} ADAS-relevant detections")
            else:
                import tempfile
                tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tf.write(up.read())
                tf.close()
                probe = cv2.VideoCapture(tf.name)
                n = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
                vfps = probe.get(cv2.CAP_PROP_FPS) or 25.0
                probe.release()

                if n <= 0:
                    st.error("Could not read this video.")
                else:
                    vid_mode = st.radio(
                        "Video mode",
                        ["Scrub frames", "Play live with agent"],
                        horizontal=True, key=f"vm_{up.name}")

                    if vid_mode == "Scrub frames":
                        cap = cv2.VideoCapture(tf.name)
                        fi = st.slider("Video frame", 0, n - 1, 0)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                        ok, frame = cap.read()
                        cap.release()
                        if ok:
                            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            dets = det.detect(img)
                            st.image(
                                cv2.cvtColor(draw_detections(img, dets),
                                             cv2.COLOR_BGR2RGB),
                                width="stretch")
                            st.caption(f"Frame {fi}/{n - 1} - "
                                       f"{len(dets)} detections")

                        st.divider()
                        st.subheader("Agent drift analysis (batch)")
                        st.caption("Fits 'normal' on the first ~40% of "
                                   "your video, calibrates on the next "
                                   "~20%, monitors the rest.")
                        key = f"vdrift_{up.name}_{up.size}"
                        if st.button("Analyze drift over this video"):
                            try:
                                from agents.features import FrameEmbedder
                                from agents.video_drift import (
                                    VideoTooShort, analyze_video_drift)

                                @st.cache_resource
                                def load_embedder():
                                    return FrameEmbedder()

                                pbar = st.progress(0.0,
                                                   "Embedding frames...")
                                st.session_state[key] = analyze_video_drift(
                                    tf.name, load_embedder(),
                                    progress=lambda p: pbar.progress(p))
                                pbar.empty()
                            except VideoTooShort as e:
                                st.warning(f"Video too short: {e}")
                            except ImportError:
                                st.error("Drift analysis needs torch + "
                                         "torchvision installed.")
                        if key in st.session_state:
                            render_drift_results(st.session_state[key],
                                                 up.name)

                    else:  # ---------------- play live with agent
                        play = st.toggle(
                            "Play with live inference", value=False,
                            key=f"pl_{up.name}",
                            help="Plays the video with live detection "
                                 "while the drift agent learns, "
                                 "calibrates, then monitors.")
                        frame_slot = st.empty()
                        status_slot = st.empty()
                        alert_slot = st.empty()
                        done_key = f"vplay_{up.name}_{up.size}"

                        if not play:
                            status_slot.caption(
                                "Toggle play to run detection + drift "
                                "agent live over the video.")
                        else:
                            embedder = None
                            try:
                                from agents.drift_monitor import (
                                    AgentConfig, DriftAgent)
                                from agents.features import FrameEmbedder

                                @st.cache_resource
                                def _live_embedder():
                                    return FrameEmbedder()

                                embedder = _live_embedder()
                            except ImportError:
                                st.error("Live agent needs torch + "
                                         "torchvision installed.")

                            if embedder is not None:
                                import time
                                REF_N, CAL_N = 40, 25
                                agent = DriftAgent(
                                    "user_video", AgentConfig(window=20))
                                ref_e, ref_c, cal_e, rows = [], [], [], []
                                stride = max(1, int(round(vfps / 8)))
                                cap = cv2.VideoCapture(tf.name)
                                idx, proc = -1, 0
                                try:
                                    while play:
                                        if not cap.grab():
                                            break
                                        idx += 1
                                        if idx % stride:
                                            continue
                                        ok, frame = cap.retrieve()
                                        if not ok:
                                            break
                                        img = cv2.cvtColor(
                                            frame, cv2.COLOR_BGR2RGB)
                                        t0 = time.perf_counter()
                                        dets = det.detect(img)
                                        emb = embedder.embed(img)
                                        ms = (time.perf_counter() - t0) * 1e3
                                        show_bgr(frame_slot,
                                                 draw_detections(img, dets))
                                        proc += 1
                                        if proc <= REF_N:
                                            ref_e.append(emb)
                                            ref_c.extend(
                                                d.score for d in dets)
                                            status_slot.caption(
                                                f"Agent: learning normal "
                                                f"({proc}/{REF_N}) | "
                                                f"{len(dets)} dets | "
                                                f"{ms:.0f} ms")
                                            if proc == REF_N:
                                                agent.fit_reference(
                                                    np.stack(ref_e),
                                                    np.array(ref_c))
                                        elif proc <= REF_N + CAL_N:
                                            cal_e.append(emb)
                                            status_slot.caption(
                                                f"Agent: calibrating "
                                                f"({proc - REF_N}/{CAL_N}) "
                                                f"| {len(dets)} dets | "
                                                f"{ms:.0f} ms")
                                            if proc == REF_N + CAL_N:
                                                agent.calibrate(
                                                    np.stack(cal_e))
                                        else:
                                            r = agent.observe(
                                                str(idx), emb, dets)
                                            rows.append({
                                                "frame": idx,
                                                "embedding_psi":
                                                    r.embedding_psi,
                                                "confidence_psi":
                                                    r.confidence_psi,
                                                "dets_per_frame":
                                                    r.dets_per_frame,
                                                "state": r.state.value,
                                                "action": r.action,
                                            })
                                            status_slot.markdown(
                                                f"**Agent: {r.state.value}"
                                                f"** | psi="
                                                f"{r.embedding_psi:.2f} "
                                                f"(WARN "
                                                f"{agent.cfg.warn_psi:.2f}"
                                                f" / DRIFT "
                                                f"{agent.cfg.drift_psi:.2f}"
                                                f") | {len(dets)} dets | "
                                                f"{ms:.0f} ms")
                                            if r.state.value != "OK":
                                                alert_slot.warning(
                                                    f"{r.state.value} at "
                                                    f"frame {idx} - "
                                                    f"{r.action}")
                                finally:
                                    cap.release()
                                if rows:
                                    st.session_state[done_key] = {
                                        "rows": rows,
                                        "warn": agent.cfg.warn_psi,
                                        "drift": agent.cfg.drift_psi,
                                    }

                        if done_key in st.session_state:
                            st.divider()
                            render_drift_results(
                                st.session_state[done_key], up.name)

    else:
        st.subheader("Camera")
        cam_mode = st.radio("Camera mode",
                            ["Snapshot", "Live feed (local machine only)"],
                            horizontal=True)

        if cam_mode == "Snapshot":
            cam_on = st.toggle("Camera on", value=False,
                               help="The webcam activates only while this "
                                    "toggle is on")
            if not cam_on:
                st.caption("Camera is off. Toggle on to capture a snapshot.")
            shot = st.camera_input("Take a photo") if cam_on else None
            if shot is not None:
                data = np.frombuffer(shot.getvalue(), np.uint8)
                img = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR),
                                   cv2.COLOR_BGR2RGB)
                dets = det.detect(img)
                st.image(cv2.cvtColor(draw_detections(img, dets),
                                      cv2.COLOR_BGR2RGB), width="stretch")
                st.caption(f"{len(dets)} ADAS-relevant detections")

        else:
            live = st.toggle("Live feed on", value=False,
                             help="Continuous webcam + INT8 detection. "
                                  "Toggle off to stop and release the "
                                  "camera.")
            frame_slot = st.empty()
            stats_slot = st.empty()
            if not live:
                stats_slot.caption("Live feed is off. Toggle on to start. "
                                   "(Uses the machine running the app - "
                                   "works locally, not on a hosted Space.)")
            else:
                import time
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("No webcam found on this machine.")
                else:
                    try:
                        while live:
                            ok, frame = cap.read()
                            if not ok:
                                st.error("Camera stream ended.")
                                break
                            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            t0 = time.perf_counter()
                            dets = det.detect(img)
                            ms = (time.perf_counter() - t0) * 1000
                            show_bgr(frame_slot, draw_detections(img, dets))
                            stats_slot.caption(
                                f"{len(dets)} detections | "
                                f"{ms:.0f} ms inference | "
                                f"~{min(1000 / max(ms, 1), 30):.0f} fps")
                    finally:
                        cap.release()