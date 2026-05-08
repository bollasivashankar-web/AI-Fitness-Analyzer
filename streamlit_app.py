import threading
import os

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

from model_utils import RAW_FEATURE_NAMES, landmarks_to_raw_frame, load_metrics, predict_form


st.set_page_config(
    page_title="AI Fitness Form Coach",
    page_icon="AI",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --paper: #f6f7f3;
        --panel: rgba(255,255,255,.82);
        --ink: #141917;
        --muted: #667069;
        --line: rgba(20,25,23,.12);
        --green: #27835f;
        --blue: #2459a6;
        --coral: #c95d4b;
        --gold: #b78935;
    }
    .stApp {
        background:
            radial-gradient(circle at 18% 8%, rgba(39,131,95,.18), transparent 24rem),
            radial-gradient(circle at 90% 18%, rgba(36,89,166,.15), transparent 22rem),
            linear-gradient(135deg, #f6f7f3 0%, #edf3ef 55%, #f4efe6 100%);
        color: var(--ink);
    }
    .block-container {
        padding-top: 2rem;
        max-width: 1240px;
    }
    [data-testid="stSidebar"] {
        background: #141917;
    }
    [data-testid="stSidebar"] * {
        color: #f6f7f3;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 8px;
        padding: .65rem .8rem;
        margin-bottom: .45rem;
        transition: transform .18s ease, background .18s ease, border-color .18s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255,255,255,.08);
        border-color: rgba(255,255,255,.28);
        transform: translateX(3px);
    }
    .hero {
        display: grid;
        grid-template-columns: minmax(0, 1.15fr) minmax(280px, .85fr);
        gap: 1.4rem;
        align-items: stretch;
        margin-bottom: 1.25rem;
        animation: rise .45s ease both;
    }
    .hero-copy {
        padding: 2.1rem 0 1.7rem;
    }
    .eyebrow {
        color: var(--blue);
        font-weight: 700;
        text-transform: uppercase;
        font-size: .78rem;
        margin-bottom: .7rem;
    }
    .hero h1 {
        font-size: 3.35rem;
        line-height: 1.02;
        margin: 0;
        letter-spacing: 0;
    }
    .hero p {
        color: var(--muted);
        font-size: 1.05rem;
        max-width: 48rem;
        margin-top: 1rem;
    }
    .hero-panel {
        position: relative;
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: linear-gradient(145deg, rgba(20,25,23,.92), rgba(39,131,95,.86));
        min-height: 260px;
        box-shadow: 0 22px 50px rgba(20,25,23,.16);
    }
    .hero-panel:before {
        content: "";
        position: absolute;
        inset: 12%;
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 50%;
        animation: pulse 2.4s ease-in-out infinite;
    }
    .hero-panel:after {
        content: "";
        position: absolute;
        width: 45%;
        height: 62%;
        left: 29%;
        top: 19%;
        border: 7px solid rgba(255,255,255,.82);
        border-top-color: transparent;
        border-bottom-color: rgba(255,255,255,.45);
        transform: rotate(-10deg);
        animation: coachMove 2.8s ease-in-out infinite;
    }
    .live-badge {
        position: absolute;
        left: 1rem;
        bottom: 1rem;
        color: white;
        background: rgba(0,0,0,.28);
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 999px;
        padding: .45rem .75rem;
        font-weight: 700;
    }
    .metrics {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .85rem;
        margin: 1rem 0 1.5rem;
        animation: rise .55s ease both;
    }
    .tile, .callout {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        box-shadow: 0 14px 32px rgba(20,25,23,.08);
    }
    .tile {
        padding: 1rem;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .tile:hover {
        transform: translateY(-3px);
        box-shadow: 0 18px 40px rgba(20,25,23,.12);
    }
    .tile span {
        color: var(--muted);
        font-size: .76rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .tile strong {
        display: block;
        font-size: 1.7rem;
        margin-top: .3rem;
    }
    .callout {
        padding: 1rem 1.1rem;
        margin: .6rem 0 1rem;
        border-left: 4px solid var(--green);
    }
    .status-good { color: var(--green); font-weight: 800; }
    .status-bad { color: var(--coral); font-weight: 800; }
    .status-warn { color: var(--gold); font-weight: 800; }
    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: .8rem;
    }
    button[kind="primary"], button[kind="secondary"] {
        border-radius: 8px;
        transition: transform .16s ease, box-shadow .16s ease;
    }
    button[kind="primary"]:hover, button[kind="secondary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 24px rgba(20,25,23,.12);
    }
    @keyframes rise {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse {
        0%, 100% { transform: scale(.96); opacity: .55; }
        50% { transform: scale(1.04); opacity: .95; }
    }
    @keyframes coachMove {
        0%, 100% { transform: translateY(0) rotate(-10deg); }
        50% { transform: translateY(-10px) rotate(-4deg); }
    }
    @media (max-width: 900px) {
        .hero { grid-template-columns: 1fr; }
        .hero h1 { font-size: 2.3rem; }
        .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


def read_csv(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()


def confidence_status(confidence):
    if confidence >= 0.82:
        return "High"
    if confidence >= 0.62:
        return "Medium"
    return "Low"


def analyze_pose_image(image):
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils

    with mp_pose.Pose(
        static_image_mode=True,
        min_detection_confidence=0.6,
        model_complexity=1,
    ) as pose:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

    if not result.pose_landmarks:
        return image, "No pose", 0.0, False

    raw_frame = landmarks_to_raw_frame(result.pose_landmarks.landmark)
    labels, confidences, _ = predict_form(raw_frame)
    prediction = str(labels[0])
    confidence = float(confidences[0])

    annotated = image.copy()
    mp_draw.draw_landmarks(
        annotated,
        result.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        mp_draw.DrawingSpec(color=(39, 131, 95), thickness=2, circle_radius=3),
        mp_draw.DrawingSpec(color=(36, 89, 166), thickness=2),
    )
    return annotated, prediction, confidence, True


class FitnessVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {
            "prediction": "Waiting",
            "confidence": 0.0,
            "landmarks": False,
        }
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
            model_complexity=1,
        )

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        prediction = "No pose"
        confidence = 0.0
        has_landmarks = result.pose_landmarks is not None

        if has_landmarks:
            landmarks = result.pose_landmarks.landmark
            raw_frame = landmarks_to_raw_frame(landmarks)
            labels, confidences, _ = predict_form(raw_frame)
            prediction = str(labels[0])
            confidence = float(confidences[0])

            self.mp_draw.draw_landmarks(
                image,
                result.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=(39, 131, 95), thickness=2, circle_radius=3),
                self.mp_draw.DrawingSpec(color=(36, 89, 166), thickness=2),
            )

        color = (39, 131, 95) if prediction == "good" else (76, 93, 201)
        if prediction == "bad":
            color = (75, 93, 201)
        if not has_landmarks:
            color = (53, 137, 183)

        cv2.rectangle(image, (18, 18), (440, 108), (20, 25, 23), -1)
        cv2.putText(
            image,
            f"FORM: {prediction.upper()}",
            (34, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"CONFIDENCE: {confidence:.0%}",
            (34, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (235, 241, 237),
            2,
            cv2.LINE_AA,
        )

        with self.lock:
            self.latest = {
                "prediction": prediction,
                "confidence": confidence,
                "landmarks": has_landmarks,
            }

        return av.VideoFrame.from_ndarray(image, format="bgr24")


metrics = load_metrics()
workout_df = read_csv("data/workout_log.csv")

with st.sidebar:
    st.title("Coach Studio")
    page = st.radio(
        "View",
        ["Live Camera", "Analytics", "Dataset Predict", "Training Report"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Active model")
    st.write(metrics.get("model_name", "Train the model first"))
    st.caption("Training samples")
    st.write(metrics.get("sample_count", "Unknown"))

st.markdown(
    """
    <section class="hero">
        <div class="hero-copy">
            <div class="eyebrow">Real-time movement intelligence</div>
            <h1>AI Fitness Form Coach</h1>
            <p>Start the camera, move into frame, and get instant form predictions with confidence overlays from your trained pose model.</p>
        </div>
        <div class="hero-panel">
            <div class="live-badge">Live pose analysis</div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

accuracy = metrics.get("holdout_accuracy")
cv_accuracy = metrics.get("cv_accuracy")
avg_score = workout_df["score"].mean() if "score" in workout_df else None
last_reps = workout_df["reps"].iloc[-1] if "reps" in workout_df and not workout_df.empty else None
latest_reps = int(last_reps) if last_reps is not None else "-"
accuracy_label = f"{accuracy:.1%}" if accuracy is not None else "Train"
cv_accuracy_label = f"{cv_accuracy:.1%}" if cv_accuracy is not None else "Train"
avg_score_label = f"{avg_score:.1f}" if avg_score is not None else "-"

st.markdown(
    f"""
    <div class="metrics">
        <div class="tile"><span>Holdout accuracy</span><strong>{accuracy_label}</strong></div>
        <div class="tile"><span>Cross-val accuracy</span><strong>{cv_accuracy_label}</strong></div>
        <div class="tile"><span>Average score</span><strong>{avg_score_label}</strong></div>
        <div class="tile"><span>Latest reps</span><strong>{latest_reps}</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Live Camera":
    st.subheader("Live Camera Coach")
    st.markdown(
        """
        <div class="callout">
            Give camera permission, stand fully in frame, and keep the pose visible. If you see Permission denied, reset camera permission for 127.0.0.1 in the browser and press START again.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.55, .9])
    with left:
        ctx = webrtc_streamer(
            key="fitness-live-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=FitnessVideoProcessor,
            async_processing=True,
        )

    with right:
        st.write("Live result")
        if ctx.video_processor:
            with ctx.video_processor.lock:
                latest = ctx.video_processor.latest.copy()
            label = latest["prediction"]
            confidence = latest["confidence"]
            status = confidence_status(confidence)
            st.metric("Prediction", label.upper())
            st.metric("Confidence", f"{confidence:.0%}", status)
            if not latest["landmarks"]:
                st.warning("No full pose detected yet. Step back until your body is visible.")
            elif label == "good":
                st.success("Form is currently classified as good.")
            elif label == "bad":
                st.error("Form is currently classified as bad. Slow down and adjust posture.")
            else:
                st.info("Waiting for a confident frame.")
        else:
            st.info("Press START above to begin real-time prediction.")

        st.caption("The website predicts frame-by-frame. Accuracy depends on camera angle, lighting, and whether your training data matches the movement.")

    st.divider()
    st.subheader("Camera Snapshot Test")
    st.write("Use this if live streaming is blocked. It captures one browser-camera frame and runs the same pose model on it.")
    camera_image = st.camera_input("Take a test frame", label_visibility="collapsed")

    if camera_image is not None:
        file_bytes = np.asarray(bytearray(camera_image.getvalue()), dtype=np.uint8)
        snapshot = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        annotated, prediction, confidence, has_pose = analyze_pose_image(snapshot)

        result_left, result_right = st.columns([1.4, .8])
        with result_left:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        with result_right:
            st.metric("Snapshot prediction", prediction.upper())
            st.metric("Snapshot confidence", f"{confidence:.0%}", confidence_status(confidence))
            if has_pose:
                st.success("Pose detected and classified.")
            else:
                st.warning("No pose detected. Step back and keep your full body visible.")

elif page == "Analytics":
    st.subheader("Workout Analytics")
    left, right = st.columns([1.25, 1])

    with left:
        if workout_df.empty:
            st.info("Run the camera analyzer to create a workout log.")
        else:
            chart_columns = [column for column in ["score", "reps", "knee_angle", "back_angle"] if column in workout_df]
            selected = st.multiselect("Signals", chart_columns, default=chart_columns[:2])
            if selected:
                st.line_chart(workout_df[selected])

    with right:
        st.write("Model status")
        if metrics:
            st.json(
                {
                    "model": metrics.get("model_name"),
                    "trained_at": metrics.get("trained_at"),
                    "features": metrics.get("feature_count"),
                    "labels": metrics.get("labels"),
                }
            )
        else:
            st.warning("No training metrics found. Run `python train_model.py`.")

elif page == "Dataset Predict":
    st.subheader("Predict From Pose CSV")
    uploaded_file = st.file_uploader(
        "Upload a CSV containing MediaPipe landmark columns",
        type=["csv"],
    )

    source_df = pd.read_csv(uploaded_file) if uploaded_file else read_csv("data/raw_pose_data.csv")
    if source_df.empty:
        st.warning("No pose CSV is available.")
    else:
        missing = [name for name in RAW_FEATURE_NAMES if name not in source_df.columns]
        if missing:
            st.error(f"Missing pose columns: {', '.join(missing[:6])}")
        else:
            max_rows = min(len(source_df), 500)
            rows = st.slider("Rows to classify", 1, max_rows, min(50, max_rows))
            predictions, confidences, _ = predict_form(source_df[RAW_FEATURE_NAMES].head(rows))
            result_df = source_df.head(rows).copy()
            result_df["prediction"] = predictions
            result_df["confidence"] = confidences

            st.bar_chart(result_df["prediction"].value_counts())
            st.dataframe(
                result_df[[column for column in ["exercise_label", "form_label", "prediction", "confidence"] if column in result_df]],
                use_container_width=True,
            )

elif page == "Training Report":
    st.subheader("Training Report")
    if not metrics:
        st.warning("Run `python train_model.py` to generate a report.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.write("Best parameters")
            st.json(metrics.get("best_params", {}))
        with col2:
            st.write("Confusion matrix")
            labels = metrics.get("labels", [])
            matrix = pd.DataFrame(metrics.get("confusion_matrix", []), index=labels, columns=labels)
            st.dataframe(matrix, use_container_width=True)

        report = pd.DataFrame(metrics.get("classification_report", {})).transpose()
        st.dataframe(report, use_container_width=True)
