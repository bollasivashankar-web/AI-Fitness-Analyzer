import json
import os
from datetime import datetime
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from utils import calculate_angle


MODEL_PATH = "squat_form_model.pkl"
METRICS_PATH = os.path.join("data", "model_metrics.json")

LANDMARK_COUNT = 33
RAW_FEATURE_NAMES = [
    f"lm{idx}_{axis}"
    for idx in range(LANDMARK_COUNT)
    for axis in ("x", "y", "z")
]

ANGLE_POINTS = {
    "left_elbow_angle": (11, 13, 15),
    "right_elbow_angle": (12, 14, 16),
    "left_shoulder_angle": (13, 11, 23),
    "right_shoulder_angle": (14, 12, 24),
    "left_hip_angle": (11, 23, 25),
    "right_hip_angle": (12, 24, 26),
    "left_knee_angle": (23, 25, 27),
    "right_knee_angle": (24, 26, 28),
}


def _point(row, landmark_index):
    return [
        row[f"lm{landmark_index}_x"],
        row[f"lm{landmark_index}_y"],
    ]


def build_feature_frame(raw_features):
    """Return raw landmark features plus stable derived pose angles."""
    if not isinstance(raw_features, pd.DataFrame):
        raw_features = pd.DataFrame(raw_features, columns=RAW_FEATURE_NAMES)

    features = raw_features.copy()

    for angle_name, (a_idx, b_idx, c_idx) in ANGLE_POINTS.items():
        features[angle_name] = raw_features.apply(
            lambda row: calculate_angle(_point(row, a_idx), _point(row, b_idx), _point(row, c_idx)),
            axis=1,
        )

    left_shoulder = raw_features[["lm11_x", "lm11_y"]].to_numpy()
    right_shoulder = raw_features[["lm12_x", "lm12_y"]].to_numpy()
    left_hip = raw_features[["lm23_x", "lm23_y"]].to_numpy()
    right_hip = raw_features[["lm24_x", "lm24_y"]].to_numpy()

    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=1)
    hip_width = np.linalg.norm(left_hip - right_hip, axis=1)
    features["shoulder_hip_width_ratio"] = shoulder_width / np.maximum(hip_width, 1e-6)

    return features


def landmarks_to_raw_frame(landmarks):
    values = []
    for landmark in landmarks:
        values.extend([landmark.x, landmark.y, landmark.z])

    return pd.DataFrame([values], columns=RAW_FEATURE_NAMES)


@lru_cache(maxsize=2)
def load_model_bundle(path=MODEL_PATH):
    bundle = joblib.load(path)

    if isinstance(bundle, dict):
        return bundle

    if isinstance(bundle, tuple):
        model, feature_names = bundle[:2]
        return {
            "model": model,
            "feature_names": list(feature_names),
            "metadata": {},
        }

    return {
        "model": bundle,
        "feature_names": RAW_FEATURE_NAMES,
        "metadata": {},
    }


def predict_form(raw_features, path=MODEL_PATH):
    bundle = load_model_bundle(path)
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    frame = build_feature_frame(raw_features)
    frame = frame.reindex(columns=feature_names, fill_value=0)

    labels = model.predict(frame)
    confidences = np.ones(len(labels))

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame)
        confidences = probabilities.max(axis=1)

    return labels, confidences, bundle


def save_metrics(metrics, path=METRICS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    metrics["trained_at"] = datetime.now().isoformat(timespec="seconds")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def load_metrics(path=METRICS_PATH):
    if not os.path.exists(path):
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)
