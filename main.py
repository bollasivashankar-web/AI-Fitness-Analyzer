import cv2
import csv
import os
import time
import pandas as pd
from pose_module import PoseDetector
from utils import calculate_angle
from exercise_logic import SquatCounter
from form_scoring import squat_form_score
from model_utils import RAW_FEATURE_NAMES, predict_form


# ==============================
# INITIAL SETUP
# ==============================

DATA_FOLDER = "data"
DATA_FILE = os.path.join(DATA_FOLDER, "raw_pose_data.csv")

# Create data folder if not exists
os.makedirs(DATA_FOLDER, exist_ok=True)


recording = False
exercise_label = input("Enter exercise label: ")
form_label = input("Enter form label: ")

# Create CSV header if file does not exist
if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        header = ["timestamp"]
        for i in range(33):
            header += [f"lm{i}_x", f"lm{i}_y", f"lm{i}_z"]
        header += ["exercise_label", "form_label"]
        writer.writerow(header)


# ==============================
# INITIALIZE MODELS
# ==============================

detector = PoseDetector()
counter = SquatCounter()




cap = cv2.VideoCapture(0)

log_data = []


# ==============================
# MAIN LOOP
# ==============================

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    result = detector.detect_pose(frame)
    frame = detector.draw_landmarks(frame, result)

    if result.pose_landmarks:
        landmarks = result.pose_landmarks.landmark
        features = []
        for lm in landmarks:
            features.extend([lm.x, lm.y, lm.z])

        input_df = pd.DataFrame([features], columns=RAW_FEATURE_NAMES)
        predictions, confidences, _ = predict_form(input_df)
        prediction = predictions[0]
        confidence = confidences[0]


        hip = [landmarks[23].x, landmarks[23].y]
        knee = [landmarks[25].x, landmarks[25].y]
        ankle = [landmarks[27].x, landmarks[27].y]
        shoulder = [landmarks[11].x, landmarks[11].y]

        knee_angle = calculate_angle(hip, knee, ankle)
        back_angle = calculate_angle(shoulder, hip, knee)

        reps = counter.update(knee_angle)
        score = squat_form_score(knee_angle, back_angle)

        log_data.append({
            "reps": reps,
            "knee_angle": knee_angle,
            "back_angle": back_angle,
            "score": score
        })

        cv2.putText(frame, f"Reps: {reps}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.putText(frame, f"FORM: {prediction} ({confidence:.0%})", (50, 150),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.putText(frame, f"Score: {score}", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # ==============================
        # RAW DATA LOGGING
        # ==============================

        if recording:
            row = [time.time()]

            for lm in landmarks:
                row.extend([lm.x, lm.y, lm.z])

            row.extend([exercise_label, form_label])

            with open(DATA_FILE, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row)

    cv2.imshow("AI Fitness Analyzer", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        recording = True
        print("Recording started")

    elif key == ord('s'):
        recording = False
        print("Recording stopped")

    elif key == ord('q'):
        break


# ==============================
# CLEANUP
# ==============================

cap.release()
detector.close()
cv2.waitKey(1)
cv2.destroyAllWindows()

# Save workout metrics
df = pd.DataFrame(log_data)
df.to_csv(os.path.join(DATA_FOLDER, "workout_log.csv"), index=False)

print("Program exited cleanly.")
