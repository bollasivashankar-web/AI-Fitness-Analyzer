# AI Fitness Analyzer

AI-powered fitness form analyzer with MediaPipe pose detection, a trained scikit-learn classifier, workout analytics, and a Streamlit web interface with live camera support.

## Features

- Real-time webcam form prediction with `streamlit-webrtc`
- MediaPipe pose landmark detection
- Trained ExtraTrees classifier for good/bad form prediction
- Confidence display for predictions
- Workout analytics dashboard
- CSV pose-data prediction page
- Training report with validation metrics

## Setup

```bash
pip install -r requirements.txt
```

## Train The Model

```bash
python train_model.py
```

## Run The Website

```bash
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open:

```text
http://127.0.0.1:8501
```

For live camera prediction, allow browser camera permission for `127.0.0.1`.

