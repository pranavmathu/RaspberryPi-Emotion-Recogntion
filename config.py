"""Central configuration (paths, runtime defaults, Tuya credentials)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# Artifacts produced by training
AU_CKPT = MODELS_DIR / "M1_best.pth"
EMOTION_CKPT = MODELS_DIR / "ck+_emotion_classifier_v1.pth"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
PRESETS_PATH = ROOT / "presets.json"

# Real-time loop defaults (report, sections 5.1 / 6.2)
FRAME_SKIP = 10            # only every 10th frame goes through the full pipeline
EMA_ALPHA = 0.4            # temporal smoothing factor for AU presence/intensity
PRESENCE_THRESHOLD = 0.5   # UI "ON" indicator threshold

# IoT HTTP bridge
IOT_HOST = "127.0.0.1"
IOT_PORT = 8765
IOT_URL = f"http://{IOT_HOST}:{IOT_PORT}/emotion"


def tuya_settings() -> dict:
    """Read Tuya credentials from environment variables (never hard-code them)."""
    settings = {
        "device_id": os.environ.get("TUYA_DEVICE_ID", ""),
        "ip": os.environ.get("TUYA_LOCAL_IP", ""),
        "local_key": os.environ.get("TUYA_LOCAL_KEY", ""),
        "version": float(os.environ.get("TUYA_VERSION", "3.3")),
    }
    missing = [k for k in ("device_id", "ip", "local_key") if not settings[k]]
    if missing:
        raise RuntimeError(
            "Missing Tuya settings: "
            + ", ".join(missing)
            + ". Copy .env.example to .env, fill it in and export it "
            "(or run the server with --dry-run)."
        )
    return settings
