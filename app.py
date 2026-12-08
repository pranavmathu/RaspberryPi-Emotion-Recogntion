"""Real-time loop: webcam -> face -> AU model -> EMA smoothing -> emotion -> IoT (report Ch.7 pseudocode C).

  python -m iot.server --dry-run &        # terminal 1
  python -m realtime.app                  # terminal 2   (press q to quit)
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

import config
from au_detection.inference import AUPredictor
from common.constants import AU_NAMES, build_features
from common.preprocessing import FaceProcessor
from emotion.inference import EmotionClassifier
from iot.client import send_emotion_async
from .smoothing import EMASmoother

log = logging.getLogger("realtime")
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class FaceState:
    bbox: Tuple[int, int, int, int]
    presence: np.ndarray
    intensity: np.ndarray
    emotion: str
    confidence: float


def draw(frame, st: Optional[FaceState], thr: float):
    if st is None:
        cv2.putText(frame, "No face detected", (10, 30), FONT, 0.8, (0, 0, 255), 2)
        return
    x0, y0, x1, y1 = st.bbox
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.putText(frame, f"{st.emotion.upper()} {st.confidence:.0%}", (x0, max(20, y0 - 10)),
                FONT, 0.8, (0, 255, 0), 2)
    for k, au in enumerate(AU_NAMES):
        y = 15 + k * 16
        cv2.putText(frame, au, (8, y + 9), FONT, 0.38, (255, 255, 255), 1)
        cv2.rectangle(frame, (52, y), (132, y + 10), (90, 90, 90), 1)
        cv2.rectangle(frame, (52, y), (52 + int(80 * float(st.intensity[k])), y + 10), (0, 200, 0), -1)
        if st.presence[k] > thr:
            cv2.putText(frame, "ON", (138, y + 9), FONT, 0.38, (0, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--au-ckpt", default=str(config.AU_CKPT))
    ap.add_argument("--emotion-ckpt", default=str(config.EMOTION_CKPT))
    ap.add_argument("--scaler", default=str(config.SCALER_PATH))
    ap.add_argument("--label-encoder", default=str(config.LABEL_ENCODER_PATH))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frame-skip", type=int, default=config.FRAME_SKIP)
    ap.add_argument("--alpha", type=float, default=config.EMA_ALPHA)
    ap.add_argument("--threshold", type=float, default=config.PRESENCE_THRESHOLD)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--iot", choices=["http", "off"], default="http")
    ap.add_argument("--iot-url", default=config.IOT_URL)
    ap.add_argument("--headless", action="store_true", help="no window (e.g. SSH on the Pi)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(a.threads)

    # 1. load models & resources
    au = AUPredictor(a.au_ckpt, a.device)
    clf = EmotionClassifier(a.emotion_ckpt, a.scaler, a.label_encoder, a.device)
    proc = FaceProcessor()
    sm_p, sm_i = EMASmoother(a.alpha), EMASmoother(a.alpha)

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {a.camera}")

    # 2. real-time loop
    state: Optional[FaceState] = None
    prev_emotion: Optional[str] = None
    n = 0
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if n % a.frame_skip == 0:                       # frame skipping for performance
                t0 = time.perf_counter()
                res = proc.process(frame)
                if res is None:                             # fallback visuals, restart smoothing
                    state = None
                    sm_p.reset(); sm_i.reset()
                else:
                    face, bbox = res
                    presence, intensity = au.predict(face)
                    sp, si = sm_p.update(presence), sm_i.update(intensity)
                    emotion, conf = clf.predict(build_features(sp, si))
                    state = FaceState(bbox, sp, si, emotion, conf)
                    if emotion != prev_emotion:             # trigger IoT only on change
                        log.info("emotion -> %s (%.0f%%)", emotion, conf * 100)
                        if a.iot == "http":
                            send_emotion_async(a.iot_url, emotion)
                        prev_emotion = emotion
                log.debug("pipeline %.0f ms", (time.perf_counter() - t0) * 1000)

            if not a.headless:
                draw(frame, state, a.threshold)
                cv2.imshow("AU-driven emotion recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release(); cv2.destroyAllWindows(); proc.close()


if __name__ == "__main__":
    main()
