"""Face detection gate + MediaPipe landmarking, background removal, alignment, crop.

Report refs: 5.1 (Data Input & Preprocessing), 6.2 (Data Preprocessing).
Pipeline: BGR->RGB -> lightweight face detector (gate) -> FaceMesh landmarks ->
mask background outside the face oval -> rotate to level the eyes -> square crop
-> resize to 224x224 (RGB uint8).
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .constants import IMG_SIZE

# FaceMesh landmark indices for the eye corners (used for roll alignment)
_RIGHT_EYE = (33, 133)
_LEFT_EYE = (362, 263)

BBox = Tuple[int, int, int, int]


class FaceProcessor:
    def __init__(self, out_size: int = IMG_SIZE, min_confidence: float = 0.5,
                 use_detector_gate: bool = True, margin: float = 0.08):
        import mediapipe as mp  # lazy import so other modules work without it

        self.out_size = out_size
        self.margin = margin
        self._detector = (
            mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=min_confidence)
            if use_detector_gate else None
        )
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=min_confidence)
        oval = mp.solutions.face_mesh.FACEMESH_FACE_OVAL
        self._oval_idx = sorted({i for pair in oval for i in pair})

    # ------------------------------------------------------------------ #
    def has_face(self, rgb: np.ndarray) -> bool:
        if self._detector is None:
            return True
        return bool(self._detector.process(rgb).detections)

    def process(self, frame_bgr: np.ndarray) -> Optional[Tuple[np.ndarray, BBox]]:
        """Return (aligned_face_rgb_224, bbox_in_original_frame) or None if no face."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not self.has_face(rgb):
            return None
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None

        h, w = rgb.shape[:2]
        lms = result.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
        oval_pts = pts[self._oval_idx]

        x0, y0 = oval_pts.min(axis=0)
        x1, y1 = oval_pts.max(axis=0)
        bbox = (int(max(x0, 0)), int(max(y0, 0)), int(min(x1, w - 1)), int(min(y1, h - 1)))

        # 1) remove background: keep only pixels inside the convex hull of the face oval
        hull = cv2.convexHull(oval_pts.astype(np.int32))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        masked = cv2.bitwise_and(rgb, rgb, mask=mask)

        # 2) align: rotate so the eye line is horizontal
        right_eye = pts[list(_RIGHT_EYE)].mean(axis=0)
        left_eye = pts[list(_LEFT_EYE)].mean(axis=0)
        angle = float(np.degrees(np.arctan2(left_eye[1] - right_eye[1],
                                            left_eye[0] - right_eye[0])))
        center = (float(oval_pts[:, 0].mean()), float(oval_pts[:, 1].mean()))
        rot_m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(masked, rot_m, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        rot_oval = cv2.transform(oval_pts[None, :, :], rot_m)[0]

        # 3) square crop around the rotated face oval, 4) resize
        crop = self._crop_square(rotated, rot_oval)
        if crop is None:
            return None
        interp = cv2.INTER_AREA if crop.shape[0] > self.out_size else cv2.INTER_LINEAR
        face = cv2.resize(crop, (self.out_size, self.out_size), interpolation=interp)
        return face, bbox

    # ------------------------------------------------------------------ #
    def _crop_square(self, img: np.ndarray, pts: np.ndarray) -> Optional[np.ndarray]:
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * self.margin)
        if side < 8:
            return None
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        pad = int(side) + 1
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        sx0 = int(round(cx - side / 2.0)) + pad
        sy0 = int(round(cy - side / 2.0)) + pad
        s = int(round(side))
        crop = padded[sy0:sy0 + s, sx0:sx0 + s]
        return crop if crop.size else None

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
        self._mesh.close()
