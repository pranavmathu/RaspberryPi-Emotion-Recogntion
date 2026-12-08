"""Lightweight AU inference wrapper used by the emotion pipeline and the real-time app."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from common.constants import IMAGENET_MEAN, IMAGENET_STD
from .model import DualHeadAUNet


class AUPredictor:
    def __init__(self, ckpt_path, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model = DualHeadAUNet(pretrained=False, mixstyle=False)
        self.model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
        self.model.to(self.device).eval()

    @staticmethod
    def _to_array(face_rgb: np.ndarray) -> np.ndarray:
        x = (face_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    @torch.inference_mode()
    def predict_batch(self, faces: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(np.stack([self._to_array(f) for f in faces])).to(self.device)
        logits, inten = self.model(x)
        return torch.sigmoid(logits).cpu().numpy(), inten.cpu().numpy()

    def predict(self, face_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p, i = self.predict_batch([face_rgb])
        return p[0], i[0]
