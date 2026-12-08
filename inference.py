from __future__ import annotations

from typing import Tuple

import joblib
import numpy as np
import torch

from .model import EmotionMLP


class EmotionClassifier:
    def __init__(self, ckpt_path, scaler_path, encoder_path, device: str = "cpu"):
        self.device = torch.device(device)
        ck = torch.load(ckpt_path, map_location=self.device)
        self.classes = ck["classes"]
        self.model = EmotionMLP(ck["in_dim"], num_classes=len(self.classes),
                                dropout=ck["params"]["dropout"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.scaler = joblib.load(scaler_path)
        self.encoder = joblib.load(encoder_path)

    @torch.inference_mode()
    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        x = torch.tensor(self.scaler.transform(features.reshape(1, -1)),
                         dtype=torch.float32, device=self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        idx = int(probs.argmax())                       # ArgMax(pred_logits)
        return str(self.encoder.inverse_transform([idx])[0]), float(probs[idx])
