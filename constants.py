"""Single source of truth for AU ordering and the AU -> emotion feature layout."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

# 17 Action Units with OpenFace intensity (_r) AND presence (_c) outputs.
# NOTE: the report text lists 18 AUs (incl. AU28) but says 17 everywhere else;
# OpenFace has no AU28 intensity, so AU28 is excluded to keep the (1, 34) tensor.
AU_NAMES: List[str] = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU12",
    "AU14", "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU45",
]
NUM_AUS = len(AU_NAMES)          # 17
FEATURE_DIM = 2 * NUM_AUS        # 34 = presence + intensity per AU

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

OPENFACE_MAX_INTENSITY = 5.0     # OpenFace AU intensity range is 0..5

# Emotions the deployed system reacts to (report FR3).
DEPLOYED_EMOTIONS = ["happiness", "sadness", "anger"]

_ALIASES = {
    "happy": "happiness", "happiness": "happiness",
    "sad": "sadness", "sadness": "sadness",
    "anger": "anger", "angry": "anger",
    "disgust": "disgust", "fear": "fear",
    "surprise": "surprise", "contempt": "contempt",
    "neutral": "neutral",
}


def normalize_emotion(name: str) -> Optional[str]:
    """Map folder/label spellings (e.g. 'happy', 'Angry') to canonical names."""
    return _ALIASES.get(str(name).strip().lower())


def feature_names() -> List[str]:
    """Interleaved layout: [AU01_presence, AU01_intensity, AU02_presence, ...]."""
    return [f"{au}_{kind}" for au in AU_NAMES for kind in ("presence", "intensity")]


def build_features(presence, intensity) -> np.ndarray:
    """Merge (…,17) presence + (…,17) intensity into a (…,34) interleaved tensor.

    Matches the report's FEATURE BUILD loop: for each AU append presence, then intensity.
    Used identically at training time and at run time.
    """
    presence = np.asarray(presence, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float32)
    stacked = np.stack([presence, intensity], axis=-1)       # (..., 17, 2)
    return stacked.reshape(*stacked.shape[:-2], FEATURE_DIM)
