"""CK+ images -> same preprocessing -> AU model -> 34-d feature CSV (report 6.4).

Expected layout (Kaggle CK+):  ck_dir/<emotion_name>/*.png

  python -m emotion.extract_features --ck_dir data/CK+48 --out_csv data/ck_features.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from au_detection.inference import AUPredictor
from common.constants import DEPLOYED_EMOTIONS, IMG_SIZE, build_features, feature_names, normalize_emotion
from common.preprocessing import FaceProcessor

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck_dir", required=True)
    ap.add_argument("--out_csv", default="data/ck_features.csv")
    ap.add_argument("--au_ckpt", default=str(config.AU_CKPT))
    ap.add_argument("--emotions", nargs="+", default=DEPLOYED_EMOTIONS,
                    help="emotions to keep (default: the 3 the system reacts to)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no_fallback", action="store_true",
                    help="drop images where MediaPipe finds no face (default: plain resize)")
    a = ap.parse_args()

    keep = {normalize_emotion(e) for e in a.emotions}
    predictor, proc = AUPredictor(a.au_ckpt, a.device), FaceProcessor()
    rows, faces, meta, missed = [], [], [], 0

    def flush():
        if not faces:
            return
        p, i = predictor.predict_batch(faces)
        for (emo, path), f in zip(meta, build_features(p, i)):
            rows.append([emo, path, *f.tolist()])
        faces.clear(); meta.clear()

    for d in sorted(Path(a.ck_dir).iterdir()):
        emo = normalize_emotion(d.name) if d.is_dir() else None
        if emo not in keep:
            continue
        for img_path in tqdm(sorted(p for p in d.iterdir() if p.suffix.lower() in EXTS), desc=emo):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            if min(img.shape[:2]) < IMG_SIZE:                       # CK+48 is 48x48
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
            res = proc.process(img)
            if res is None:
                missed += 1
                if a.no_fallback:
                    continue
                face = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            else:
                face = res[0]
            faces.append(face); meta.append((emo, str(img_path)))
            if len(faces) == 32:
                flush()
    flush()

    df = pd.DataFrame(rows, columns=["emotion", "path", *feature_names()])
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    print(f"wrote {len(df)} rows -> {a.out_csv}  (no-face images: {missed})")
    print(df["emotion"].value_counts().to_string())


if __name__ == "__main__":
    main()
