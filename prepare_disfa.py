"""DISFA videos -> frames -> OpenFace AU labels -> aligned 224x224 faces + labels.csv (report 6.1).

DISFA only has 12 AU labels, so OpenFace is run on every video to get all 17 AUs
(intensity 0..5 -> normalised to 0..1, presence 0/1).

  python -m tools.prepare_disfa --videos_dir DISFA/Videos_LeftCamera \
      --openface_bin /path/to/OpenFace/build/bin/FeatureExtraction --out_dir data/disfa_processed
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.constants import AU_NAMES, OPENFACE_MAX_INTENSITY
from common.preprocessing import FaceProcessor


def run_openface(binary: str, video: Path, out_dir: Path, stem: str) -> Path:
    csv = out_dir / f"{stem}.csv"
    if not csv.exists():
        subprocess.run([binary, "-f", str(video), "-out_dir", str(out_dir), "-of", stem, "-aus", "-q"],
                       check=True)
    if not csv.exists():
        raise FileNotFoundError(f"OpenFace did not produce {csv}")
    return csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--glob", default="*.avi")
    ap.add_argument("--openface_bin", help="path to OpenFace FeatureExtraction (omit if CSVs already exist)")
    ap.add_argument("--out_dir", default="data/disfa_processed")
    ap.add_argument("--frame_stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only first N videos (quick test)")
    a = ap.parse_args()

    out = Path(a.out_dir); of_dir = out / "openface"
    of_dir.mkdir(parents=True, exist_ok=True)
    proc, records = FaceProcessor(), []
    videos = sorted(Path(a.videos_dir).glob(a.glob))[: a.limit or None]

    for video in videos:
        stem = video.stem
        csv = (run_openface(a.openface_bin, video, of_dir, stem) if a.openface_bin
               else of_dir / f"{stem}.csv")
        lab = pd.read_csv(csv, skipinitialspace=True)
        lab.columns = lab.columns.str.strip()
        need = ["frame", "success"] + [f"{au}_{s}" for au in AU_NAMES for s in ("r", "c")]
        missing = [c for c in need if c not in lab.columns]
        if missing:
            raise SystemExit(f"{csv} lacks columns {missing}")
        lab = lab[lab["success"] == 1].set_index("frame")

        (out / "faces" / stem).mkdir(parents=True, exist_ok=True)
        cap, idx = cv2.VideoCapture(str(video)), 0
        pbar = tqdm(desc=stem, unit="frame")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1                                        # OpenFace frames are 1-indexed
            pbar.update(1)
            if idx % a.frame_stride or idx not in lab.index:
                continue
            res = proc.process(frame)
            if res is None:
                continue
            rel = f"faces/{stem}/{idx:06d}.png"
            cv2.imwrite(str(out / rel), cv2.cvtColor(res[0], cv2.COLOR_RGB2BGR))
            row = lab.loc[idx]
            rec = {"subject": stem, "image_path": rel}
            for au in AU_NAMES:
                rec[f"{au}_presence"] = int(row[f"{au}_c"] > 0.5)
            for au in AU_NAMES:
                rec[f"{au}_intensity"] = float(np.clip(row[f"{au}_r"] / OPENFACE_MAX_INTENSITY, 0, 1))
            records.append(rec)
        pbar.close(); cap.release()

    proc.close()
    df = pd.DataFrame(records)
    df.to_csv(out / "labels.csv", index=False)
    print(f"wrote {len(df)} samples from {df['subject'].nunique()} subjects -> {out/'labels.csv'}")
    print("AU presence rate:\n", df[[f'{a_}_presence' for a_ in AU_NAMES]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
