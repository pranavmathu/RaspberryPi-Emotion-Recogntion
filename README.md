# Action Unit-Driven Emotion Recognition for Smart Home IoT

Edge pipeline: **webcam → face detect → MediaPipe preprocessing → dual-head ResNet-50 (17 AU intensity + presence) → EMA smoothing → emotion MLP → HTTP bridge → Tuya smart bulb**.
Emotions: happiness, sadness, anger. The light responds with a *complementary* preset (sadness → "happy", anger → "relax", happiness → "neutral").

## Structure
```
common/        AU list, feature layout, FaceProcessor (detect, mask, align, crop 224x224)
au_detection/  DualHeadAUNet (+MixStyle), ASL+MSE loss, Co-Teaching trainer, inference
emotion/       CK+ feature extraction, MLP trainer (grid search + early stopping), inference
iot/           preset manager, Tuya/dry-run bulb, HTTP server + client
realtime/      main loop (frame skip, EMA smoothing, overlay, IoT trigger)
tools/         prepare_disfa.py  (videos -> frames -> OpenFace labels -> aligned faces + labels.csv)
presets.json   emotion -> preset map and light settings
tests/         smoke tests
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # Raspberry Pi: use opencv-python-headless, 64-bit OS
```

## 1. Prepare data (DISFA, needs licence + OpenFace)
DISFA has 12 AUs; OpenFace supplies all 17 (intensity 0–5 → normalised 0–1, presence 0/1).
```bash
python -m tools.prepare_disfa --videos_dir DISFA/Videos_LeftCamera \
  --openface_bin /path/to/OpenFace/build/bin/FeatureExtraction --out_dir data/disfa_processed
```
Output: `faces/<subject>/<frame>.png` and `labels.csv` (`subject, image_path, AUxx_presence…, AUxx_intensity…`).
If you already have OpenFace CSVs in `data/disfa_processed/openface/<video>.csv`, omit `--openface_bin`.

## 2. Train AU model (Co-Teaching)
```bash
python -m au_detection.train_coteaching --labels_csv data/disfa_processed/labels.csv \
  --data_root data/disfa_processed --epochs 30
```
70/10/20 split, split **by subject** (no identity leakage). Best model → `models/M1_best.pth`; test F1/CCC printed at the end.

## 3. Train emotion classifier (CK+ from Kaggle, `ck_dir/<emotion>/*.png`)
```bash
python -m emotion.extract_features --ck_dir data/CK+48 --out_csv data/ck_features.csv
python -m emotion.train --features_csv data/ck_features.csv
```
Saves `ck+_emotion_classifier_v1.pth`, `scaler.joblib`, `label_encoder.joblib` in `models/`. Default keeps the 3 deployed emotions; pass `--emotions happiness sadness anger disgust surprise contempt` for more.

## 4. IoT bulb
```bash
python -m tinytuya wizard            # get device id + local key
cp .env.example .env                 # fill in, then:  set -a; source .env; set +a
python -m iot.server --dry-run       # test without hardware
python -m iot.server                 # real bulb
```
Endpoints: `POST /emotion {"emotion":"sadness"}`, `GET /health`. Binds to 127.0.0.1 by default. Edit light colours in `presets.json`.

## 5. Run
```bash
python -m realtime.app                       # q to quit
python -m realtime.app --headless --verbose  # on the Pi over SSH, prints pipeline ms
python -m realtime.app --iot off             # vision only
```
Options: `--frame-skip 10`, `--alpha 0.4`, `--threshold 0.5`, `--threads 4`, `--camera 0`.

## Differences from the report text (please check)
1. **AU count:** the list has 18 entries (incl. AU28) but the text says 17; OpenFace has no AU28 intensity, so AU28 is dropped → 34-d tensor.
2. **Loss assignment:** report says ASL→intensity, MSE→presence; this looks swapped. Code uses ASL for binary/imbalanced *presence* and MSE for *intensity*. Swap in `au_detection/losses.py` if your report is right.
3. **Emotion model:** titled "3-layer CNN" but pseudocode/text say shallow MLP on a (1,34) vector → implemented as a 3-layer MLP.
4. **Feature order:** interleaved `[AU01_pres, AU01_int, AU02_pres, …]` (as in the FEATURE BUILD pseudocode); same function used in training and runtime.
5. Report's "0 = present" for intensity is read as a typo (0 = absent).

## Notes
- Report results (not guaranteed to reproduce): AU model F1 ≈ 0.9056, CCC ≈ 0.9515; optimized Pi run: 33–54 % CPU with face, ~2 s sync latency.
- CK+ is small, so emotion validation/test numbers are noisy.
- All inference is local; no frames leave the device.
