"""Train the emotion classifier on AU features: grid search + early stopping (report Ch.7 pseudocode B).

  python -m emotion.train --features_csv data/ck_features.csv
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import config
from common.constants import feature_names
from .model import EmotionMLP


@torch.no_grad()
def evaluate_model(model, X, y, device) -> float:
    model.eval()
    pred = model(X.to(device)).argmax(1).cpu()
    return float((pred == y).float().mean())


def train_model(model, loader, X_val, y_val, opt, crit, max_epochs, patience, device):
    best_acc, best_state, wait = -1.0, copy.deepcopy(model.state_dict()), 0
    for _ in range(max_epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); crit(model(x), y).backward(); opt.step()
        acc = evaluate_model(model, X_val, y_val, device)
        if acc > best_acc:
            best_acc, best_state, wait = acc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break                       # early stopping
    return best_acc, best_state


def grid_search(Xtr, ytr, Xva, yva, grid, n_classes, device, a):
    best_acc, best_params, best_state = -1.0, None, None
    for lr in grid["lr"]:
        for dp in grid["dropout"]:
            for bs in grid["batch_size"]:
                torch.manual_seed(a.seed)
                model = EmotionMLP(Xtr.shape[1], num_classes=n_classes, dropout=dp).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
                loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True)
                acc, state = train_model(model, loader, Xva, yva, opt, nn.CrossEntropyLoss(),
                                         a.max_epochs, a.patience, device)
                print(f"lr={lr:<7} dropout={dp:<4} bs={bs:<3} val_acc={acc:.4f}")
                if acc > best_acc:
                    best_acc, best_params, best_state = acc, {"lr": lr, "dropout": dp, "batch_size": bs}, state
    return best_state, best_params, best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_csv", required=True)
    ap.add_argument("--out_dir", default=str(config.MODELS_DIR))
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.features_csv)
    X = df[feature_names()].values.astype(np.float32)
    enc = LabelEncoder(); y = enc.fit_transform(df["emotion"].values)
    print("classes:", list(enc.classes_), " counts:", np.bincount(y).tolist())

    # 70 / 10 / 20 stratified split (report DR2)
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=a.seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.125, stratify=y_tv, random_state=a.seed)

    scaler = StandardScaler().fit(X_tr)                      # fit on train ONLY
    T = lambda arr: torch.tensor(scaler.transform(arr), dtype=torch.float32)
    Xtr, Xva, Xte = T(X_tr), T(X_va), T(X_te)
    ytr, yva, yte = (torch.tensor(v, dtype=torch.long) for v in (y_tr, y_va, y_te))
    joblib.dump(scaler, out / "scaler.joblib"); joblib.dump(enc, out / "label_encoder.joblib")

    grid = {"lr": [1e-3, 5e-4, 1e-4], "dropout": [0.2, 0.3, 0.5], "batch_size": [16, 32, 64]}
    state, params, val_acc = grid_search(Xtr, ytr, Xva, yva, grid, len(enc.classes_), device, a)
    print(f"best params {params}  val_acc={val_acc:.4f}")

    model = EmotionMLP(Xtr.shape[1], num_classes=len(enc.classes_), dropout=params["dropout"]).to(device)
    model.load_state_dict(state)
    print(f"TEST accuracy: {evaluate_model(model, Xte, yte, device):.4f}")
    model.eval()
    print(classification_report(yte.numpy(), model(Xte.to(device)).argmax(1).cpu().numpy(),
                                target_names=list(enc.classes_), zero_division=0))
    torch.save({"state_dict": state, "params": params, "classes": [str(c) for c in enc.classes_],
                "in_dim": int(Xtr.shape[1])}, out / "ck+_emotion_classifier_v1.pth")
    print("saved", out / "ck+_emotion_classifier_v1.pth")


if __name__ == "__main__":
    main()
