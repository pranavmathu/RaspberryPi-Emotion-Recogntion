"""Train the dual-head AU model with Co-Teaching (report, Chapter 7 pseudocode A).

Two identical networks; each selects its small-loss ("clean") samples and the
*other* network is updated on them. Best Model_A (by 0.5*(macroF1 + meanCCC)) is saved.

  python -m au_detection.train_coteaching --labels_csv data/disfa_processed/labels.csv \
      --data_root data/disfa_processed
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from common.constants import AU_NAMES, IMG_SIZE
from .dataset import AUDataset, split_dataframe
from .losses import AULoss
from .metrics import combine, macro_f1, mean_ccc
from .model import DualHeadAUNet


def compute_remember_rate(epoch: int, warmup_epochs: int, max_forget: float) -> float:
    """epoch is 1-indexed; forget rate ramps linearly 0 -> max_forget over warmup."""
    return 1.0 - max_forget * min((epoch - 1) / max(1, warmup_epochs), 1.0)


@torch.no_grad()
def evaluate(model, loader, device, thr: float = 0.5) -> dict:
    model.eval()
    P, I, YP, YI = [], [], [], []
    for x, yp, yi in loader:
        logits, inten = model(x.to(device))
        P.append(torch.sigmoid(logits).cpu().numpy())
        I.append(inten.cpu().numpy())
        YP.append(yp.numpy())
        YI.append(yi.numpy())
    P, I, YP, YI = map(np.concatenate, (P, I, YP, YI))
    f1, c = macro_f1(YP, (P >= thr).astype(int)), mean_ccc(YI, I)
    return {"f1": f1, "ccc": c, "score": combine(f1, c)}


def train_epoch(model_a, model_b, loader, crit, opt_a, opt_b, remember_rate, device):
    model_a.train(); model_b.train()
    tot_a = tot_b = 0.0
    for images, y_p, y_i in tqdm(loader, leave=False):
        images, y_p, y_i = images.to(device), y_p.to(device), y_i.to(device)
        pl_a, ip_a = model_a(images)
        pl_b, ip_b = model_b(images)
        loss_a = crit(pl_a, ip_a, y_p, y_i, per_sample=True)
        loss_b = crit(pl_b, ip_b, y_p, y_i, per_sample=True)

        k = max(1, int(math.floor(remember_rate * images.size(0))))
        idx_a = torch.argsort(loss_b.detach())[:k]   # chosen by B -> update A
        idx_b = torch.argsort(loss_a.detach())[:k]   # chosen by A -> update B
        clean_a, clean_b = loss_a[idx_a].mean(), loss_b[idx_b].mean()

        opt_a.zero_grad(); clean_a.backward(); opt_a.step()
        opt_b.zero_grad(); clean_b.backward(); opt_b.step()
        tot_a += clean_a.item(); tot_b += clean_b.item()
    return tot_a / len(loader), tot_b / len(loader)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", default=str(config.MODELS_DIR))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--max_forget_rate", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_pretrained", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(a.device)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.labels_csv)
    tr_df, va_df, te_df = split_dataframe(df, seed=a.seed)
    print(f"samples  train={len(tr_df)}  val={len(va_df)}  test={len(te_df)}")
    for name, d in (("train", tr_df), ("val", va_df), ("test", te_df)):
        d.to_csv(out / f"au_split_{name}.csv", index=False)

    mk = lambda d, train: DataLoader(
        AUDataset(d, a.data_root, train), batch_size=a.batch_size, shuffle=train,
        num_workers=a.num_workers, drop_last=train, pin_memory=device.type == "cuda")
    tr_ld, va_ld, te_ld = mk(tr_df, True), mk(va_df, False), mk(te_df, False)

    model_a = DualHeadAUNet(pretrained=not a.no_pretrained).to(device)
    model_b = DualHeadAUNet(pretrained=not a.no_pretrained).to(device)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    crit = AULoss()

    best, history, ckpt_path = -float("inf"), [], out / "M1_best.pth"
    for epoch in range(1, a.epochs + 1):
        rr = compute_remember_rate(epoch, a.warmup_epochs, a.max_forget_rate)
        la, lb = train_epoch(model_a, model_b, tr_ld, crit, opt_a, opt_b, rr, device)
        m = evaluate(model_a, va_ld, device)
        history.append({"epoch": epoch, "remember_rate": rr, "loss_a": la, "loss_b": lb, **m})
        print(f"epoch {epoch:02d} rr={rr:.2f} lossA={la:.4f} lossB={lb:.4f} "
              f"val F1={m['f1']:.4f} CCC={m['ccc']:.4f} score={m['score']:.4f}")
        if m["score"] > best:
            best = m["score"]
            torch.save({"state_dict": model_a.state_dict(), "au_names": AU_NAMES,
                        "img_size": IMG_SIZE, "epoch": epoch, "val": m}, ckpt_path)
            print(f"  saved {ckpt_path}")

    model_a.load_state_dict(torch.load(ckpt_path, map_location=device)["state_dict"])
    test = evaluate(model_a, te_ld, device)
    print(f"TEST  F1={test['f1']:.4f}  CCC={test['ccc']:.4f}")
    (out / "au_results.json").write_text(json.dumps({"history": history, "test": test}, indent=2))


if __name__ == "__main__":
    main()
