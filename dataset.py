"""Dataset over labels.csv produced by tools/prepare_disfa.py."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from common.constants import AU_NAMES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

PRES_COLS = [f"{a}_presence" for a in AU_NAMES]
INT_COLS = [f"{a}_intensity" for a in AU_NAMES]


def split_dataframe(df: pd.DataFrame, train: float = 0.7, val: float = 0.1,
                    seed: int = 42, by_subject: bool = True) -> Tuple[pd.DataFrame, ...]:
    """70/10/20 split (report DR2). Subject-wise when possible to avoid identity leakage."""
    rng = np.random.RandomState(seed)
    if by_subject and "subject" in df.columns and df["subject"].nunique() >= 3:
        subs = df["subject"].unique()
        rng.shuffle(subs)
        n = len(subs)
        n_val = max(1, int(round(val * n)))
        n_train = min(int(round(train * n)), n - n_val - 1)
        tr, va = set(subs[:n_train]), set(subs[n_train:n_train + n_val])
        m_tr, m_va = df["subject"].isin(tr), df["subject"].isin(va)
        return df[m_tr], df[m_va], df[~m_tr & ~m_va]
    idx = rng.permutation(len(df))
    n_tr, n_va = int(train * len(df)), int(val * len(df))
    return df.iloc[idx[:n_tr]], df.iloc[idx[n_tr:n_tr + n_va]], df.iloc[idx[n_tr + n_va:]]


class AUDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: str, train: bool):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.paths = self.df["image_path"].tolist()
        self.pres = self.df[PRES_COLS].values.astype(np.float32)
        self.inten = self.df[INT_COLS].values.astype(np.float32)
        aug = [T.RandomHorizontalFlip(),
               T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)] if train else []
        self.tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), *aug, T.ToTensor(),
                             T.Normalize(IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist())])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        return self.tf(img), torch.from_numpy(self.pres[i]), torch.from_numpy(self.inten[i])
