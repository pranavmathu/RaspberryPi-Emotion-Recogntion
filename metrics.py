from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def ccc(t: np.ndarray, p: np.ndarray, eps: float = 1e-8) -> float:
    mt, mp = t.mean(), p.mean()
    cov = ((t - mt) * (p - mp)).mean()
    return float(2 * cov / (t.var() + p.var() + (mt - mp) ** 2 + eps))


def mean_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean([ccc(y_true[:, k], y_pred[:, k]) for k in range(y_true.shape[1])]))


def combine(f1: float, c: float) -> float:
    return 0.5 * (f1 + c)
