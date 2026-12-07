"""Метрики качества с бутстрэп-интервалами (парные сравнения моделей)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def gini(y, p) -> float:
    return 2.0 * roc_auc_score(y, p) - 1.0


def ks(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ece(y, p, bins: int = 10) -> float:
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def summary(y, p_raw, p_cal) -> dict:
    return {
        "gini": gini(y, p_raw),
        "auc": float(roc_auc_score(y, p_raw)),
        "ks": ks(y, p_raw),
        "brier": float(brier_score_loss(y, p_cal)),
        "logloss": float(log_loss(y, np.clip(p_cal, 1e-6, 1 - 1e-6))),
        "ece": ece(y, p_cal),
    }


def bootstrap_gini(y, preds: dict, reference: str, n: int = 500, seed: int = 0) -> dict:
    """95% ДИ для Gini каждой модели и для разности с эталонной моделью (парный бутстрэп)."""
    rng = np.random.default_rng(seed)
    names = list(preds)
    N = len(y)
    G = {k: [] for k in names}
    for _ in range(n):
        idx = rng.integers(0, N, N)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for k in names:
            G[k].append(gini(yy, preds[k][idx]))
    out = {}
    ref = np.array(G[reference])
    for k in names:
        g = np.array(G[k])
        d = g - ref
        out[k] = {
            "gini_ci": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
            "delta_vs_ref": float(d.mean()),
            "delta_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_delta_le_0": float((d <= 0).mean()),
        }
    return out
