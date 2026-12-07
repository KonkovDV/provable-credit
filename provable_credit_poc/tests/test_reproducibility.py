"""Воспроизводимость: одинаковый сид -> побайтно одинаковая модель (руководство ЕЦБ, п. 59)."""
import numpy as np
import pandas as pd

from pcd import models as MD


def test_same_seed_same_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3000, 4)), columns=list("abcd"))
    y = (rng.random(3000) < 1 / (1 + np.exp(-(X["a"] - 0.5 * X["b"])))).astype(int).to_numpy()
    Xtr, Xva, ytr, yva = X[:2000], X[2000:], y[:2000], y[2000:]
    h1 = MD.booster_hash(MD.train_lgb(Xtr, ytr, Xva, yva, [1, -1, 0, 0], seed=7, max_rounds=200))
    h2 = MD.booster_hash(MD.train_lgb(Xtr, ytr, Xva, yva, [1, -1, 0, 0], seed=7, max_rounds=200))
    assert h1 == h2
