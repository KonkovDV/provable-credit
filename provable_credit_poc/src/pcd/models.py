"""Лестница моделей: оптимальный скоркард -> монотонный бустинг -> свободный бустинг."""
from __future__ import annotations

import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from optbinning import BinningProcess, Scorecard
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

LGB_BASE = dict(
    objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=200,
    feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    max_bin=63, metric="auc", verbose=-1, num_threads=4, deterministic=True,
    force_row_wise=True,
)


def train_lgb(Xtr, ytr, Xva, yva, monotone: list[int] | None, seed: int = 0,
              max_rounds: int = 4000) -> lgb.Booster:
    params = dict(LGB_BASE, seed=seed, bagging_seed=seed, feature_fraction_seed=seed,
                  data_random_seed=seed)
    if monotone is not None:
        params.update(monotone_constraints=monotone,
                      monotone_constraints_method="intermediate")
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(150, verbose=False)])


def booster_hash(b: lgb.Booster) -> str:
    return hashlib.sha256(b.model_to_string().encode()).hexdigest()


def train_scorecard(Xtr: pd.DataFrame, ytr: np.ndarray, monotone: dict) -> Scorecard:
    """Классический скоркард: оптимальная монотонная категоризация (CP-SAT) + WoE + логрегрессия."""
    trend = {f: ("ascending" if s == 1 else "descending" if s == -1 else "auto")
             for f, s in monotone.items()}
    fit_params = {f: {"monotonic_trend": trend[f], "max_n_bins": 8, "min_bin_size": 0.02}
                  for f in Xtr.columns}
    bp = BinningProcess(variable_names=list(Xtr.columns), binning_fit_params=fit_params)
    sc = Scorecard(binning_process=bp,
                   estimator=LogisticRegression(C=1.0, max_iter=2000),
                   scaling_method="pdo_odds",
                   scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600})
    sc.fit(Xtr, ytr)
    return sc


def fit_isotonic(p: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    """Монотонная калибровка: сохраняет порядок, поэтому сохраняет и сертификат монотонности."""
    iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip", increasing=True)
    iso.fit(p, y)
    return iso


class PDModel:
    """Единый интерфейс: сырые скоры -> откалиброванная PD."""

    def __init__(self, name: str, raw_fn, iso: IsotonicRegression | None = None):
        self.name, self.raw_fn, self.iso = name, raw_fn, iso

    def raw(self, X) -> np.ndarray:
        return self.raw_fn(X)

    def pd(self, X) -> np.ndarray:
        r = self.raw(X)
        return self.iso.predict(r) if self.iso is not None else r
