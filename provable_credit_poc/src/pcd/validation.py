"""Пакет валидации в логике надзорных требований (845-П, руководство ЕЦБ по внутренним моделям).

Мастер-шкала (7 рейтинговых разрядов для недефолтных заёмщиков), калибровочные тесты по
разрядам (биномиальный и тест Джеффриса), концентрация (HHI), стабильность (PSI), манифест
воспроизводимости (сиды, хэши данных и моделей, версии пакетов).
"""
from __future__ import annotations

import platform
from importlib.metadata import version

import numpy as np
from scipy.stats import beta, binom

CUTS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)  # границы PD семи разрядов


def master_scale(pd: np.ndarray, y: np.ndarray, cuts=CUTS) -> list[dict]:
    g = np.digitize(pd, cuts)
    edges = (0.0,) + tuple(cuts) + (1.0,)
    rows = []
    for k in range(len(cuts) + 1):
        m = g == k
        N, D = int(m.sum()), int(y[m].sum()) if m.any() else 0
        pd_bar = float(pd[m].mean()) if N else float("nan")
        rows.append({
            "grade": k + 1, "pd_from": edges[k], "pd_to": edges[k + 1], "n": N,
            "share": N / len(pd), "defaults": D, "dr": D / N if N else float("nan"),
            "pd_mean": pd_bar,
            # H0: PD не занижена. Малое p -- фактический уровень дефолтов выше прогноза.
            "p_binomial": float(binom.sf(D - 1, N, pd_bar)) if N else float("nan"),
            "p_jeffreys": float(beta.cdf(pd_bar, D + 0.5, N - D + 0.5)) if N else float("nan"),
        })
    return rows


def hhi(rows) -> float:
    return float(sum(r["share"] ** 2 for r in rows))


def psi(a: np.ndarray, b: np.ndarray, cuts=CUTS) -> float:
    ga, gb = np.digitize(a, cuts), np.digitize(b, cuts)
    k = len(cuts) + 1
    pa = np.bincount(ga, minlength=k) / len(a) + 1e-6
    pb = np.bincount(gb, minlength=k) / len(b) + 1e-6
    return float(np.sum((pa - pb) * np.log(pa / pb)))


def manifest(data_sha256: str, seeds: dict, sizes: dict, model_hashes: dict) -> dict:
    pk = {}
    for p in ("numpy", "pandas", "scikit-learn", "lightgbm", "scipy", "optbinning", "ortools"):
        try:
            pk[p] = version(p)
        except Exception:  # noqa: BLE001
            pk[p] = "n/a"
    return {"python": platform.python_version(), "packages": pk, "data_sha256": data_sha256,
            "seeds": seeds, "sizes": sizes, "model_sha256": model_hashes}
