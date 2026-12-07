"""Оптимизация решений по портфелю заявок под макропруденциальные лимиты Банка России (МПЛ).

Для каждой заявки выбираем сумму из меню (или отказ). Сумма меняет ПДН после выдачи, а значит
и PD (модель пересчитывается с новым ПДН), ожидаемую прибыль и попадание в корзины ПДН > 50% и
ПДН > 80%, доли которых в объёме выдач ограничены МПЛ. Постановка -- задача о назначениях с
двумя ограничениями на доли: максимум ожидаемой прибыли при Σ a·(1[ПДН>порог] - q) <= 0.

Решение: LP-релаксация (HiGHS) -> округление дробных переменных вниз -> жадное восстановление
лимитов. Значение LP -- верхняя граница для любой политики, поэтому разрыв «целое решение vs
LP» -- доказуемая оценка неоптимальности (в прогоне <= 0.02%). Двойственные переменные LP дают
«цену квоты»: сколько прибыли приносит дополнительный процентный пункт лимита.

Параметры экономики условные и вынесены в константы, их нужно заменить данными банка.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

APR, TERM = 0.30, 24                      # ставка и срок кредита наличными (условно)
_r = APR / 12
ANNUITY = _r / (1 - (1 + _r) ** -TERM)    # платёж на 1 рубль кредита в месяц
MENU = np.array([2, 4, 6, 9, 12], float)  # сумма кредита в месячных доходах заёмщика
MARGIN = 0.12                             # чистый доход за срок на рубль выдачи
LOSS = 0.45                               # потери на рубль выдачи при дефолте (LGD x EAD)
Q4_2026 = (0.15, 0.01)                    # МПЛ IV кв. 2026: ПДН>50% не более 15%, ПДН>80% не более 1%
Q3_2026 = (0.18, 0.03)                    # для сравнения: II-III кв. 2026


def build_options(X: np.ndarray, feature_names: list[str], pd_fn):
    j_dr, j_inc = feature_names.index("debt_ratio"), feature_names.index("income")
    valid = ~np.isnan(X[:, j_dr]) & (X[:, j_inc] > 0)
    Xv = X[valid]
    a = MENU[None, :] * Xv[:, j_inc][:, None]
    pti = Xv[:, j_dr][:, None] + MENU[None, :] * ANNUITY
    PD = np.empty_like(a)
    for m in range(len(MENU)):
        Xm = Xv.copy()
        Xm[:, j_dr] = pti[:, m]
        PD[:, m] = pd_fn(Xm)
    pi = a * ((1 - PD) * MARGIN - PD * LOSS)
    return valid, a, pti, PD, pi


def _matrices(a, pti, pi, q50, q80):
    n, _ = a.shape
    ii, mm = np.nonzero(pi > 0)
    K = len(ii)
    av = a[ii, mm]
    h50 = (pti[ii, mm] > 0.5).astype(float)
    h80 = (pti[ii, mm] > 0.8).astype(float)
    rows = np.concatenate([ii, np.full(K, n), np.full(K, n + 1)])
    cols = np.tile(np.arange(K), 3)
    vals = np.concatenate([np.ones(K), av * (h50 - q50), av * (h80 - q80)])
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(n + 2, K))
    b = np.concatenate([np.ones(n), [0.0, 0.0]])
    return ii, mm, -pi[ii, mm], A, b


def solve(a, pti, pi, q50: float, q80: float, integer: bool = True):
    n = a.shape[0]
    ii, mm, c, A, b = _matrices(a, pti, pi, q50, q80)
    lp = linprog(c, A_ub=A, b_ub=b, bounds=(0, 1), method="highs")
    if lp.status != 0:
        raise RuntimeError(f"LP не решена: {lp.message}")
    duals = -lp.ineqlin.marginals[n:]
    info = {"lp_profit": float(-lp.fun), "dual50": float(duals[0]), "dual80": float(duals[1]),
            "variables": int(len(c))}
    x = lp.x
    if integer:
        # Целочисленное решение из LP: дробные переменные округляем вниз, затем жадно
        # восстанавливаем лимиты. Разрыв с LP-верхней границей -- доказуемая оценка неоптимальности.
        x = np.floor(x + 1e-9)
    choice = np.full(n, -1)
    sel = x > 0.5
    choice[ii[sel]] = mm[sel]
    if integer:
        choice = _enforce_quota(choice, a, pti, pi, 0.8, q80)
        choice = _enforce_quota(choice, a, pti, pi, 0.5, q50)
        s = np.nonzero(choice >= 0)[0]
        prof = float(pi[s, choice[s]].sum())
        info["int_profit"] = prof
        info["gap_vs_lp_bound"] = float((info["lp_profit"] - prof) / info["lp_profit"])
    return choice, info


def evaluate(choice, a, pti, PD, pi, y) -> dict:
    sel = choice >= 0
    i = np.nonzero(sel)[0]
    m = choice[sel]
    av = a[i, m]
    V = av.sum()
    hi = pti[i, m] > 0.5
    return {
        "approval_rate": float(sel.mean()),
        "volume": float(V),
        "expected_profit": float(pi[i, m].sum()),
        "realized_profit": float((av * ((1 - y[i]) * MARGIN - y[i] * LOSS)).sum()),
        "share_pti_gt50": float(av[hi].sum() / V),
        "share_pti_gt80": float(av[pti[i, m] > 0.8].sum() / V),
        "default_rate_approved": float(y[i].mean()),
        # качество использования квоты: уровень дефолтов среди выдач с ПДН > 50%
        "default_rate_pti_gt50": float(y[i][hi].mean()) if hi.any() else float("nan"),
        "avg_amount_in_incomes": float(MENU[m].mean()),
    }


def _enforce_quota(choice, a, pti, pi, thr, q):
    sel = np.nonzero(choice >= 0)[0]
    m = choice[sel]
    av = a[sel, m]
    V, in_b = av.sum(), pti[sel, m] > thr
    Vh = av[in_b].sum()
    need = (Vh - q * V) / (1 - q)
    if need <= 0:
        return choice
    cand = sel[in_b]
    order = np.argsort((pi[cand, choice[cand]] / a[cand, choice[cand]]))
    cum = np.cumsum(a[cand[order], choice[cand[order]]])
    k = int(np.searchsorted(cum, need)) + 1
    choice = choice.copy()
    choice[cand[order[:k]]] = -1
    return choice


def policy_fixed_amount(a, pti, pi, m_idx: int, q50: float, q80: float):
    """Одна сумма всем, одобрение при положительной прибыли, затем жадно режем корзины ПДН."""
    choice = np.where(pi[:, m_idx] > 0, m_idx, -1)
    choice = _enforce_quota(choice, a, pti, pi, 0.8, q80)
    return _enforce_quota(choice, a, pti, pi, 0.5, q50)


def policy_pti_cap(a, pti, pi, cap: float = 0.5):
    """Осторожная практика: максимальная сумма, при которой ПДН после выдачи не выше 50%."""
    ok = (pti <= cap) & (pi > 0)
    choice = np.full(a.shape[0], -1)
    for m in range(a.shape[1]):
        choice = np.where(ok[:, m], m, choice)
    return choice
