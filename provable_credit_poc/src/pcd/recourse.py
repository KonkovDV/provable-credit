"""Рекомендации клиенту «что сделать, чтобы получить одобрение» с гарантией оптимальности.

Модель-ансамбль деревьев кусочно-постоянна: между соседними порогами расщеплений PD не
меняется. Стоимость действия растёт с величиной изменения. Значит, оптимальное действие
всегда лежит на границе ячейки (на пороге) или совпадает с текущим значением, и полный перебор
порогов по изменяемым признакам даёт точный оптимум, а не эвристику. Если ни одна комбинация
не даёт одобрения, это доказательство отсутствия пути к одобрению в заданных границах.

Сравнение: типичная «подсказка по SHAP» -- взять главный изменяемый фактор риска и подтянуть
его до медианы одобренных клиентов -- без гарантии, что решение изменится.
"""
from __future__ import annotations

import numpy as np

ACTIONS = {
    # снизить утилизацию на 10 п.п. = 1 условная единица усилия
    "util": {"dir": -1, "unit": 0.10, "w": 1.0},
    # погасить часть долгов: -10 п.п. долговой нагрузки = 1 единица
    "debt_ratio": {"dir": -1, "unit": 0.10, "w": 1.0},
    # подтвердить дополнительный доход: +10% = 2 единицы, не более +30%
    "income": {"dir": 1, "unit": 0.10, "w": 2.0, "max_rel": 0.30},
    # закрыть неиспользуемую карту или кредит: 1 шт. = 0.5 единицы, не более 5 шт.
    "open_lines": {"dir": -1, "unit": 1.0, "w": 0.5, "max_steps": 5},
}
MAX_GRID = 600_000


def _candidates(f: str, x0: float, Tf: np.ndarray):
    if np.isnan(x0):
        return np.array([x0]), np.array([0.0])
    a = ACTIONS[f]
    if f in ("util", "debt_ratio"):
        vals = np.concatenate([[x0], Tf[(Tf >= 0) & (Tf < x0)][::-1]])
        cost = (x0 - vals) / a["unit"] * a["w"]
    elif f == "income":
        if x0 <= 0:
            return np.array([x0]), np.array([0.0])
        up = np.nextafter(Tf, np.inf)
        sel = (Tf >= x0) & (up <= x0 * (1 + a["max_rel"]))
        vals = np.concatenate([[x0], up[sel]])
        cost = (vals / x0 - 1) / a["unit"] * a["w"]
    else:  # open_lines
        lo = max(0.0, x0 - a["max_steps"])
        vals = np.arange(x0, lo - 0.5, -1.0)
        cost = (x0 - vals) * a["w"]
    return vals, cost


def _cost_of(f: str, x0: float, x1: float) -> float:
    a = ACTIONS[f]
    if np.isnan(x0) or x0 == x1:
        return 0.0
    if f == "income":
        return (x1 / x0 - 1) / a["unit"] * a["w"]
    return abs(x0 - x1) / a["unit"] * a["w"]


def optimal_recourse(x: np.ndarray, pd_fn, feature_names: list[str], T: list[np.ndarray],
                     tau: float) -> dict:
    lists = []
    for f in ACTIONS:
        j = feature_names.index(f)
        vals, cost = _candidates(f, x[j], T[j])
        lists.append([j, vals, cost])
    exact = True
    while np.prod([len(v) for _, v, _ in lists]) > MAX_GRID:  # страховка от взрыва сетки
        k = int(np.argmax([len(v) for _, v, _ in lists]))
        lists[k][1], lists[k][2] = lists[k][1][::2], lists[k][2][::2]
        exact = False
    idx = np.meshgrid(*[np.arange(len(v)) for _, v, _ in lists], indexing="ij")
    idx = [i.ravel() for i in idx]
    G = idx[0].size
    Xg = np.repeat(x[None, :], G, axis=0)
    cost = np.zeros(G)
    for (j, vals, c), ii in zip(lists, idx):
        Xg[:, j] = vals[ii]
        cost += c[ii]
    p = pd_fn(Xg)
    feas = p <= tau
    res = {"grid": int(G), "exact": exact, "pd0": float(p[0]), "pd_min": float(p.min())}
    if not feas.any():
        res.update(feasible=False)
        return res
    score = np.where(feas, cost + 1e-9 * p, np.inf)
    b = int(np.argmin(score))
    changes = {}
    for f, (j, vals, c), ii in zip(ACTIONS, lists, idx):
        if vals[ii[b]] != x[j] and not np.isnan(x[j]):
            changes[f] = (float(x[j]), float(vals[ii[b]]))
    res.update(feasible=True, cost=float(cost[b]), pd_new=float(p[b]), changes=changes)
    return res


def shap_tip(x: np.ndarray, contrib: np.ndarray, pd_fn, feature_names: list[str],
             approved_median: dict, tau: float) -> dict:
    d = len(feature_names)
    top_all = feature_names[int(np.argmax(contrib[:d]))]
    best_f, best_c = None, 0.0
    for f in ACTIONS:
        j = feature_names.index(f)
        if np.isnan(x[j]):
            continue
        if contrib[j] > best_c:
            best_f, best_c = f, contrib[j]
    out = {"top_factor": top_all, "top_factor_actionable": top_all in ACTIONS}
    if best_f is None:
        out.update(tip=None, flipped=False)
        return out
    j = feature_names.index(best_f)
    x0, target = x[j], approved_median[best_f]
    if best_f in ("util", "debt_ratio"):
        x1 = min(x0, target)
    elif best_f == "income":
        x1 = min(max(x0, target), x0 * (1 + ACTIONS["income"]["max_rel"]))
    else:
        x1 = min(x0, float(np.round(target)))
    x_new = x.copy()
    x_new[j] = x1
    p1 = float(pd_fn(x_new[None, :])[0])
    out.update(tip=best_f, from_value=float(x0), to_value=float(x1), pd_new=p1,
               flipped=bool(p1 <= tau), cost=_cost_of(best_f, x0, x1))
    return out


def fmt_change(f: str, a: float, b: float) -> str:
    if f == "util":
        return f"снизить утилизацию лимитов с {a:.0%} до {b:.0%}"
    if f == "debt_ratio":
        return f"снизить долговую нагрузку с {a:.0%} до {b:.0%} (частично погасить долги)"
    if f == "income":
        return f"подтвердить доход {b:,.0f} вместо {a:,.0f} в месяц (+{b / a - 1:.0%})".replace(",", " ")
    return f"закрыть неиспользуемые кредитные линии: {a:.0f} -> {b:.0f}"
