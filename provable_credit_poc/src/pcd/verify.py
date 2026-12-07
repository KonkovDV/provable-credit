"""Формальная проверка монотонности (экономической логики) моделей.

1. Сертификат для ансамбля деревьев. Каждый лист дерева -- это «коробка» в пространстве
   признаков (произведение интервалов, плюс флаг допуска пропуска NaN). Дерево монотонно по
   признаку j тогда и только тогда, когда не существует пары листьев A, B, совместимых по всем
   остальным признакам, у которых интервал A по j лежит левее интервала B, а значение в A больше
   (для возрастающей связи). Проверка точная: перебор всех пар листьев. Если монотонно каждое
   дерево, то монотонна и их сумма, а значит и вся модель на всей области определения, а не
   только на тестовой выборке. Изотоническая калибровка монотонна и сертификат не ломает.

2. Поиск контрпримеров на реальных заявителях. Модель кусочно-постоянна по признаку j между
   порогами расщеплений, поэтому значение в одной точке каждой ячейки даёт точную одномерную
   функцию «PD от признака j» при фиксированных остальных признаках заявителя.

3. Скоркард аддитивен (логит = сумма баллов по признакам), поэтому монотонность по признаку
   проверяется одной строкой на сетке значений этого признака -- тоже точный сертификат.
"""
from __future__ import annotations

import numpy as np

INT_FEATURES = {"age", "dpd30", "dpd60", "dpd90", "open_lines", "re_lines", "dependents"}
DOMAIN = {  # реалистичная область для поиска контрпримеров
    "util": (0.0, 2.0), "age": (18, 90), "dpd30": (0, 10), "dpd60": (0, 10),
    "dpd90": (0, 10), "debt_ratio": (0.0, 3.0), "income": (500.0, 30000.0),
}


def _leaf_boxes(node: dict, d: int):
    los, his, nans, vals = [], [], [], []

    def rec(n, lo, hi, nan):
        if "leaf_value" in n:
            los.append(lo); his.append(hi); nans.append(nan); vals.append(n["leaf_value"])
            return
        if n.get("decision_type", "<=") != "<=":
            raise ValueError("ожидались только числовые расщепления")
        k, t = n["split_feature"], float(n["threshold"])
        mt = n.get("missing_type", "None")
        if mt == "Zero":
            raise ValueError("zero_as_missing не поддерживается сертификатом")
        nan_left = bool(n.get("default_left", True)) if mt == "NaN" else (0.0 <= t)
        lo_l, hi_l, nan_l = lo.copy(), hi.copy(), nan.copy()
        hi_l[k] = min(hi_l[k], t); nan_l[k] = nan_l[k] and nan_left
        rec(n["left_child"], lo_l, hi_l, nan_l)
        lo_r, hi_r, nan_r = lo.copy(), hi.copy(), nan.copy()
        lo_r[k] = max(lo_r[k], t); nan_r[k] = nan_r[k] and (not nan_left)
        rec(n["right_child"], lo_r, hi_r, nan_r)

    rec(node, np.full(d, -np.inf), np.full(d, np.inf), np.ones(d, bool))
    return np.array(los), np.array(his), np.array(nans), np.array(vals, dtype=float)


def _tree_violations(LO, HI, NAN, V, j: int, s: int, tol: float):
    L = len(V)
    if L <= 1:
        return 0, 0.0
    compat = np.ones((L, L), bool)
    for k in range(LO.shape[1]):
        if k == j:
            continue
        ov = np.maximum(LO[:, None, k], LO[None, :, k]) < np.minimum(HI[:, None, k], HI[None, :, k])
        compat &= ov | (NAN[:, None, k] & NAN[None, :, k])
    nonempty = LO[:, j] < HI[:, j]
    below = (HI[:, None, j] <= LO[None, :, j]) & nonempty[:, None] & nonempty[None, :]
    gap = s * (V[:, None] - V[None, :])  # >0 -- нарушение
    viol = compat & below & (gap > tol)
    return int(viol.sum()), float(gap[viol].max()) if viol.any() else 0.0


def certify_trees(booster, feature_names: list[str], directions: dict, tol: float = 1e-12) -> dict:
    """Точная проверка каждого дерева. Возвращает сертификат по каждому признаку."""
    dump = booster.dump_model()
    d = len(feature_names)
    res = {f: {"direction": int(directions[f]), "trees": 0, "trees_violating": 0,
               "violating_leaf_pairs": 0, "max_leaf_gap": 0.0}
           for f in feature_names if directions.get(f, 0) != 0}
    for t in dump["tree_info"]:
        LO, HI, NAN, V = _leaf_boxes(t["tree_structure"], d)
        for f in res:
            j = feature_names.index(f)
            n_v, g = _tree_violations(LO, HI, NAN, V, j, directions[f], tol)
            r = res[f]
            r["trees"] += 1
            r["violating_leaf_pairs"] += n_v
            r["trees_violating"] += int(n_v > 0)
            r["max_leaf_gap"] = max(r["max_leaf_gap"], g)
    for f, r in res.items():
        r["certified_monotone"] = r["violating_leaf_pairs"] == 0
    return res


def thresholds(booster, d: int) -> list[np.ndarray]:
    dump = booster.dump_model()
    T = [set() for _ in range(d)]

    def walk(n):
        if "leaf_value" in n:
            return
        T[n["split_feature"]].add(float(n["threshold"]))
        walk(n["left_child"]); walk(n["right_child"])

    for t in dump["tree_info"]:
        walk(t["tree_structure"])
    return [np.array(sorted(s)) for s in T]


def _grid(feature: str, T: np.ndarray) -> np.ndarray:
    lo, hi = DOMAIN[feature]
    if feature in INT_FEATURES:
        return np.arange(lo, hi + 1, dtype=float)
    pts = T[(T >= lo) & (T <= hi)]
    return np.unique(np.concatenate([[lo], pts, [hi]]))


def counterexamples(predict_fn, X: np.ndarray, feature_names: list[str], directions: dict,
                    T: list[np.ndarray], tol: float = 1e-6, top: int = 3) -> dict:
    """Для каждого заявителя строим точную функцию PD(x_j) и ищем нарушения логики."""
    out = {}
    n = X.shape[0]
    for f, s in directions.items():
        if s == 0 or f not in DOMAIN:
            continue
        j = feature_names.index(f)
        pts = _grid(f, T[j])
        m = len(pts)
        Xr = np.repeat(X, m, axis=0)
        Xr[:, j] = np.tile(pts, n)
        p = predict_fn(Xr).reshape(n, m)
        q = s * p
        cm = np.maximum.accumulate(q, axis=1)
        drop = cm - q
        gap = drop.max(axis=1)
        viol = gap > tol
        worst = []
        for i in np.argsort(-gap)[:top]:
            if gap[i] <= tol:
                break
            k = int(np.argmax(drop[i]))
            a = int(np.argmax(q[i, :k + 1]))
            worst.append({"row": int(i), "from_value": float(pts[a]), "to_value": float(pts[k]),
                          "pd_from": float(p[i, a]), "pd_to": float(p[i, k])})
        # любые развороты > tol (даже на 1e-6) завышают картину: отдельно считаем значимые
        out[f] = {"direction": int(s), "grid_points": int(m), "applicants": int(n),
                  "share_with_violation": float(viol.mean()),
                  "share_reversal_gt_1pp": float((gap > 0.01).mean()),
                  "share_reversal_gt_5pp": float((gap > 0.05).mean()),
                  "max_pd_reversal": float(gap.max()), "worst": worst}
    return out


def certify_additive(score_fn, X_ref: np.ndarray, feature_names: list[str], directions: dict,
                     grids: dict) -> dict:
    """Скоркард аддитивен: монотонность по признаку проверяется на одной опорной строке."""
    out = {}
    for f, s in directions.items():
        if s == 0:
            continue
        j = feature_names.index(f)
        pts = grids[f]
        Xr = np.repeat(X_ref[None, :], len(pts), axis=0)
        Xr[:, j] = pts
        p = score_fn(Xr)
        q = s * p
        rev = float((np.maximum.accumulate(q) - q).max())
        out[f] = {"direction": int(s), "grid_points": int(len(pts)),
                  "certified_monotone": rev <= 1e-12, "max_reversal": rev}
    return out
