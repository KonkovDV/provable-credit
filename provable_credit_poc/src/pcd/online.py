"""Онлайн-распределение квоты МПЛ: цена квоты на каждой заявке и гарантия соблюдения лимитов.

В реальном конвейере заявки приходят по одной, а соблюдение МПЛ проверяется по итогам
квартала. Офлайн-оптимум (portfolio.solve) знает весь квартал заранее: это верхняя граница,
недостижимая на практике. Здесь реализуемая политика.

1. Цена квоты λ_k, двойственная переменная ограничения «доля корзины k в объёме <= q_k».
   Для заявки выбирается вариант с максимумом π - Σ_k λ_k · c_k, где c_k = a · (1[корзина k] - q_k).
   Выдача в корзину с высоким ПДН платит за квоту, выдача с низким ПДН квоту создаёт.
2. λ стартует с двойственных цен прошлого квартала (тёплый старт) и после каждой заявки
   сдвигается двойственным субградиентным шагом. Это dual mirror descent с евклидовой функцией
   (Balseiro, Lu, Mirrokni, ICML 2020): λ_k <- max(0, λ_k + η_k · c_k / ā). Шаг считается по
   варианту, который политика хотела выбрать: цена реагирует на спрос, а не только на то, что
   пропустила защита. Квота расходуется быстрее плана -> цена растёт, медленнее -> падает.
3. Гарантия соблюдения (prefix guard). Вариант допустим, только если после выдачи доля каждой
   корзины в накопленном объёме квартала не выше лимита: S_k + c_k <= 0, где S_k = V_k - q_k·V.
   Инвариант S_k <= 0 держится на каждом шаге, значит и в конце квартала. Лимит соблюдается
   при любом порядке и составе заявок детерминированно, а не «в среднем».
   Отказ и выдачи вне ограниченных корзин допустимы всегда, потому что c_k <= 0.

С чем сравниваем:
- ПДН-кэп 50%: квота не используется;
- FCFS: квота расходуется в порядке очереди, вариант с максимальной прибылью, если пускает защита;
- статическая цена прошлого квартала;
- адаптивная цена с тёплым и холодным стартом;
- офлайн-оптимум задним числом как верхняя граница.
"""
from __future__ import annotations

import numpy as np

from . import portfolio as PF

THRESHOLDS = (0.5, 0.8)


def consumption(a: np.ndarray, pti: np.ndarray, q) -> np.ndarray:
    """c[k, i, m] = a · (1[ПДН варианта > порога k] - q_k): расход квоты k вариантом m заявки i."""
    return np.stack([a * ((pti > t).astype(float) - qk) for t, qk in zip(THRESHOLDS, q)])


def _option_lists(a, pi, C):
    """Для скорости: по каждой заявке список прибыльных вариантов (π, m, a, c_0..c_{K-1})."""
    K = C.shape[0]
    out = []
    A, P = a.tolist(), pi.tolist()
    Cl = [C[k].tolist() for k in range(K)]
    for i in range(a.shape[0]):
        row = []
        for m in range(a.shape[1]):
            p = P[i][m]
            if p > 0:
                row.append((p, m, A[i][m], tuple(Cl[k][i][m] for k in range(K))))
        out.append(row)
    return out


def run_policy(opts, n: int, K: int, order, lam0=None, eta=None, adapt=False, guard=True,
               myopic=False, abar=1.0, trace_every: int = 0):
    """Один проход квартала по заявкам в порядке order.

    opts -- результат _option_lists; myopic=True игнорирует цену квоты (FCFS).
    Возвращает выбор по заявкам (индекс варианта или -1), число случаев, когда защита не
    пропустила желаемый вариант, финальные цены и (опционально) траекторию цены и долей.
    """
    lam = [0.0] * K if lam0 is None else [float(v) for v in lam0]
    eta = [0.0] * K if eta is None else [float(v) for v in eta]
    S = [0.0] * K                  # S_k = V_k - q_k V; инвариант защиты: S_k <= 0
    choice = np.full(n, -1, dtype=np.int64)
    blocked = 0
    trace = []
    for t, i in enumerate(order):
        row = opts[i]
        if row:
            best_s, best = 0.0, None
            for opt in row:
                s = opt[0] if myopic else opt[0] - sum(l * c for l, c in zip(lam, opt[3]))
                if s > best_s:
                    best_s, best = s, opt
            chosen = None
            if best is not None:
                if not guard or all(S[k] + best[3][k] <= 1e-9 for k in range(K)):
                    chosen = best
                else:
                    blocked += 1
                    ranked = sorted(
                        ((o[0] if myopic else o[0] - sum(l * c for l, c in zip(lam, o[3])), o)
                         for o in row), key=lambda z: -z[0])
                    for s, o in ranked:
                        if s <= 0:
                            break
                        if all(S[k] + o[3][k] <= 1e-9 for k in range(K)):
                            chosen = o
                            break
            if chosen is not None:
                choice[i] = chosen[1]
                for k in range(K):
                    S[k] += chosen[3][k]
            if adapt and best is not None:
                for k in range(K):
                    lam[k] = max(0.0, lam[k] + eta[k] * best[3][k] / abar)
        if trace_every and t % trace_every == 0:
            trace.append((t, list(lam), list(S)))
    return choice, blocked, lam, trace


def evaluate(choice, a, pti, PD, pi, y, q) -> dict:
    sel = choice >= 0
    if not sel.any():
        return {"approval_rate": 0.0, "volume": 0.0, "expected_profit": 0.0, "realized_profit": 0.0,
                "share_pti_gt50": 0.0, "share_pti_gt80": 0.0, "compliant": True}
    r = PF.evaluate(choice, a, pti, PD, pi, y)
    r["compliant"] = bool(r["share_pti_gt50"] <= q[0] + 1e-9 and r["share_pti_gt80"] <= q[1] + 1e-9)
    return r


def demand_wave_order(rng, high_demand: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Порядок с волной спроса: заявители, чей самый прибыльный вариант в корзине ПДН>50%,
    приходят раньше (ключ сортировки у них сжат к началу квартала)."""
    key = rng.random(len(high_demand))
    key[high_demand] *= strength
    return np.argsort(key, kind="stable")


def summarize(runs: list[dict], ub: float) -> dict:
    """Среднее и разброс по перестановкам; прибыль -- в долях верхней границы (LP задним числом)."""
    exp = np.array([r["expected_profit"] for r in runs])
    rea = np.array([r["realized_profit"] for r in runs])
    out = {
        "runs": len(runs),
        "expected_profit_mean": float(exp.mean()), "expected_profit_std": float(exp.std(ddof=1)) if len(runs) > 1 else 0.0,
        "pct_of_hindsight_lp_mean": float((exp / ub).mean()),
        "pct_of_hindsight_lp_min": float((exp / ub).min()),
        "realized_profit_mean": float(rea.mean()),
        "compliance_rate": float(np.mean([r["compliant"] for r in runs])),
        "share_pti_gt50_max": float(max(r["share_pti_gt50"] for r in runs)),
        "share_pti_gt80_max": float(max(r["share_pti_gt80"] for r in runs)),
        "approval_rate_mean": float(np.mean([r["approval_rate"] for r in runs])),
    }
    dr = [v for v in (r.get("default_rate_pti_gt50") for r in runs) if isinstance(v, float) and v == v]
    out["default_rate_pti_gt50_mean"] = float(np.mean(dr)) if dr else None
    for key in ("blocked_share", "final_lambda50", "final_lambda80"):
        if key in runs[0]:
            out[key + "_mean"] = float(np.mean([r[key] for r in runs]))
    return out


def experiment(a, pti_A, pti_B, PD, pi, y, idx_A, idx_B, q_A, q_B, n_perm: int = 20,
               eta0: float | None = None, wave: bool = False, seed: int = 0,
               eta_grid=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2), keep_trace: bool = False) -> dict:
    """Квартал A (прошлый) даёт цены λ0 и шаг η, квартал B (новый) -- оценка политик.

    pti_A / pti_B -- регуляторный ПДН вариантов в режимах кварталов A и B (смена правил
    расчёта дохода меняет только корзины, но не риск). q_A / q_B -- лимиты кварталов.
    """
    rng = np.random.default_rng(seed)
    K = 2
    aA, aB = a[idx_A], a[idx_B]
    piA, piB = pi[idx_A], pi[idx_B]
    ptiA, ptiB = pti_A[idx_A], pti_B[idx_B]
    PDB, yB = PD[idx_B], y[idx_B]
    # цены прошлого квартала: двойственные переменные офлайн-задачи квартала A
    _, infoA = PF.solve(aA, ptiA, piA, *q_A, integer=False)
    lam0 = [infoA["dual50"], infoA["dual80"]]
    pos = piA > 0
    scale = float(np.median(piA[pos] / aA[pos]))         # типичная прибыль на рубль (квартал A)
    abar = float(np.mean(aB.max(axis=1)))
    # шаг η подбираем на квартале A: устойчивость к ошибке стартовой цены в 2 раза и к нулю
    optsA = _option_lists(aA, piA, consumption(aA, ptiA, q_A))
    if eta0 is None:
        best, eta0 = -np.inf, eta_grid[0]
        for e in eta_grid:
            vals = []
            for lam_start in ([0.5 * v for v in lam0], [2.0 * v for v in lam0], [0.0, 0.0]):
                for _ in range(3):
                    order = rng.permutation(len(idx_A))
                    ch, *_ = run_policy(optsA, len(idx_A), K, order, lam_start, [e * scale] * K,
                                        adapt=True, guard=True, abar=abar)
                    s = ch >= 0
                    vals.append(float(piA[np.nonzero(s)[0], ch[s]].sum()))
            if np.mean(vals) > best:
                best, eta0 = float(np.mean(vals)), e
    eta = [eta0 * scale] * K
    # офлайн-оптимум задним числом на квартале B -- верхняя граница
    chH, infoB = PF.solve(aB, ptiB, piB, *q_B)
    hind = evaluate(chH, aB, ptiB, PDB, piB, yB, q_B)
    ub = infoB["lp_profit"]
    optsB = _option_lists(aB, piB, consumption(aB, ptiB, q_B))
    nB = len(idx_B)
    high_demand = np.zeros(nB, bool)
    for i, row in enumerate(optsB):
        if row:
            best = max(row, key=lambda o: o[0])
            high_demand[i] = best[3][0] > 0
    policies = {
        "fcfs": dict(myopic=True, guard=True),
        "static_price": dict(lam0=lam0, guard=True),
        "adaptive_price": dict(lam0=lam0, eta=eta, adapt=True, guard=True),
        "adaptive_price_cold_start": dict(lam0=[0.0, 0.0], eta=eta, adapt=True, guard=True),
        "static_price_no_guard": dict(lam0=lam0, guard=False),
        "adaptive_price_no_guard": dict(lam0=lam0, eta=eta, adapt=True, guard=False),
    }
    runs = {k: [] for k in policies}
    trace_out = None
    for p in range(n_perm):
        order = demand_wave_order(rng, high_demand) if wave else rng.permutation(nB)
        for name, kw in policies.items():
            tr_every = max(1, nB // 120) if (keep_trace and p == 0 and name in ("adaptive_price", "fcfs", "static_price")) else 0
            ch, blocked, lam_end, trace = run_policy(optsB, nB, K, order, abar=abar,
                                                     trace_every=tr_every, **kw)
            r = evaluate(ch, aB, ptiB, PDB, piB, yB, q_B)
            r.update(blocked_share=blocked / nB, final_lambda50=lam_end[0], final_lambda80=lam_end[1])
            runs[name].append(r)
            if tr_every:
                trace_out = trace_out or {}
                trace_out[name] = [{"t": t / nB, "lambda50": l[0], "lambda80": l[1],
                                    "slack50": s[0], "slack80": s[1]} for t, l, s in trace]
    # ПДН-кэп 50% от порядка не зависит
    capB = PF.policy_pti_cap(aB, ptiB, piB)
    cap = evaluate(capB, aB, ptiB, PDB, piB, yB, q_B)
    out = {
        "applicants_A": int(len(idx_A)), "applicants_B": nB, "limits_A": list(q_A), "limits_B": list(q_B),
        "lambda0": lam0, "eta0": eta0, "eta_scale": scale, "permutations": n_perm,
        "order": "demand_wave" if wave else "random",
        "share_high_demand_B": float(high_demand.mean()),
        "hindsight": dict(hind, lp_bound=ub, gap_vs_lp_bound=infoB.get("gap_vs_lp_bound"),
                          dual50=infoB["dual50"], dual80=infoB["dual80"]),
        "pti_cap_50": dict(cap, pct_of_hindsight_lp=cap["expected_profit"] / ub),
        "policies": {k: summarize(v, ub) for k, v in runs.items()},
    }
    if trace_out:
        out["trace_first_permutation"] = trace_out
    return out
