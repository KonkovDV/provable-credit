"""Регуляторный доход для ПДН: режимы 2025 -> 2026 -> 2027 и ценность подтверждения дохода.

Правила (Указание Банка России 6579-У в редакции 7286-У; план перехода к официальным доходам):
- до 1.04.2026: банк мог учитывать заявленный доход и выписки по счетам (условно «режим 2025»);
- с 1.04.2026: выписки принимаются только для зарплаты, пенсии, социальных выплат и аренды;
- с 1.07.2026: упрощённый подход = 0.9 · min(заявленный доход; среднедушевой доход региона по Росстату);
- план с 1.07.2027: только официальные доходы, подтверждённые документально и с уплатой налогов.

В открытых данных нет ни регионов, ни официальной доли дохода. Поэтому это сценарный модуль с
явными допущениями (IncomeAssumptions), а не оценка по данным. Смена правил меняет только
регуляторный ПДН (корзины МПЛ), но не риск: реальный доход человека от правил не зависит. PD и
ожидаемая прибыль вариантов остаются теми же, а pti_reg = pti · Y / Y_reg = pti / ρ, где
ρ = Y_reg / Y -- доля заявленного дохода, которую разрешено засчитать.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from . import portfolio as PF


@dataclass(frozen=True)
class IncomeAssumptions:
    p_white: float = 0.78           # доля заявителей с полностью официальным доходом
    p_zero: float = 0.07            # доля без официального дохода (полностью неформальная занятость)
    partial: tuple = (0.2, 0.8)     # официальная доля дохода у частично «серых» (равномерно)
    kappa: float = 1.0              # среднедушевой доход региона / медиана заявленного дохода заявителей
    haircut: float = 0.9            # коэффициент упрощённого подхода с 1.07.2026
    known: float = 0.3              # доля, чей официальный доход банк видит без запроса (зарплатные клиенты и т.п.)
    dropoff: float = 0.10           # доля бросающих заявку, если попросить подтвердить доход
    sigma: float = 0.15             # шум прогноза официальной доли дохода по транзакциям (качество таргетинга)
    seed: int = 11

    def as_dict(self) -> dict:
        return asdict(self)


def population(Y: np.ndarray, asm: IncomeAssumptions) -> dict:
    """Синтетические атрибуты дохода заявителей при заданных допущениях."""
    rng = np.random.default_rng(asm.seed)
    n = len(Y)
    u = rng.random(n)
    omega = np.ones(n)
    zero = u < asm.p_zero
    part = (u >= asm.p_zero) & (u < 1 - asm.p_white)
    omega[zero] = 0.0
    omega[part] = rng.uniform(*asm.partial, int(part.sum()))
    known = rng.random(n) < asm.known
    u_drop = rng.random(n)
    omega_hat = np.clip(omega + rng.normal(0.0, asm.sigma, n), 0.0, 1.0)
    R = asm.kappa * float(np.median(Y))
    s = asm.haircut * np.minimum(1.0, R / Y)    # доля дохода, которую засчитывает упрощённый подход
    return {"omega": omega, "omega_hat": omega_hat, "known": known, "u_drop": u_drop,
            "drop": u_drop < asm.dropoff, "s": s, "R": R}


def rho(regime: str, P: dict, asked: np.ndarray | None = None, dropoff: float | None = None):
    """Доля заявленного дохода, засчитываемая в ПДН, и маска потерянных заявок.

    2025   -- до реформы: засчитывается заявленный доход (ρ = 1).
    2026H2 -- упрощённый подход s = 0.9·min(1, R/Y); где официальный доход известен или
              подтверждён по запросу, банк берёт лучший из допустимых: max(ω, s).
              Запрошенные и бросившие заявку теряются.
    2027H2 -- только официальный доход: ρ = ω; у кого банк его не видит, тот обязан подтвердить,
              часть бросает заявку; ω = 0 -- ПДН не рассчитать, выдача в рамках МПЛ невозможна.
    """
    n = len(P["omega"])
    lost = np.zeros(n, bool)
    if regime == "2025":
        return np.ones(n), lost
    drop = P["drop"] if dropoff is None else P["u_drop"] < dropoff
    if regime == "2026H2":
        r = P["s"].copy()
        conf = P["known"].copy()
        if asked is not None:
            asked = asked & ~P["known"]
            conf |= asked & ~drop
            lost = asked & drop
        r[conf] = np.maximum(P["omega"][conf], P["s"][conf])
        return r, lost
    if regime == "2027H2":
        lost = ~P["known"] & drop
        return P["omega"].copy(), lost
    raise ValueError(regime)


def regulatory_pti(pti: np.ndarray, r: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r[:, None] > 0, pti / np.maximum(r[:, None], 1e-12), np.inf)


def drop_lost(pi: np.ndarray, lost: np.ndarray) -> np.ndarray:
    out = pi.copy()
    out[lost] = -1.0          # у потерянной заявки нет прибыльных вариантов
    return out


def lagrangian_value(a, pti_reg, pi, lam, q) -> np.ndarray:
    """Ценность заявки с учётом цены квоты: max(0, max_m π - Σ λ_k a (1[корзина k] - q_k))."""
    pen = lam[0] * a * ((pti_reg > 0.5) - q[0]) + lam[1] * a * ((pti_reg > 0.8) - q[1])
    return np.maximum((pi - pen).max(axis=1), 0.0)


def target_confirmation(a, pti, pi, P, lam, q, dropoff: float, use_true: bool = False):
    """Кого просить подтвердить официальный доход (Госуслуги / СФР / ФНС).

    Ценность информации: VOI = (1 - d) · V(ПДН при max(ω̂, s)) - V(ПДН при s), где V --
    ценность заявки с учётом цены квоты, ω̂ -- прогноз официальной доли дохода по данным банка
    (oracle: истинная ω). Просим, если VOI > 0 и доход ещё не известен банку.
    """
    om = P["omega"] if use_true else P["omega_hat"]
    v_now = lagrangian_value(a, regulatory_pti(pti, P["s"]), pi, lam, q)
    v_conf = lagrangian_value(a, regulatory_pti(pti, np.maximum(om, P["s"])), pi, lam, q)
    voi = (1 - dropoff) * v_conf - v_now
    return (~P["known"]) & (voi > 0), voi


def _solve_eval(a, pti_reg, PD, pi_mod, y, q):
    ch, info = PF.solve(a, pti_reg, pi_mod, *q)
    ev = PF.evaluate(ch, a, pti_reg, PD, pi_mod, y)
    ev.update(lp_profit=info["lp_profit"], dual50=info["dual50"], dual80=info["dual80"],
              gap_vs_lp_bound=info["gap_vs_lp_bound"])
    return ch, ev


def scenarios(a, pti, PD, pi, y, Y, q, asm: IncomeAssumptions, n_examples: int = 4) -> dict:
    """Прибыль оптимальной политики при режимах дохода 2025 / 2026H2 / 2027H2 и политиках запроса."""
    P = population(Y, asm)
    res, ch = {}, {}
    r, lost = rho("2025", P)
    ch["2025"], res["2025"] = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
    r26, lost26 = rho("2026H2", P)
    ptr26 = regulatory_pti(pti, r26)
    ch["no_ask"], res["2026H2_no_ask"] = _solve_eval(a, ptr26, PD, drop_lost(pi, lost26), y, q)
    lam = (res["2026H2_no_ask"]["dual50"], res["2026H2_no_ask"]["dual80"])
    masks = {
        "ask_all": ~P["known"],
        "targeted": target_confirmation(a, pti, pi, P, lam, q, asm.dropoff)[0],
        "oracle": target_confirmation(a, pti, pi, P, lam, q, asm.dropoff, use_true=True)[0],
    }
    rho_t = None
    for name, mask in masks.items():
        r, lost = rho("2026H2", P, asked=mask)
        ch[name], ev = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
        ev.update(share_asked=float(mask.mean()), share_lost=float(lost.mean()))
        res[f"2026H2_{name}"] = ev
        if name == "targeted":
            rho_t = r
    for d, key in ((asm.dropoff, "2027H2"), (0.0, "2027H2_no_dropoff")):
        r, lost = rho("2027H2", P, dropoff=d)
        _, ev = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
        ev.update(share_lost=float(lost.mean()), share_no_official_income=float((r <= 0).mean()))
        res[key] = ev
    base, na = res["2025"]["expected_profit"], res["2026H2_no_ask"]["expected_profit"]
    deltas = {
        "2026H2_no_ask_vs_2025": na / base - 1,
        "2026H2_targeted_vs_no_ask": res["2026H2_targeted"]["expected_profit"] / na - 1,
        "2026H2_ask_all_vs_no_ask": res["2026H2_ask_all"]["expected_profit"] / na - 1,
        "2026H2_oracle_vs_no_ask": res["2026H2_oracle"]["expected_profit"] / na - 1,
        "targeted_captures_share_of_oracle_gain": (
            (res["2026H2_targeted"]["expected_profit"] - na) / (res["2026H2_oracle"]["expected_profit"] - na)
            if res["2026H2_oracle"]["expected_profit"] > na else None),
        "2027H2_vs_2025": res["2027H2"]["expected_profit"] / base - 1,
        "2027H2_no_dropoff_vs_2025": res["2027H2_no_dropoff"]["expected_profit"] / base - 1,
        "quota_price_2026H2_vs_2025": res["2026H2_no_ask"]["dual50"] / res["2025"]["dual50"],
        "quota_price_2027H2_vs_2025": res["2027H2"]["dual50"] / res["2025"]["dual50"],
    }
    # человекочитаемые примеры: подтверждение официального дохода открыло большую сумму
    conf = masks["targeted"] & ~P["drop"] & (P["omega"] >= 0.999)
    gain = np.where(conf & (ch["targeted"] > ch["no_ask"]), 1, 0)
    ex = []
    for i in np.nonzero(gain)[0][: max(0, n_examples)]:
        m0, m1 = int(ch["no_ask"][i]), int(ch["targeted"][i])
        ex.append({
            "declared_income": float(Y[i]), "simplified_share_s": float(P["s"][i]),
            "pti_reg_no_ask": float(ptr26[i, m0]) if m0 >= 0 else None,
            "amount_no_ask_in_incomes": float(PF.MENU[m0]) if m0 >= 0 else 0.0,
            "amount_after_confirmation_in_incomes": float(PF.MENU[m1]),
            "pti_reg_after_confirmation": float(regulatory_pti(pti, rho_t)[i, m1]),
            "pd": float(PD[i, m1]),
        })
    return {"assumptions": asm.as_dict(), "regional_income_R": P["R"],
            "share_capped_by_regional_income": float(np.mean(Y > P["R"])),
            "share_known_official": float(P["known"].mean()),
            "regimes": res, "deltas": deltas, "examples": ex}


def sensitivity(a, pti, PD, pi, y, Y, q, base: IncomeAssumptions,
                p_white_grid=(0.6, 0.78, 0.9), kappa_grid=(0.8, 1.0, 1.25)) -> list[dict]:
    """Чувствительность ключевых выводов к двум самым неопределённым допущениям."""
    r, lost = rho("2025", population(Y, base))
    _, b25 = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
    rows = []
    for pw in p_white_grid:
        for kp in kappa_grid:
            asm = replace(base, p_white=pw, kappa=kp)
            P = population(Y, asm)
            r, lost = rho("2026H2", P)
            _, na = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
            lam = (na["dual50"], na["dual80"])
            mask = target_confirmation(a, pti, pi, P, lam, q, asm.dropoff)[0]
            r, lost = rho("2026H2", P, asked=mask)
            _, tg = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
            r, lost = rho("2027H2", P)
            _, y27 = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
            rows.append({"p_white": pw, "kappa": kp,
                         "2026H2_no_ask_vs_2025": na["expected_profit"] / b25["expected_profit"] - 1,
                         "targeted_vs_no_ask": tg["expected_profit"] / na["expected_profit"] - 1,
                         "share_asked": float(mask.mean()),
                         "2027H2_vs_2025": y27["expected_profit"] / b25["expected_profit"] - 1,
                         "quota_price_2027H2_vs_2025": y27["dual50"] / b25["dual50"]})
    return rows


def dropoff_sensitivity(a, pti, PD, pi, y, Y, q, base: IncomeAssumptions,
                        grid=(0.05, 0.10, 0.20, 0.30)) -> list[dict]:
    """Адресный запрос дохода против запроса у всех при разной доле бросающих заявку d.

    Популяция (ω, известность дохода, u_drop) одна и та же; меняется только d: запрошенный
    клиент бросает заявку, если u_drop < d. Адресная политика учитывает d в ценности информации.
    Потери клиентов здесь стоят только прибыли этой выдачи; будущая ценность клиента не учтена,
    поэтому оценка преимущества адресного запроса консервативна.
    """
    P = population(Y, base)
    r, lost = rho("2025", P)
    _, b25 = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
    r, lost = rho("2026H2", P)
    _, na = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
    lam = (na["dual50"], na["dual80"])
    rows = []
    for d in grid:
        row = {"dropoff": float(d)}
        masks = (("ask_all", ~P["known"]), ("targeted", target_confirmation(a, pti, pi, P, lam, q, d)[0]))
        for name, mask in masks:
            r, lost = rho("2026H2", P, asked=mask, dropoff=d)
            _, ev = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
            row[f"{name}_profit"] = ev["expected_profit"]
            row[f"{name}_share_asked"] = float(mask.mean())
            row[f"{name}_share_lost"] = float(lost.mean())
        r, lost = rho("2027H2", P, dropoff=d)
        _, y27 = _solve_eval(a, regulatory_pti(pti, r), PD, drop_lost(pi, lost), y, q)
        row.update(targeted_vs_ask_all=row["targeted_profit"] / row["ask_all_profit"] - 1,
                   targeted_vs_no_ask=row["targeted_profit"] / na["expected_profit"] - 1,
                   ask_all_vs_no_ask=row["ask_all_profit"] / na["expected_profit"] - 1,
                   **{"2027H2_vs_2025": y27["expected_profit"] / b25["expected_profit"] - 1})
        rows.append(row)
    return rows
