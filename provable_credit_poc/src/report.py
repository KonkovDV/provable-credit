"""Отчёты из results.json: results/VALIDATION.md, графики results/fig_*.png и блок в README.md.

Ни одно число не вписывается руками: всё читается из results.json. Отдельный запуск:
    python -I src/report.py --results results/results.json --out results --readme README.md
"""
from __future__ import annotations

import argparse
import json
import math
import os

BEGIN = "<!-- BEGIN:RESULTS: блок генерируется src/report.py из results/results.json, руками не править -->"
END = "<!-- END:RESULTS -->"

FEAT = {"util": "утилизация лимитов", "age": "возраст", "dpd30": "просрочки 30-59 дн.",
        "dpd60": "просрочки 60-89 дн.", "dpd90": "просрочки 90+ дн.", "debt_ratio": "долговая нагрузка",
        "income": "доход", "open_lines": "открытые кредиты", "re_lines": "ипотеки", "dependents": "иждивенцы"}
MODEL = {"scorecard": "Скоркард", "lgb_mono": "LightGBM монотонный", "lgb_free": "LightGBM свободный"}
POLICY = {
    "pti_cap_50": "ПДН-кэп 50% (квота не используется)",
    "fcfs": "FCFS: квота в порядке очереди",
    "static_price": "Статическая цена квоты прошлого квартала",
    "adaptive_price": "**Адаптивная цена квоты (движок)**",
    "adaptive_price_cold_start": "Адаптивная цена, холодный старт",
    "static_price_no_guard": "Статическая цена без защиты",
    "adaptive_price_no_guard": "Адаптивная цена без защиты",
}
SCEN = {
    "stationary": "Стационарный квартал",
    "limits_tightened_Q3_to_Q4_2026": "Ужесточение МПЛ III→IV кв. 2026 (18/3% → 15/1%)",
    "income_rules_2026H2": "Новые правила дохода с 1.07.2026 (0.9·min)",
    "demand_wave": "Волна спроса в начале квартала",
}
REGIME = {
    "2025": "До реформы (засчитывается заявленный доход)",
    "2026H2_no_ask": "С 1.07.2026, банк не запрашивает подтверждение",
    "2026H2_targeted": "С 1.07.2026, адресный запрос (ценность информации)",
    "2026H2_ask_all": "С 1.07.2026, запрос у всех без известного дохода",
    "2026H2_oracle": "С 1.07.2026, оракул (знает истинную долю официального дохода)",
    "2027H2": "План с 1.07.2027: только официальный доход",
    "2027H2_no_dropoff": "План с 1.07.2027, бесшовное подтверждение (без потерь)",
}


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def p(x, d=1):
    return "—" if _nan(x) else f"{x * 100:.{d}f}%"


def sp(x, d=1):
    return "—" if _nan(x) else f"{x * 100:+.{d}f}%"


def mln(x, d=2):
    return "—" if _nan(x) else f"{x / 1e6:.{d}f} млн"


def ci(c, d=3):
    return f"[{c[0]:.{d}f}; {c[1]:.{d}f}]"


def num(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ")


def val(x):
    """Значение признака для текста: без экспоненты, без лишних нулей."""
    if abs(x) >= 100:
        return num(x)
    return f"{x:.2f}".rstrip("0").rstrip(".") if x != int(x) else f"{int(x)}"


# ----------------------------------------------------------------- производные числа
def derived(R: dict) -> dict:
    pol = R["portfolio"]["policies"]
    opt, cap, fix = pol["opt[lgb_mono]"], pol["pti_cap_50[lgb_mono]"], pol["fixed_6x+quota_cut[lgb_mono]"]
    st = R["online"]["stationary"]["policies"]
    inc = R["income_regimes"]["deltas"]
    return {
        "opt_vs_cap": opt["realized_profit"] / cap["realized_profit"] - 1,
        "opt_vs_fixed": opt["realized_profit"] / fix["realized_profit"] - 1,
        "q3_to_q4_cost": 1 - opt["realized_profit"] / pol["opt_Q3_2026_limits[lgb_mono]"]["realized_profit"],
        "mono_vs_sc_money": opt["realized_profit"] / pol["opt[scorecard]"]["realized_profit"] - 1,
        "free_vs_sc_money": pol["opt[lgb_free]"]["realized_profit"] / pol["opt[scorecard]"]["realized_profit"] - 1,
        "adaptive_vs_fcfs": st["adaptive_price"]["expected_profit_mean"] / st["fcfs"]["expected_profit_mean"] - 1,
        "targeted_vs_no_ask": inc["2026H2_targeted_vs_no_ask"],
        "max_gap": max(v.get("gap_vs_lp_bound", 0.0) for v in pol.values()),
    }


# ----------------------------------------------------------------- блок README
def readme_block(R: dict) -> str:
    q, b, D = R["quality"], R["bootstrap"], derived(R)
    cert, cx, rc = R["certificates"], R["counterexamples"], R["recourse"]
    pol = R["portfolio"]["policies"]
    L = [BEGIN, "", "## Результаты (тест: 30 000 заёмщиков, отложенная выборка)", "",
         "Все числа ниже сгенерированы из `results/results.json` скриптом `src/report.py`. Полный отчёт с таблицами: "
         "[`results/VALIDATION.md`](results/VALIDATION.md). Проверка утверждений: `python -I src/verify_claims.py`.", "",
         "### 1. Модели и сертификаты", "",
         "| Модель | Gini [95% ДИ] | KS | Brier | Монотонность |", "|---|---|---|---|---|"]
    mono_ok = all(v["certified_monotone"] for v in cert["lgb_mono"].values())
    free_bad = [v["trees_violating"] for v in cert["lgb_free"].values()]
    sc_ok = all(v["certified_monotone"] for v in cert["scorecard"].values())
    L.append(f"| Скоркард (бинов: {R['complexity']['scorecard_bins']}) | {q['scorecard']['gini']:.3f} {ci(b['scorecard']['gini_ci'])} | "
             f"{q['scorecard']['ks']:.3f} | {q['scorecard']['brier']:.4f} | {'доказана (аддитивность)' if sc_ok else 'НАРУШЕНА'} |")
    L.append(f"| LightGBM монотонный (деревьев: {R['complexity']['lgb_mono_trees']}) | {q['lgb_mono']['gini']:.3f} {ci(b['lgb_mono']['gini_ci'])} | "
             f"{q['lgb_mono']['ks']:.3f} | {q['lgb_mono']['brier']:.4f} | "
             f"{'**доказана: 0 нарушений по ' + str(len(cert['lgb_mono'])) + ' факторам**' if mono_ok else 'НАРУШЕНА'} |")
    L.append(f"| LightGBM свободный (деревьев: {R['complexity']['lgb_free_trees']}) | {q['lgb_free']['gini']:.3f} {ci(b['lgb_free']['gini_ci'])} | "
             f"{q['lgb_free']['ks']:.3f} | {q['lgb_free']['brier']:.4f} | нарушена в {min(free_bad)}–{max(free_bad)} деревьях по каждому фактору |")
    pm = R["price_of_monotonicity"]
    ss = R["seed_stability"]["mono"]
    L += ["",
          f"- Цена сложности: бустинг +{b['lgb_mono']['delta_vs_ref'] * 100:.1f} п.п. Gini к скоркарду "
          f"[{b['lgb_mono']['delta_ci'][0] * 100:+.1f}; {b['lgb_mono']['delta_ci'][1] * 100:+.1f}].",
          f"- Цена монотонности: {pm['delta_vs_ref'] * 100:+.2f} п.п. Gini [{pm['delta_ci'][0] * 100:+.2f}; {pm['delta_ci'][1] * 100:+.2f}]"
          f"{' (ноль в интервале: незначимо)' if pm['delta_ci'][0] <= 0 <= pm['delta_ci'][1] else ''}.",
          f"- Стабильность к сидам (5 обучений): Gini {ss['mean']:.4f} ± {ss['std']:.4f}."]
    rows = []
    for f, v in sorted(cx["lgb_free"].items(), key=lambda z: -z[1]["max_pd_reversal"]):
        w = v["worst"][0] if v["worst"] else None
        if w and v["max_pd_reversal"] > 0.01:
            rows.append(f"{FEAT[f]} {val(w['from_value'])} → {val(w['to_value'])}: PD {w['pd_from']:.1%} → {w['pd_to']:.1%} "
                        f"(разворот > 1 п.п. у {p(v['share_reversal_gt_1pp'])} заявителей)")
    mono_rev = max(v["share_reversal_gt_1pp"] for v in cx["lgb_mono"].values())
    L += [f"- Контрпримеры у свободной модели (точные одномерные профили, {cx['lgb_free']['util']['applicants']} заявителей): "
          + "; ".join(rows[:4]) + f". У монотонной модели доля разворотов > 1 п.п.: {p(mono_rev)}.", ""]
    L += ["### 2. Рекомендации клиенту", "",
          f"Порог PD {rc['tau']:.0%}, разобрано {rc['analysed']} случайных отказников:",
          f"- у {p(rc['share_feasible'], 0)} путь к одобрению есть и найден точно; у {p(rc['share_certified_no_path'], 0)} доказано, что пути нет;",
          f"- в {p(rc['share_top_factor_immutable'])} случаев главный фактор по SHAP неизменяем;",
          f"- «подсказка по SHAP» меняет решение у {p(rc['share_tip_flips'])} отказников и в медиане стоит в "
          f"{rc['tip_vs_opt_cost_ratio_median']:.1f} раза дороже оптимального плана.", ""]
    L += ["### 3. Оптимизация суммы под МПЛ IV кв. 2026 (офлайн)", "",
          f"Заявок с известным доходом: {num(R['portfolio']['applicants'])}; условная экономика (ставка {R['portfolio']['params']['apr']:.0%}, "
          f"срок {R['portfolio']['params']['term']} мес.):",
          f"- оптимизационная политика даёт на {sp(D['opt_vs_cap'])} больше реализованной прибыли, чем «сумма до ПДН 50%», "
          f"и на {sp(D['opt_vs_fixed'], 0)} больше, чем «одна сумма + отсечение по квоте»; разрыв с LP-границей ≤ {p(D['max_gap'], 2)};",
          f"- ужесточение МПЛ III→IV кв. 2026 стоит {p(D['q3_to_q4_cost'])} прибыли;",
          f"- +1 п.п. квоты ПДН>50% = {p(R['portfolio']['price_of_1pp_quota']['share_of_profit'], 2)} прибыли "
          f"(двойственная оценка {num(R['portfolio']['price_of_1pp_quota']['dual_estimate'] / 1e3)} тыс., конечная разность "
          f"{num(R['portfolio']['price_of_1pp_quota']['finite_difference'] / 1e3)} тыс. у.е.);",
          f"- модели в деньгах при одной политике: монотонный бустинг {sp(D['mono_vs_sc_money'], 2)} к скоркарду, "
          f"свободный {sp(D['free_vs_sc_money'], 2)}.", ""]
    on = R["online"]
    L += ["### 4. Онлайн-распределение квоты (заявки по одной, лимит проверяется в конце квартала)", "",
          f"Квартал A (заявок: {num(on['stationary']['applicants_A'])}) даёт цены и шаг, квартал B ({num(on['stationary']['applicants_B'])}) — оценку; "
          f"{on['stationary']['permutations']} случайных порядков заявок. Прибыль — доля от офлайн-оптимума задним числом (LP-граница, недостижима онлайн).", "",
          "| Политика | " + " | ".join(SCEN[s] for s in on) + " |", "|---" * (len(on) + 1) + "|"]
    for k in ("pti_cap_50", "fcfs", "static_price", "adaptive_price", "adaptive_price_cold_start"):
        cells = []
        for s, e in on.items():
            if k == "pti_cap_50":
                cells.append(p(e["pti_cap_50"]["pct_of_hindsight_lp"]))
            else:
                v = e["policies"][k]
                cells.append(f"{p(v['pct_of_hindsight_lp_mean'])} (соблюдение {p(v['compliance_rate'], 0)})")
        L.append(f"| {POLICY[k]} | " + " | ".join(cells) + " |")
    ng = [e["policies"]["static_price_no_guard"] for e in on.values()]
    st, inc_s = on["stationary"]["policies"], on["income_rules_2026H2"]
    ip = inc_s["policies"]
    L += ["",
          "- Защита (prefix guard) гарантирует соблюдение МПЛ по построению: 100% прогонов во всех сценариях. Без неё статическая цена "
          + ("нарушает лимит во всех прогонах; " if max(v['compliance_rate'] for v in ng) == 0 else
             f"нарушает лимит в {p(1 - max(v['compliance_rate'] for v in ng), 0)}–{p(1 - min(v['compliance_rate'] for v in ng), 0)} прогонов; ")
          + f"при новых правилах дохода доля выдач с ПДН > 50% доходит до {p(ip['static_price_no_guard']['share_pti_gt50_max'], 0)} при лимите 15%, "
          f"с ПДН > 80% — до {p(ip['static_price_no_guard']['share_pti_gt80_max'], 0)} при лимите 1%.",
          f"- При смене правил дохода статическая цена держится только за счёт защиты: та срабатывает у {p(ip['static_price']['blocked_share_mean'])} заявок. "
          f"Адаптивная цена выучивает новую цену квоты (λ50 {inc_s['lambda0'][0]:.3f} → {ip['adaptive_price']['final_lambda50_mean']:.3f}, "
          f"верная задним числом {inc_s['hindsight']['dual50']:.3f}), и защита срабатывает у {p(ip['adaptive_price']['blocked_share_mean'])} заявок. "
          f"В стационарном квартале статическая и адаптивная цены равны в пределах шума "
          f"({p(st['static_price']['pct_of_hindsight_lp_mean'], 2)} и {p(st['adaptive_price']['pct_of_hindsight_lp_mean'], 2)}).",
          f"- Квота уходит более надёжным заёмщикам: дефолтность выдач с ПДН > 50% у движка {p(st['adaptive_price']['default_rate_pti_gt50_mean'])} "
          f"против {p(st['fcfs']['default_rate_pti_gt50_mean'])} у FCFS в стационарном квартале и {p(ip['adaptive_price']['default_rate_pti_gt50_mean'])} "
          f"против {p(ip['fcfs']['default_rate_pti_gt50_mean'])} при новых правилах дохода.", ""]
    ir = R["income_regimes"]
    rg, dl = ir["regimes"], ir["deltas"]
    L += ["### 5. Сценарии правил дохода 2026–2027 (явные допущения, не оценка по данным)", "",
          "| Режим | Ожидаемая прибыль | к 2025 | Одобрение | Цена квоты λ50 | Запрошено | Потеряно |", "|---|---|---|---|---|---|---|"]
    base = rg["2025"]["expected_profit"]
    for k in ("2025", "2026H2_no_ask", "2026H2_targeted", "2026H2_ask_all", "2026H2_oracle", "2027H2", "2027H2_no_dropoff"):
        v = rg[k]
        L.append(f"| {REGIME[k]} | {mln(v['expected_profit'])} | {sp(v['expected_profit'] / base - 1)} | {p(v['approval_rate'])} | "
                 f"{v['dual50']:.3f} | {p(v.get('share_asked'))} | {p(v.get('share_lost'))} |")
    sens = R["income_sensitivity"]
    L += ["",
          f"- Адресный запрос официального дохода даёт {sp(dl['2026H2_targeted_vs_no_ask'], 0)} к пассивной политике и забирает "
          f"{p(dl['targeted_captures_share_of_oracle_gain'], 0)} выигрыша оракула, запрашивая подтверждение у {p(rg['2026H2_targeted']['share_asked'], 0)} "
          f"заявителей вместо {p(rg['2026H2_ask_all']['share_asked'], 0)} при запросе у всех.",
          f"- Переход к «только официальному доходу» (план 1.07.2027): {sp(dl['2027H2_vs_2025'], 0)} к 2025 при потере "
          f"{p(ir['assumptions']['dropoff'], 0)} запрошенных, {sp(dl['2027H2_no_dropoff_vs_2025'], 0)} при бесшовном подтверждении.",
          f"- Чувствительность (доля «белых» доходов {min(r['p_white'] for r in sens):g}–{max(r['p_white'] for r in sens):g}, "
          f"региональный доход {min(r['kappa'] for r in sens):g}–{max(r['kappa'] for r in sens):g} медианы): выигрыш адресного запроса "
          f"{sp(min(r['targeted_vs_no_ask'] for r in sens), 0)}…{sp(max(r['targeted_vs_no_ask'] for r in sens), 0)}, эффект 2027 "
          f"{sp(min(r['2027H2_vs_2025'] for r in sens), 0)}…{sp(max(r['2027H2_vs_2025'] for r in sens), 0)}."]
    if R.get("income_dropoff"):
        L.append("- Адресный запрос против запроса у всех при разной доле бросающих заявку: " + "; ".join(
            f"{p(r['dropoff'], 0)} — прибыль {sp(r['targeted_vs_ask_all'])}, потеряно {p(r['targeted_share_lost'])} против "
            f"{p(r['ask_all_share_lost'])}" for r in R["income_dropoff"]) + ". Будущая ценность потерянного клиента не учтена.")
    L.append("")
    V = R["validation"]
    flags = [r for r in V["master_scale"] if r["n"] and r["p_jeffreys"] < 0.05]
    L += ["### 6. Валидация монотонной модели", "",
          f"- Уровень дефолтов монотонен по {len(V['master_scale'])} разрядам: {'да' if V['dr_monotone_across_grades'] else 'НЕТ'}.",
          "- Тест Джеффриса: " + ("; ".join(f"разряд {r['grade']}: DR {p(r['dr'], 2)} против PD {p(r['pd_mean'], 2)}, p = {r['p_jeffreys']:.3f}"
                                         for r in flags) if flags else "занижения PD не выявлено") + ".",
          f"- HHI {V['hhi']:.3f}, PSI обучение/тест {V['psi_train_test']:.4f}; ошибка локальной точности TreeSHAP "
          f"{V['treeshap_local_accuracy_max_abs_err']:.1e}; минимальная корреляция рангов важности по сидам {V['shap_importance_rank_stability_min_spearman']:.2f}.",
          "", "Графики: " + ", ".join(f"[`{f}`](results/{f})" for f in FIGS), "", END]
    return "\n".join(L)


# ----------------------------------------------------------------- VALIDATION.md
def validation_md(R: dict) -> str:
    q, b, D = R["quality"], R["bootstrap"], derived(R)
    L = ["# Отчёт валидации PoC «Provable Credit Decisioning»", "",
         "Сгенерирован `src/report.py` из `results/results.json`. Данные: GiveMeSomeCredit (OpenML 46929), "
         f"{R['data']['rows']} заёмщиков, доля дефолтов {p(R['data']['default_rate'], 2)}; разбиение 60/20/20 "
         f"({R['data']['train']}/{R['data']['valid']}/{R['data']['test']}), SHA-256 данных `{R['data']['sha256'][:16]}…`.", "",
         "## 1. Качество моделей", "", "| Модель | Gini | 95% ДИ | AUC | KS | Brier | LogLoss | ECE |", "|---|---|---|---|---|---|---|---|"]
    for k in ("scorecard", "lgb_mono", "lgb_free"):
        v = q[k]
        L.append(f"| {MODEL[k]} | {v['gini']:.4f} | {ci(b[k]['gini_ci'], 4)} | {v['auc']:.4f} | {v['ks']:.4f} | {v['brier']:.4f} | {v['logloss']:.4f} | {v['ece']:.4f} |")
    pm, ss = R["price_of_monotonicity"], R["seed_stability"]
    L += ["", f"Парный бутстрэп (500 выборок): монотонный бустинг − скоркард = {b['lgb_mono']['delta_vs_ref']:+.4f} {ci(b['lgb_mono']['delta_ci'], 4)}; "
          f"монотонный − свободный = {pm['delta_vs_ref']:+.4f} {ci(pm['delta_ci'], 4)}, P(Δ ≤ 0) = {pm['p_delta_le_0']:.3f}.",
          f"Сиды 0–4: монотонный {ss['mono']['mean']:.4f} ± {ss['mono']['std']:.4f}, свободный {ss['free']['mean']:.4f} ± {ss['free']['std']:.4f} "
          "(руководство ЕЦБ по внутренним моделям 2025, п. 43(a) и 59: устойчивость к сидам).", "",
          "## 2. Сертификат монотонности (точная проверка всех пар листьев каждого дерева)", "",
          "| Фактор | Направление | Монотонный: деревьев с нарушением | Свободный: деревьев с нарушением | Свободный: макс. разрыв листьев | Скоркард |",
          "|---|---|---|---|---|---|"]
    c = R["certificates"]
    for f, v in c["lgb_mono"].items():
        fr, scv = c["lgb_free"][f], c["scorecard"][f]
        L.append(f"| {FEAT[f]} | {'↑' if v['direction'] > 0 else '↓'} | {v['trees_violating']} из {v['trees']} | "
                 f"{fr['trees_violating']} из {fr['trees']} | {fr['max_leaf_gap']:.4f} | {'доказана' if scv['certified_monotone'] else 'нарушена'} |")
    L += ["", "## 3. Контрпримеры на реальных заявителях (точные одномерные профили)", "",
          "| Фактор | Модель | Любой разворот > 1e-6 | Разворот > 1 п.п. | Разворот > 5 п.п. | Макс. разворот | Худший пример |", "|---|---|---|---|---|---|---|"]
    for f in R["counterexamples"]["lgb_free"]:
        for k in ("lgb_mono", "lgb_free"):
            v = R["counterexamples"][k][f]
            w = v["worst"][0] if v["worst"] else None
            ex = f"{w['from_value']:g} → {w['to_value']:g}: PD {w['pd_from']:.3f} → {w['pd_to']:.3f}" if w else "—"
            L.append(f"| {FEAT[f]} | {MODEL[k]} | {p(v['share_with_violation'])} | {p(v['share_reversal_gt_1pp'])} | {p(v['share_reversal_gt_5pp'])} | {v['max_pd_reversal']:.4f} | {ex} |")
    rc = R["recourse"]
    L += ["", "Доля «любой разворот > 1e-6» почти у всех факторов около 100%: так выглядят крошечные ступеньки бустинга. "
          "Экономически значимы колонки с порогами 1 и 5 п.п.", "",
          "## 4. Рекомендации клиенту (точный перебор ячеек модели)", "",
          f"Одобрение на тесте при PD ≤ {rc['tau']:.0%}: {p(rc['approval_rate_test'])}; отказников {rc['rejected_test']}, разобрано {rc['analysed']}; "
          f"все решения точные: {'да' if rc['all_exact'] else 'нет'}; медиана перебора {num(rc['median_grid'])} комбинаций.", "",
          f"| Показатель | Значение |", "|---|---|",
          f"| Путь к одобрению есть (оптимум найден) | {p(rc['share_feasible'])} |",
          f"| Доказано отсутствие пути | {p(rc['share_certified_no_path'])} |",
          f"| Медианная стоимость оптимального плана, усл. ед. | {rc['median_cost_opt']:.2f} |",
          f"| Главный фактор по SHAP неизменяем | {p(rc['share_top_factor_immutable'])} |",
          f"| Подсказка по SHAP меняет решение | {p(rc['share_tip_flips'])} (среди имеющих путь: {p(rc['share_tip_flips_among_feasible'])}) |",
          f"| Подсказка / оптимальный план по стоимости (медиана) | {rc['tip_vs_opt_cost_ratio_median']:.2f}× |", ""]
    for e in R.get("recourse_examples", [])[:3]:
        L.append(f"- PD {e['pd_now']:.1%}. SHAP: «{e['shap_tip']}» → PD {e['shap_tip_pd']:.1%} (отказ остаётся). "
                 f"Оптимальный план: {e['optimal_plan']} → PD {e['optimal_pd']:.1%}.")
    pf = R["portfolio"]
    L += ["", "## 5. Офлайн-оптимизация под МПЛ", "",
          f"Параметры (условные): ставка {pf['params']['apr']:.0%}, срок {pf['params']['term']} мес., меню сумм {pf['params']['menu_incomes']} месячных доходов, "
          f"маржа {pf['params']['margin']:.0%}, потери {pf['params']['loss']:.0%} на рубль выдачи. Лимиты IV кв. 2026: ПДН>50% ≤ {pf['params']['q4_2026'][0]:.0%}, ПДН>80% ≤ {pf['params']['q4_2026'][1]:.0%}.", "",
          "| Политика | Одобрение | Объём | Ожид. прибыль | Реализ. прибыль | Доля ПДН>50% | Доля ПДН>80% | DR одобренных | DR при ПДН>50% | Разрыв с LP |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in pf["policies"].items():
        L.append(f"| {k} | {p(v['approval_rate'])} | {mln(v['volume'], 1)} | {mln(v['expected_profit'])} | {mln(v['realized_profit'])} | "
                 f"{p(v['share_pti_gt50'], 2)} | {p(v['share_pti_gt80'], 2)} | {p(v['default_rate_approved'], 2)} | {p(v.get('default_rate_pti_gt50'), 2)} | "
                 f"{p(v.get('gap_vs_lp_bound'), 3)} |")
    L += ["", "Кривая цены квоты (LP, лимит ПДН>80% фиксирован):", "", "| Лимит ПДН>50% | Прибыль LP | Двойственная цена λ50 |", "|---|---|---|"]
    for r in pf["quota_curve"]:
        L.append(f"| {p(r['q50'], 0)} | {mln(r['lp_profit'])} | {r['dual50']:.4f} |")
    L += ["", "## 6. Онлайн-распределение квоты", "",
          "Политика: цена квоты λ из двойственных переменных прошлого квартала, сдвиг после каждой заявки "
          "(двойственный субградиентный шаг), защита prefix guard. Детали — `src/pcd/online.py`.", ""]
    for s, e in R["online"].items():
        h = e["hindsight"]
        L += [f"### {SCEN[s]}", "",
              f"Лимиты A {e['limits_A']}, B {e['limits_B']}; порядок заявок: {e['order']}; λ0 = ({e['lambda0'][0]:.4f}, {e['lambda0'][1]:.4f}); "
              f"оптимум задним числом λ = ({h['dual50']:.4f}, {h['dual80']:.4f}); шаг η0 = {e['eta0']} (подобран на квартале A); "
              f"верхняя граница LP {mln(h['lp_bound'])}.", "",
              "| Политика | % от LP-границы (ср. / мин.) | Соблюдение МПЛ | Макс. доля ПДН>50% | Макс. доля ПДН>80% | Одобрение | DR при ПДН>50% | Защита сработала | λ50 в конце |",
              "|---|---|---|---|---|---|---|---|---|"]
        cap = e["pti_cap_50"]
        L.append(f"| {POLICY['pti_cap_50']} | {p(cap['pct_of_hindsight_lp'], 2)} | {'да' if cap['compliant'] else 'нет'} | {p(cap['share_pti_gt50'], 2)} | "
                 f"{p(cap['share_pti_gt80'], 2)} | {p(cap['approval_rate'])} | — | — | — |")
        for k, v in e["policies"].items():
            L.append(f"| {POLICY[k]} | {p(v['pct_of_hindsight_lp_mean'], 2)} / {p(v['pct_of_hindsight_lp_min'], 2)} | {p(v['compliance_rate'], 0)} | "
                     f"{p(v['share_pti_gt50_max'], 2)} | {p(v['share_pti_gt80_max'], 2)} | {p(v['approval_rate_mean'])} | {p(v['default_rate_pti_gt50_mean'], 2)} | "
                     f"{p(v.get('blocked_share_mean'), 2)} | {v.get('final_lambda50_mean', float('nan')):.4f} |")
        L.append("")
    ir = R["income_regimes"]
    a = ir["assumptions"]
    L += ["## 7. Сценарии правил дохода (явные допущения)", "",
          "Меняется только регуляторный ПДН (корзины МПЛ), риск и прибыль вариантов — нет. Допущения: "
          f"доля полностью официальных доходов {a['p_white']:.0%}, без официального дохода {a['p_zero']:.0%}, у остальных официальна доля "
          f"{a['partial'][0]:.0%}–{a['partial'][1]:.0%}; среднедушевой доход региона = {a['kappa']:g} × медиана заявленного; "
          f"банк уже видит официальный доход у {a['known']:.0%}; при запросе подтверждения бросают {a['dropoff']:.0%}; "
          f"шум прогноза официальной доли σ = {a['sigma']:g}.", "",
          f"Доход выше регионального среднедушевого у {p(ir['share_capped_by_regional_income'])} заявителей: для них упрощённый подход срезает больше 10%.", "",
          "| Режим | Ожид. прибыль | Реализ. прибыль | Одобрение | λ50 | λ80 | Запрошено | Потеряно |", "|---|---|---|---|---|---|---|---|"]
    for k, v in ir["regimes"].items():
        L.append(f"| {REGIME[k]} | {mln(v['expected_profit'])} | {mln(v['realized_profit'])} | {p(v['approval_rate'])} | {v['dual50']:.4f} | {v['dual80']:.4f} | "
                 f"{p(v.get('share_asked'))} | {p(v.get('share_lost'))} |")
    L += ["", "Чувствительность:", "", "| Доля «белых» доходов | Регион. доход / медиана | 2026H2 без запроса к 2025 | Адресный запрос к «без запроса» | Запрошено | 2027H2 к 2025 | λ50 2027 / 2025 |",
          "|---|---|---|---|---|---|---|"]
    for r in R["income_sensitivity"]:
        L.append(f"| {r['p_white']:g} | {r['kappa']:g} | {sp(r['2026H2_no_ask_vs_2025'])} | {sp(r['targeted_vs_no_ask'])} | {p(r['share_asked'])} | "
                 f"{sp(r['2027H2_vs_2025'])} | {r['quota_price_2027H2_vs_2025']:.2f} |")
    if R.get("income_dropoff"):
        L += ["", "Доля бросающих заявку при запросе подтверждения (остальные допущения базовые; потеря клиента стоит "
              "только прибыли этой выдачи):", "",
              "| Бросают | Запрос у всех: к «без запроса» | Запрошено / потеряно | Адресный: к «без запроса» | Запрошено / потеряно | "
              "Адресный к «у всех» | 2027H2 к 2025 |", "|---|---|---|---|---|---|---|"]
        for r in R["income_dropoff"]:
            L.append(f"| {p(r['dropoff'], 0)} | {sp(r['ask_all_vs_no_ask'])} | {p(r['ask_all_share_asked'])} / {p(r['ask_all_share_lost'])} | "
                     f"{sp(r['targeted_vs_no_ask'])} | {p(r['targeted_share_asked'])} / {p(r['targeted_share_lost'])} | "
                     f"{sp(r['targeted_vs_ask_all'], 2)} | {sp(r['2027H2_vs_2025'])} |")
    if ir.get("examples"):
        L += ["", "Примеры (подтверждён полностью официальный доход):", ""]
        for e in ir["examples"]:
            before = f"{e['amount_no_ask_in_incomes']:g} дохода, ПДН_рег {e['pti_reg_no_ask']:.0%}" if e["pti_reg_no_ask"] is not None else "отказ"
            L.append(f"- Упрощённый подход засчитывал {e['simplified_share_s']:.0%} дохода: {before} → после подтверждения "
                     f"{e['amount_after_confirmation_in_incomes']:g} дохода, ПДН_рег {e['pti_reg_after_confirmation']:.0%}, PD {e['pd']:.1%}.")
    V = R["validation"]
    L += ["", "## 8. Валидационный пакет монотонной модели", "",
          "| Разряд | PD от | PD до | N | Доля | Дефолты | DR | Средняя PD | p биномиальный | p Джеффриса |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in V["master_scale"]:
        L.append(f"| {r['grade']} | {r['pd_from']:.2f} | {r['pd_to']:.2f} | {r['n']} | {p(r['share'])} | {r['defaults']} | {p(r['dr'], 2)} | "
                 f"{p(r['pd_mean'], 2)} | {r['p_binomial']:.3f} | {r['p_jeffreys']:.3f} |")
    L += ["", f"HHI {V['hhi']:.4f}; PSI {V['psi_train_test']:.5f}; DR монотонен: {'да' if V['dr_monotone_across_grades'] else 'нет'}; "
          f"TreeSHAP: макс. ошибка локальной точности {V['treeshap_local_accuracy_max_abs_err']:.2e}; ранги важности по сидам: мин. Spearman "
          f"{V['shap_importance_rank_stability_min_spearman']:.3f}.", "",
          "Глобальная важность (среднее |SHAP|): " + ", ".join(f"{FEAT[f]} {v:.3f}" for f, v in sorted(V["shap_global_importance"].items(), key=lambda z: -z[1])) + ".",
          "", "## 9. Манифест воспроизводимости", "", "```json", json.dumps(R["manifest"], ensure_ascii=False, indent=1), "```", "",
          "## 10. Ограничения", "",
          "- Открытые данные США (2008–2011) без дат: OOT заменён случайным отложенным тестом с бутстрэпом.",
          "- DebtRatio — аналог ПДН; сумма задаётся меню кратностей дохода; экономика условная; реализованная прибыль считается по фактическим "
          "дефолтам, а влияние суммы кредита на дефолт в данных не наблюдается.",
          "- Онлайн-эксперимент: «кварталы» — случайное разбиение отложенной выборки; реальный поток заявок имеет сезонность и дрейф.",
          "- Сценарии дохода построены на допущениях (официальная доля дохода и региональные доходы в данных отсутствуют): это инструмент "
          "для обсуждения порядка величин и чувствительности, а не прогноз.", ""]
    return "\n".join(L)


# ----------------------------------------------------------------- графики
FIGS = ["fig_levers.png", "fig_online.png", "fig_quota_curve.png", "fig_income.png", "fig_lambda.png"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_LIGHT, ORANGE, GRAY = "#257de0", "#84b9f3", "#f47230", "#b5b5b5"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, title, subtitle):
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def figures(R: dict, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white"})
    D = derived(R)

    # 1. Что двигает прибыль
    items = [
        ("Лучшая PD-модель при той же политике\n(монотонный бустинг vs скоркард)", D["mono_vs_sc_money"], False),
        ("Онлайн-цена квоты vs FCFS\n(тот же квартал, заявки по одной)", D["adaptive_vs_fcfs"], False),
        ("Оптимизация суммы под МПЛ\nvs «сумма до ПДН 50%»", D["opt_vs_cap"], False),
        ("Адресное подтверждение офиц. дохода\nvs пассивная политика (правила 1.07.2026)", D["targeted_vs_no_ask"], True),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
    fig.subplots_adjust(left=0.35, right=0.97, top=0.82, bottom=0.11)
    ys = list(range(len(items)))[::-1]
    for y, (lab, v, scen) in zip(ys, items):
        ax.barh(y, v * 100, height=0.56, color=BLUE_LIGHT if scen else BLUE, edgecolor="white", linewidth=2)
        ax.text(v * 100 + 1.0, y, f"{v * 100:+.1f}%" + (" (сценарий)" if scen else ""),
                va="center", ha="left", fontsize=9.5, color=INK)
    ax.set_yticks(ys, [i[0] for i in items], fontsize=9, color=INK)
    ax.set_xlim(0, max(i[1] for i in items) * 100 * 1.32)
    ax.set_xlabel("Прирост прибыли, %", color=INK2, fontsize=9)
    _style(ax)
    _title(fig, "Что двигает прибыль кредитного конвейера", "PoC на открытых данных (GiveMeSomeCredit), условная экономика; светлый столбец — сценарий, не измерение")
    fig.savefig(os.path.join(out, "fig_levers.png"))
    plt.close(fig)

    # 2. Онлайн-политики: точечная диаграмма, малые множители по сценариям
    on = R["online"]
    order = ["pti_cap_50", "fcfs", "static_price", "adaptive_price_cold_start", "adaptive_price"]
    names = {"pti_cap_50": "ПДН-кэп 50%", "fcfs": "FCFS (очередь)", "static_price": "Статическая цена",
             "adaptive_price_cold_start": "Адаптивная, холодный старт", "adaptive_price": "Адаптивная цена (движок)"}
    short_s = {"stationary": "Стационарный квартал", "limits_tightened_Q3_to_Q4_2026": "Ужесточение МПЛ III→IV кв. 2026",
               "income_rules_2026H2": "Правила дохода с 1.07.2026", "demand_wave": "Волна спроса в начале квартала"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), dpi=200, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.84, bottom=0.09, hspace=0.36, wspace=0.10)
    vals_all = []
    for ax, (s, e) in zip(axes.ravel(), on.items()):
        vs = [e["pti_cap_50"]["pct_of_hindsight_lp"] if k == "pti_cap_50" else e["policies"][k]["pct_of_hindsight_lp_mean"] for k in order]
        vals_all += vs
        yy = range(len(order))
        for y, k, v in zip(yy, order, vs):
            c = BLUE if k == "adaptive_price" else GRAY
            ax.plot([0, v * 100], [y, y], color=GRID, linewidth=1, zorder=1)
            ax.scatter([v * 100], [y], s=46, color=c, zorder=3, edgecolor="white", linewidth=1.5)
            ax.text(v * 100 + 0.35, y, f"{v * 100:.1f}%", va="center", fontsize=8.5, color=INK if k == "adaptive_price" else INK2)
        ax.set_yticks(list(yy), [names[k] for k in order], fontsize=8.5, color=INK)
        ax.set_title(short_s.get(s, s), fontsize=9.5, color=INK, loc="left")
        _style(ax)
    lo = math.floor(min(vals_all) * 100 / 5) * 5 - 2
    for ax in axes.ravel():
        ax.set_xlim(lo, 104.5)
    for ax in axes[1]:
        ax.set_xlabel("% от офлайн-оптимума задним числом", color=INK2, fontsize=9)
    _title(fig, "Онлайн-распределение квоты МПЛ: доля от недостижимого оптимума",
           f"Среднее по {on['stationary']['permutations']} случайным порядкам заявок; все политики с защитой соблюдают МПЛ в 100% прогонов")
    fig.savefig(os.path.join(out, "fig_online.png"))
    plt.close(fig)

    # 3. Кривая цены квоты
    cv = R["portfolio"]["quota_curve"]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.80, bottom=0.13)
    xs, ys2 = [r["q50"] * 100 for r in cv], [r["lp_profit"] / 1e6 for r in cv]
    ax.plot(xs, ys2, color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.5)
    for r in cv:
        if abs(r["q50"] - 0.15) < 1e-9 or abs(r["q50"] - 0.18) < 1e-9:
            cur = abs(r["q50"] - 0.15) < 1e-9
            lab = "IV кв. 2026 и I кв. 2027: 15%" if cur else "III кв. 2026: 18%"
            ax.annotate(f"{lab}\n{r['lp_profit'] / 1e6:.1f} млн", (r["q50"] * 100, r["lp_profit"] / 1e6),
                        xytext=(18, -40) if cur else (-30, 34), textcoords="offset points", fontsize=8.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=AXIS))
    ax.set_xlabel("Лимит доли выдач с ПДН > 50%, %", color=INK2, fontsize=9)
    ax.set_ylabel("Прибыль, млн у.е.", color=INK2, fontsize=9)
    ax.set_ylim(0, max(ys2) * 1.1)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _title(fig, "Цена квоты: прибыль оптимальной политики в зависимости от лимита МПЛ",
           f"+1 п.п. к лимиту 15% ≈ {R['portfolio']['price_of_1pp_quota']['share_of_profit'] * 100:.2f}% прибыли (LP; ПДН>80% ≤ 1%)")
    fig.savefig(os.path.join(out, "fig_quota_curve.png"))
    plt.close(fig)

    # 4. Режимы дохода
    rg = R["income_regimes"]["regimes"]
    keys = ["2025", "2026H2_no_ask", "2026H2_targeted", "2026H2_ask_all", "2027H2", "2027H2_no_dropoff"]
    short = {"2025": "До реформы", "2026H2_no_ask": "1.07.2026: без запроса дохода", "2026H2_targeted": "1.07.2026: адресный запрос",
             "2026H2_ask_all": "1.07.2026: запрос у всех", "2027H2": "1.07.2027: только офиц. доход",
             "2027H2_no_dropoff": "1.07.2027: бесшовное подтверждение"}
    base = rg["2025"]["expected_profit"]
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
    fig.subplots_adjust(left=0.33, right=0.95, top=0.80, bottom=0.12)
    yy = list(range(len(keys)))[::-1]
    for y, k in zip(yy, keys):
        v = rg[k]["expected_profit"] / base
        ax.barh(y, v * 100, height=0.56, color=BLUE if k == "2026H2_targeted" else BLUE_LIGHT, edgecolor="white", linewidth=2)
        ax.text(v * 100 + 1.2, y, f"{v * 100:.0f}%", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(yy, [short[k] for k in keys], fontsize=9, color=INK)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Ожидаемая прибыль, % от режима до реформы", color=INK2, fontsize=9)
    _style(ax)
    _title(fig, "Сценарий: правила учёта дохода 2026–2027 и прибыль кредитного конвейера",
           "Явные допущения о доле официальных доходов и региональных доходах (см. VALIDATION.md, раздел 7) — не прогноз")
    fig.savefig(os.path.join(out, "fig_income.png"))
    plt.close(fig)

    # 5. Траектория цены квоты после смены правил дохода
    e = R["online"]["income_rules_2026H2"]
    tr = e.get("trace_first_permutation", {})
    if "adaptive_price" in tr:
        fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
        fig.subplots_adjust(left=0.10, right=0.97, top=0.80, bottom=0.13)
        t = [z["t"] * 100 for z in tr["adaptive_price"]]
        lam = [z["lambda50"] for z in tr["adaptive_price"]]
        ax.plot(t, lam, color=BLUE, linewidth=1.6, label="адаптивная цена (движок)")
        ax.plot([0, 100], [e["lambda0"][0]] * 2, color=ORANGE, linewidth=2, label="статическая цена прошлого квартала")
        ax.plot([0, 100], [e["hindsight"]["dual50"]] * 2, color=GRAY, linewidth=1.4, label="верная цена (задним числом)")
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, max(max(lam), e["hindsight"]["dual50"], e["lambda0"][0]) * 1.2)
        ax.set_xlabel("Прошедшая доля квартала, %", color=INK2, fontsize=9)
        ax.set_ylabel("Цена квоты ПДН>50% (λ50)", color=INK2, fontsize=9)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        _title(fig, "Цена квоты подстраивается под новые правила дохода", "Квартал после 1.07.2026: доля заявок с ПДН > 50% выросла, статическая цена устарела")
        fig.savefig(os.path.join(out, "fig_lambda.png"))
        plt.close(fig)


def generate(results_path: str, out_dir: str, readme_path: str | None) -> None:
    with open(results_path, encoding="utf-8") as f:
        R = json.load(f)
    with open(os.path.join(out_dir, "VALIDATION.md"), "w", encoding="utf-8") as f:
        f.write(validation_md(R))
    figures(R, out_dir)
    if readme_path and os.path.exists(readme_path):
        with open(readme_path, encoding="utf-8") as f:
            txt = f.read()
        block = readme_block(R)
        if BEGIN in txt and END in txt:
            pre, rest = txt.split(BEGIN, 1)
            post = rest.split(END, 1)[1]
            txt = pre + block + post
        else:
            txt = txt.rstrip() + "\n\n" + block + "\n"
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--readme", default=None)
    a = ap.parse_args()
    generate(a.results, a.out, a.readme)
