"""Независимая проверка утверждений PoC по results/results.json.

Жёсткие проверки -- свойства, которые обязаны выполняться (сертификаты, соблюдение МПЛ,
верхние границы, актуальность README). Информационные -- эмпирические сравнения, которые
отчёт формулирует как результат этого прогона; если они не выполнены, текст нужно менять.
Код возврата 1, если не прошла хотя бы одна жёсткая проверка.

    python -I src/verify_claims.py --results results/results.json --readme README.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import report as RP  # noqa: E402

GUARDED = ("fcfs", "static_price", "adaptive_price", "adaptive_price_cold_start")
LIMITS = {"opt_Q3_2026_limits[lgb_mono]": (0.18, 0.03)}


def checks(R: dict, readme: str | None):
    out = []

    def add(name, ok, detail, hard=True):
        out.append((name, bool(ok), detail, hard))

    c = R["certificates"]
    add("монотонная модель сертифицирована по всем факторам",
        all(v["certified_monotone"] for v in c["lgb_mono"].values()),
        f"{sum(v['trees_violating'] for v in c['lgb_mono'].values())} деревьев с нарушением")
    add("скоркард сертифицирован", all(v["certified_monotone"] for v in c["scorecard"].values()), "аддитивная проверка")
    add("детектор находит нарушения у свободной модели", any(not v["certified_monotone"] for v in c["lgb_free"].values()),
        ", ".join(f"{f}:{v['trees_violating']}" for f, v in c["lgb_free"].items()))
    mono_rev = max(v["share_reversal_gt_1pp"] for v in R["counterexamples"]["lgb_mono"].values())
    add("у монотонной модели нет разворотов PD > 1 п.п.", mono_rev == 0.0, f"макс. доля {mono_rev}")
    add("рекомендации точные (без прореживания сетки)", R["recourse"]["all_exact"], "")
    pol = R["portfolio"]["policies"]
    bad = []
    for k, v in pol.items():
        q50, q80 = LIMITS.get(k, (0.15, 0.01))
        if v["share_pti_gt50"] > q50 + 1e-9 or v["share_pti_gt80"] > q80 + 1e-9:
            bad.append(k)
    add("офлайн-политики соблюдают МПЛ", not bad, "нарушают: " + ", ".join(bad) if bad else "все в пределах")
    gap = max(v.get("gap_vs_lp_bound", 0.0) for v in pol.values())
    add("разрыв целого решения с LP-границей ≤ 0.1%", gap <= 1e-3, f"{gap:.5%}")
    pq = R["portfolio"]["price_of_1pp_quota"]
    rel = abs(pq["dual_estimate"] - pq["finite_difference"]) / abs(pq["finite_difference"])
    add("двойственная цена квоты совпадает с конечной разностью (±2%)", rel <= 0.02, f"расхождение {rel:.2%}")
    for s, e in R["online"].items():
        comp = {k: e["policies"][k]["compliance_rate"] for k in GUARDED}
        add(f"онлайн [{s}]: политики с защитой соблюдают МПЛ в 100% прогонов", all(v == 1.0 for v in comp.values()),
            ", ".join(f"{k}={v:.2f}" for k, v in comp.items()))
        mx = max(e["policies"][k]["pct_of_hindsight_lp_mean"] for k in GUARDED)
        add(f"онлайн [{s}]: ни одна допустимая политика не выше LP-границы", mx <= 1 + 1e-9, f"макс. {mx:.4f}")
        a, f = e["policies"]["adaptive_price"], e["policies"]["fcfs"]
        add(f"онлайн [{s}]: движок прибыльнее FCFS", a["expected_profit_mean"] > f["expected_profit_mean"],
            f"{a['pct_of_hindsight_lp_mean']:.4f} против {f['pct_of_hindsight_lp_mean']:.4f}", hard=False)
        st = e["policies"]["static_price"]
        add(f"онлайн [{s}]: адаптивная цена не хуже статической", a["expected_profit_mean"] >= st["expected_profit_mean"],
            f"{a['pct_of_hindsight_lp_mean']:.4f} против {st['pct_of_hindsight_lp_mean']:.4f}", hard=False)
    rg = R["income_regimes"]["regimes"]
    badr = [k for k, v in rg.items() if v["share_pti_gt50"] > 0.15 + 1e-9 or v["share_pti_gt80"] > 0.01 + 1e-9]
    add("сценарии дохода: решения соблюдают МПЛ", not badr, ", ".join(badr) if badr else "все в пределах")
    dro = R.get("income_dropoff", [])
    if dro:
        add("адресный запрос теряет не больше клиентов, чем запрос у всех (при любой доле бросающих)",
            all(r["targeted_share_lost"] <= r["ask_all_share_lost"] + 1e-12 for r in dro),
            ", ".join(f"{r['dropoff']:.0%}: {r['targeted_share_lost']:.3f} ≤ {r['ask_all_share_lost']:.3f}" for r in dro))
        hi = [r for r in dro if r["dropoff"] >= 0.2]
        add("при доле бросающих ≥ 20% адресный запрос прибыльнее запроса у всех",
            bool(hi) and all(r["targeted_vs_ask_all"] > 0 for r in hi),
            ", ".join(f"{r['dropoff']:.0%}: {r['targeted_vs_ask_all']:+.2%}" for r in hi), hard=False)
    V = R["validation"]
    add("TreeSHAP: локальная точность ≤ 1e-9", V["treeshap_local_accuracy_max_abs_err"] <= 1e-9,
        f"{V['treeshap_local_accuracy_max_abs_err']:.2e}")
    add("стабильность к сидам: σ(Gini) ≤ 0.002", R["seed_stability"]["mono"]["std"] <= 0.002,
        f"{R['seed_stability']['mono']['std']:.5f}")
    if readme is not None:
        with open(readme, encoding="utf-8") as fh:
            txt = fh.read()
        ok = RP.BEGIN in txt and RP.END in txt and RP.readme_block(R) in txt
        add("блок результатов README совпадает с results.json", ok, "перегенерируйте src/report.py" if not ok else "актуален")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--readme", default=None)
    a = ap.parse_args()
    with open(a.results, encoding="utf-8") as fh:
        R = json.load(fh)
    res = checks(R, a.readme)
    for name, ok, detail, hard in res:
        tag = ("OK  " if ok else "FAIL") if hard else ("ok  " if ok else "note")
        print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""))
    failed = [r for r in res if r[3] and not r[1]]
    print(f"\nЖёстких проверок: {sum(1 for r in res if r[3])}, не прошло: {len(failed)}; "
          f"информационных: {sum(1 for r in res if not r[3])}, не подтвердилось: {sum(1 for r in res if not r[3] and not r[1])}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
