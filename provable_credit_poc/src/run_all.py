"""Полный прогон PoC: модели -> сертификаты -> рекомендации -> МПЛ-оптимизация ->
онлайн-распределение квоты -> сценарии дохода 2026/2027 -> валидация -> отчёты.

Запуск (из корня проекта):
    python -I src/run_all.py --data data/gmsc/dataset_46929.pq --out results
Все числа вычисляются этим скриптом и сохраняются в results/results.json. Отчёт
results/VALIDATION.md, графики и блок результатов в README.md генерируются из results.json
(src/report.py), руками числа никуда не вписываются; src/verify_claims.py перепроверяет их.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import report as RP  # noqa: E402
from pcd import data as D  # noqa: E402
from pcd import income as IN  # noqa: E402
from pcd import metrics as M  # noqa: E402
from pcd import models as MD  # noqa: E402
from pcd import online as OL  # noqa: E402
from pcd import portfolio as PF  # noqa: E402
from pcd import recourse as RC  # noqa: E402
from pcd import validation as VL  # noqa: E402
from pcd import verify as VF  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
TAU = 0.15            # порог одобрения по откалиброванной PD для блока рекомендаций
N_RECOURSE = 400      # сколько отказников разбираем в блоке рекомендаций
N_PROFILE = 5000      # сколько заявителей проверяем на контрпримеры
N_PERM = 20           # перестановок порядка заявок в онлайн-эксперименте


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R: dict = {}

    # ---------------- данные ----------------
    X, y, notes = D.load_gmsc(args.data)
    tr, va, te = D.split(y)
    F = D.FEATURES
    dirs = D.MONOTONE
    mono_vec = [dirs[f] for f in F]
    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    Ate = Xte.to_numpy()
    R["data"] = dict(notes, train=len(tr), valid=len(va), test=len(te),
                     sha256=D.sha256_file(args.data))
    log(f"данные: {notes}")

    # ---------------- модели ----------------
    sc = MD.train_scorecard(Xtr, ytr, dirs)
    sc_raw = lambda A: sc.predict_proba(pd.DataFrame(A, columns=F))[:, 1]  # noqa: E731
    boosters = {"mono": {}, "free": {}}
    for s in SEEDS:
        boosters["mono"][s] = MD.train_lgb(Xtr, ytr, Xva, yva, mono_vec, seed=s)
        boosters["free"][s] = MD.train_lgb(Xtr, ytr, Xva, yva, None, seed=s)
        log(f"seed {s}: mono {boosters['mono'][s].best_iteration} деревьев, "
            f"free {boosters['free'][s].best_iteration}")
    bm, bf = boosters["mono"][0], boosters["free"][0]
    raw = {
        "scorecard": sc_raw,
        "lgb_mono": lambda A: bm.predict(A, num_iteration=bm.best_iteration),
        "lgb_free": lambda A: bf.predict(A, num_iteration=bf.best_iteration),
    }
    Ava = Xva.to_numpy()
    models = {k: MD.PDModel(k, fn, MD.fit_isotonic(fn(Ava), yva)) for k, fn in raw.items()}
    p_raw = {k: m.raw(Ate) for k, m in models.items()}
    p_cal = {k: m.pd(Ate) for k, m in models.items()}

    # ---------------- качество ----------------
    R["quality"] = {k: M.summary(yte, p_raw[k], p_cal[k]) for k in models}
    R["bootstrap"] = M.bootstrap_gini(yte, p_raw, reference="scorecard", n=500)
    pm = M.bootstrap_gini(yte, {"lgb_free": p_raw["lgb_free"], "lgb_mono": p_raw["lgb_mono"]},
                          reference="lgb_free", n=500)
    R["price_of_monotonicity"] = pm["lgb_mono"]
    R["complexity"] = {
        "scorecard_bins": int(sum(len(sc.binning_process_.get_binned_variable(f).splits) + 1
                                  for f in F)),
        "lgb_mono_trees": int(bm.best_iteration), "lgb_free_trees": int(bf.best_iteration),
        "leaves_per_tree": 15,
    }
    # стабильность к случайности обучения (руководство ЕЦБ, п. 43(a))
    seed_g = {k: [M.gini(yte, boosters[k][s].predict(Ate, num_iteration=boosters[k][s].best_iteration))
                  for s in SEEDS] for k in boosters}
    R["seed_stability"] = {k: {"gini": v, "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
                           for k, v in seed_g.items()}
    log(f"качество: { {k: round(v['gini'], 4) for k, v in R['quality'].items()} }")

    # ---------------- формальная проверка монотонности ----------------
    R["certificates"] = {}
    for k, b in (("lgb_mono", bm), ("lgb_free", bf)):
        R["certificates"][k] = VF.certify_trees(b, F, dirs)
    rng = np.random.default_rng(7)
    prof_idx = rng.choice(len(te), size=min(N_PROFILE, len(te)), replace=False)
    Aprof = Ate[prof_idx]
    R["counterexamples"] = {}
    for k, b in (("lgb_mono", bm), ("lgb_free", bf)):
        T = VF.thresholds(b, len(F))
        R["counterexamples"][k] = VF.counterexamples(
            lambda A, b=b: b.predict(A, num_iteration=b.best_iteration), Aprof.copy(), F, dirs, T)
    ref_row = np.nanmedian(Xtr.to_numpy(), axis=0)
    grids = {}
    for f in F:
        if dirs[f] == 0:
            continue
        lo, hi = VF.DOMAIN.get(f, (np.nanmin(X[f]), np.nanmax(X[f])))
        splits = np.asarray(sc.binning_process_.get_binned_variable(f).splits, float)
        grids[f] = np.unique(np.concatenate([np.linspace(lo, hi, 2001), splits,
                                             np.nextafter(splits, np.inf)]))
    R["certificates"]["scorecard"] = VF.certify_additive(sc_raw, ref_row, F, dirs, grids)
    log("сертификаты и контрпримеры готовы")

    # ---------------- рекомендации клиенту ----------------
    pd_mono = models["lgb_mono"].pd
    rej = np.nonzero(p_cal["lgb_mono"] > TAU)[0]
    app = np.nonzero(p_cal["lgb_mono"] <= TAU)[0]
    med = {f: float(np.nanmedian(Ate[app, F.index(f)])) for f in RC.ACTIONS}
    pick = rng.choice(rej, size=min(N_RECOURSE, len(rej)), replace=False)
    Tm = VF.thresholds(bm, len(F))
    contrib = bm.predict(Ate[pick], num_iteration=bm.best_iteration, pred_contrib=True)
    rec_rows = []
    for r_i, i in enumerate(pick):
        x = Ate[i].copy()
        opt = RC.optimal_recourse(x, pd_mono, F, Tm, TAU)
        tip = RC.shap_tip(x, contrib[r_i], pd_mono, F, med, TAU)
        rec_rows.append({"test_row": int(i), "opt": opt, "tip": tip})
    feas = [r for r in rec_rows if r["opt"]["feasible"]]
    tips = [r for r in rec_rows if r["tip"].get("tip")]
    both = [r for r in feas if r["tip"].get("flipped")]
    R["recourse"] = {
        "tau": TAU, "approval_rate_test": float(len(app) / len(te)),
        "rejected_test": int(len(rej)), "analysed": len(rec_rows),
        "all_exact": all(r["opt"]["exact"] for r in rec_rows),
        "share_feasible": len(feas) / len(rec_rows),
        "share_certified_no_path": 1 - len(feas) / len(rec_rows),
        "median_cost_opt": float(np.median([r["opt"]["cost"] for r in feas])) if feas else None,
        "share_top_factor_immutable": float(np.mean([not r["tip"]["top_factor_actionable"]
                                                      for r in rec_rows])),
        "share_tip_given": len(tips) / len(rec_rows),
        "share_tip_flips": float(np.mean([r["tip"].get("flipped", False) for r in rec_rows])),
        "share_tip_flips_among_feasible": float(np.mean([r["tip"].get("flipped", False)
                                                          for r in feas])) if feas else None,
        "tip_vs_opt_cost_ratio_median": float(np.median([r["tip"]["cost"] / max(r["opt"]["cost"], 1e-9)
                                                          for r in both])) if both else None,
        "median_grid": float(np.median([r["opt"]["grid"] for r in rec_rows])),
    }
    ex = []
    for r in sorted(feas, key=lambda r: -r["opt"]["pd0"])[:40]:
        if not r["tip"].get("tip") or r["tip"]["flipped"]:
            continue
        x = Ate[r["test_row"]]
        ex.append({
            "test_row": r["test_row"],
            "pd_now": r["opt"]["pd0"],
            "shap_tip": RC.fmt_change(r["tip"]["tip"], r["tip"]["from_value"], r["tip"]["to_value"]),
            "shap_tip_pd": r["tip"]["pd_new"],
            "optimal_plan": "; ".join(RC.fmt_change(f, a, b) for f, (a, b) in r["opt"]["changes"].items()),
            "optimal_pd": r["opt"]["pd_new"], "optimal_cost": r["opt"]["cost"],
            "dpd90": float(x[F.index("dpd90")]), "age": float(x[F.index("age")]),
        })
        if len(ex) >= 5:
            break
    R["recourse_examples"] = ex
    log(f"рекомендации: {R['recourse']}")

    # ---------------- МПЛ-оптимизация портфеля ----------------
    R["portfolio"] = {"params": {"apr": PF.APR, "term": PF.TERM, "menu_incomes": PF.MENU.tolist(),
                                 "margin": PF.MARGIN, "loss": PF.LOSS, "q4_2026": PF.Q4_2026,
                                 "q3_2026": PF.Q3_2026}}
    opts = {}
    for k, m in models.items():
        valid, a, pti, PDm, pi = PF.build_options(Ate, F, m.pd)
        opts[k] = (valid, a, pti, PDm, pi)
    yv = yte[opts["lgb_mono"][0]]
    pol = {}
    for k in models:
        valid, a, pti, PDm, pi = opts[k]
        ch, info = PF.solve(a, pti, pi, *PF.Q4_2026)
        pol[f"opt[{k}]"] = dict(PF.evaluate(ch, a, pti, PDm, pi, yv), **info)
    valid, a, pti, PDm, pi = opts["lgb_mono"]
    pol["fixed_6x+quota_cut[lgb_mono]"] = PF.evaluate(
        PF.policy_fixed_amount(a, pti, pi, 2, *PF.Q4_2026), a, pti, PDm, pi, yv)
    pol["pti_cap_50[lgb_mono]"] = PF.evaluate(PF.policy_pti_cap(a, pti, pi), a, pti, PDm, pi, yv)
    ch3, info3 = PF.solve(a, pti, pi, *PF.Q3_2026)
    pol["opt_Q3_2026_limits[lgb_mono]"] = dict(PF.evaluate(ch3, a, pti, PDm, pi, yv), **info3)
    R["portfolio"]["policies"] = pol
    R["portfolio"]["applicants"] = int(valid.sum())
    curve = []
    for q in (0.0, 0.05, 0.10, 0.15, 0.16, 0.18, 0.25, 0.40, 1.0):
        _, inf = PF.solve(a, pti, pi, q, PF.Q4_2026[1], integer=False)
        curve.append({"q50": q, "lp_profit": inf["lp_profit"], "dual50": inf["dual50"]})
    R["portfolio"]["quota_curve"] = curve
    base = pol["opt[lgb_mono]"]
    lam = base["dual50"]
    R["portfolio"]["price_of_1pp_quota"] = {
        "dual_estimate": float(lam * 0.01 * base["volume"]),
        "finite_difference": float(curve[4]["lp_profit"] - curve[3]["lp_profit"]),
        "share_of_profit": float((curve[4]["lp_profit"] - curve[3]["lp_profit"]) / curve[3]["lp_profit"]),
    }
    log("портфель готов")

    # ---------------- сценарии дохода 2026H2 / 2027H2 (явные допущения) ----------------
    Yv = Ate[opts["lgb_mono"][0], F.index("income")]
    asm = IN.IncomeAssumptions()
    R["income_regimes"] = IN.scenarios(a, pti, PDm, pi, yv, Yv, PF.Q4_2026, asm)
    R["income_sensitivity"] = IN.sensitivity(a, pti, PDm, pi, yv, Yv, PF.Q4_2026, asm)
    R["income_dropoff"] = IN.dropoff_sensitivity(a, pti, PDm, pi, yv, Yv, PF.Q4_2026, asm)
    log(f"сценарии дохода: {R['income_regimes']['deltas']}")
    log("доля бросающих → адресный/все: " + ", ".join(
        f"{r['dropoff']:.0%}: {r['targeted_vs_ask_all']:+.2%}" for r in R["income_dropoff"]))

    # ---------------- онлайн-распределение квоты МПЛ ----------------
    # квартал A (прошлый) и квартал B (новый) -- случайное разбиение отложенных заявок
    perm = np.random.default_rng(3).permutation(a.shape[0])
    idx_A, idx_B = np.sort(perm[: a.shape[0] // 2]), np.sort(perm[a.shape[0] // 2:])
    r26, _ = IN.rho("2026H2", IN.population(Yv, asm))
    pti26 = IN.regulatory_pti(pti, r26)
    scen = {
        "stationary": dict(pti_A=pti, pti_B=pti, q_A=PF.Q4_2026, q_B=PF.Q4_2026),
        "limits_tightened_Q3_to_Q4_2026": dict(pti_A=pti, pti_B=pti, q_A=PF.Q3_2026, q_B=PF.Q4_2026),
        "income_rules_2026H2": dict(pti_A=pti, pti_B=pti26, q_A=PF.Q4_2026, q_B=PF.Q4_2026),
        "demand_wave": dict(pti_A=pti, pti_B=pti, q_A=PF.Q4_2026, q_B=PF.Q4_2026, wave=True),
    }
    R["online"] = {}
    for name, kw in scen.items():
        R["online"][name] = OL.experiment(a, kw["pti_A"], kw["pti_B"], PDm, pi, yv, idx_A, idx_B,
                                          kw["q_A"], kw["q_B"], n_perm=N_PERM, wave=kw.get("wave", False),
                                          seed=11, keep_trace=(name == "income_rules_2026H2"))
        pp = R["online"][name]["policies"]
        log(f"онлайн [{name}]: " + ", ".join(f"{k}={v['pct_of_hindsight_lp_mean']:.4f}/{v['compliance_rate']:.2f}"
                                             for k, v in pp.items()))

    # ---------------- валидационный пакет ----------------
    ms = VL.master_scale(p_cal["lgb_mono"], yte)
    p_tr = models["lgb_mono"].pd(Xtr.to_numpy())
    contrib_te = bm.predict(Ate[:5000], num_iteration=bm.best_iteration, pred_contrib=True)
    margin = bm.predict(Ate[:5000], num_iteration=bm.best_iteration, raw_score=True)
    imp = {}
    for s in SEEDS:
        b = boosters["mono"][s]
        c = b.predict(Ate[:5000], num_iteration=b.best_iteration, pred_contrib=True)
        imp[s] = np.abs(c[:, :-1]).mean(axis=0)
    rhos = [spearmanr(imp[s1], imp[s2]).statistic for i, s1 in enumerate(SEEDS) for s2 in SEEDS[i + 1:]]
    R["validation"] = {
        "master_scale": ms, "hhi": VL.hhi(ms), "psi_train_test": VL.psi(p_tr, p_cal["lgb_mono"]),
        "dr_monotone_across_grades": bool(all(ms[i]["dr"] <= ms[i + 1]["dr"]
                                              for i in range(len(ms) - 1) if ms[i + 1]["n"] > 0)),
        "treeshap_local_accuracy_max_abs_err": float(np.max(np.abs(contrib_te.sum(axis=1) - margin))),
        "shap_importance_rank_stability_min_spearman": float(np.min(rhos)),
        "shap_global_importance": {f: float(v) for f, v in zip(F, imp[0])},
    }
    R["manifest"] = VL.manifest(R["data"]["sha256"], {"split": 42, "lgb": SEEDS, "bootstrap": 0,
                                                      "sampling": 7},
                                {"train": len(tr), "valid": len(va), "test": len(te)},
                                {k: MD.booster_hash(boosters[k][0]) for k in boosters})
    tbl = sc.table(style="detailed")
    tbl.to_csv(os.path.join(args.out, "scorecard_points.csv"), index=False)
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=float)
    log("results.json записан")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RP.generate(os.path.join(args.out, "results.json"), args.out, os.path.join(root, "README.md"))
    log("VALIDATION.md, графики и блок README сгенерированы из results.json")


if __name__ == "__main__":
    main()
