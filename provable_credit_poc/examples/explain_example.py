"""Пример для объяснения: как прототип считает рейтинг и решение для конкретных заёмщиков.

Повторяет обучение из src/run_all.py (те же разбиение, сиды и калибровка), затем считает
для нескольких условных заёмщиков: баллы скоркарда по факторам, PD трёх моделей, разряд
мастер-шкалы и варианты суммы с ПДН, PD, прибылью и ценой квоты.

Запуск из папки provable_credit_poc (аргумент — путь к ней):
    .venv/bin/python -I examples/explain_example.py . > examples/explain_out.txt
Разбор результата простыми словами — в ../project_explained_simply.md.
"""
import json
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
sys.path.insert(0, ROOT + "/src")

from pcd import data as D, models as MD, portfolio as PF  # noqa: E402
from pcd.validation import CUTS  # noqa: E402

X, y, _ = D.load_gmsc(ROOT + "/data/gmsc/dataset_46929.pq")
tr, va, te = D.split(y)
F, dirs = D.FEATURES, D.MONOTONE
Xtr, Xva = X.iloc[tr], X.iloc[va]
ytr, yva = y[tr], y[va]
sc = MD.train_scorecard(Xtr, ytr, dirs)
bm = MD.train_lgb(Xtr, ytr, Xva, yva, [dirs[f] for f in F], seed=0)
bf = MD.train_lgb(Xtr, ytr, Xva, yva, None, seed=0)
raw = {
    "scorecard": lambda A: sc.predict_proba(pd.DataFrame(A, columns=F))[:, 1],
    "lgb_mono": lambda A: bm.predict(A, num_iteration=bm.best_iteration),
    "lgb_free": lambda A: bf.predict(A, num_iteration=bf.best_iteration),
}
Ava = Xva.to_numpy()
M = {k: MD.PDModel(k, fn, MD.fit_isotonic(fn(Ava), yva)) for k, fn in raw.items()}
print("trees", bm.best_iteration, bf.best_iteration)

people = {
    "Анна": dict(util=0.10, age=45, dpd30=0, dpd60=0, dpd90=0, debt_ratio=0.25, income=6000, open_lines=7, re_lines=1, dependents=1),
    "Борис": dict(util=0.95, age=29, dpd30=1, dpd60=0, dpd90=0, debt_ratio=0.30, income=3500, open_lines=4, re_lines=0, dependents=0),
    "Анна_90": dict(util=0.10, age=45, dpd30=0, dpd60=0, dpd90=1, debt_ratio=0.25, income=6000, open_lines=7, re_lines=1, dependents=1),
    "Галина": dict(util=0.40, age=38, dpd30=0, dpd60=0, dpd90=0, debt_ratio=0.45, income=4500, open_lines=6, re_lines=1, dependents=2),
}
tbl = sc.table(style="detailed")
out = {}
LAM = (0.1087, 0.0182)
for name, p in people.items():
    row = pd.DataFrame([[p[f] for f in F]], columns=F)
    pts = {}
    for f in F:
        ob = sc.binning_process_.get_binned_variable(f)
        idx = int(ob.transform(row[f].to_numpy(), metric="indices")[0])
        r = tbl[(tbl["Variable"] == f) & (tbl["Bin id"] == idx)].iloc[0]
        pts[f] = (str(r["Bin"]), round(float(r["Points"]), 1))
    S = float(sum(v[1] for v in pts.values()))
    S_model = float(sc.score(row)[0])
    pd_formula = 1.0 / (1.0 + 50.0 * 2.0 ** ((S_model - 600.0) / 20.0))
    A = row.to_numpy(dtype=float)
    pds = {k: (float(m.raw(A)[0]), float(m.pd(A)[0])) for k, m in M.items()}
    pm = pds["lgb_mono"][1]
    grade = int(np.searchsorted(np.array(CUTS), pm, side="right") + 1)
    valid, a, pti, PDm, pi = PF.build_options(A, F, M["lgb_mono"].pd)
    opts = []
    for j, mm in enumerate(PF.MENU):
        pen = LAM[0] * a[0, j] * ((pti[0, j] > 0.5) - 0.15) + LAM[1] * a[0, j] * ((pti[0, j] > 0.8) - 0.01)
        opts.append(dict(m=float(mm), amount=float(a[0, j]), pti=round(float(pti[0, j]), 3), pd=round(float(PDm[0, j]), 4),
                         profit=round(float(pi[0, j]), 1), quota_cost=round(float(pen), 1), score=round(float(pi[0, j] - pen), 1)))
    best = max(opts, key=lambda o: o["score"])
    out[name] = dict(points=pts, score_sum=round(S, 1), score_model=round(S_model, 1), pd_formula=round(pd_formula, 4),
                     pd_raw_cal={k: (round(v[0], 4), round(v[1], 4)) for k, v in pds.items()}, grade=grade,
                     options=opts, choice=best if best["score"] > 0 else None)
print(json.dumps(out, ensure_ascii=False, indent=1))
print("ANNUITY", PF.ANNUITY, "CUTS", CUTS)
