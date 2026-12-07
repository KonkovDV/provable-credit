"""Точные рекомендации: не хуже плотного перебора и честное «пути нет»."""
import itertools

import lightgbm as lgb
import numpy as np

from pcd import data as D
from pcd import recourse as RC
from pcd import verify as VF

F = D.FEATURES


def _model(seed=0, n=8000):
    rng = np.random.default_rng(seed)
    X = np.column_stack([
        rng.uniform(0, 1.5, n), rng.integers(21, 80, n), rng.poisson(0.3, n), rng.poisson(0.1, n),
        rng.poisson(0.1, n), rng.uniform(0, 1.2, n), rng.uniform(1000, 15000, n), rng.integers(0, 20, n),
        rng.integers(0, 4, n), rng.integers(0, 4, n)]).astype(float)
    logit = (1.8 * X[:, 0] + 1.5 * X[:, 5] - 0.00012 * X[:, 6] + 0.05 * X[:, 7] + 0.9 * X[:, 4]
             - 0.02 * (X[:, 1] - 40) - 2.2)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    mono = [D.MONOTONE[f] for f in F]
    mono[F.index("open_lines")] = 1
    params = dict(objective="binary", learning_rate=0.1, num_leaves=7, min_child_samples=40, verbose=-1,
                  deterministic=True, force_row_wise=True, num_threads=1, seed=0, max_bin=31,
                  monotone_constraints=mono, monotone_constraints_method="intermediate")
    return lgb.train(params, lgb.Dataset(X, y, params={"max_bin": 31}), num_boost_round=30), X


def _brute(x, pd_fn, tau):
    """Плотный перебор в тех же границах действий (сетка грубее порогов модели)."""
    j = {f: F.index(f) for f in RC.ACTIONS}
    u0, d0, i0, l0 = x[j["util"]], x[j["debt_ratio"]], x[j["income"]], x[j["open_lines"]]
    U = np.unique(np.r_[np.arange(u0, -1e-12, -0.05), 0.0]) if u0 > 0 else np.array([u0])
    Dd = np.unique(np.r_[np.arange(d0, -1e-12, -0.05), 0.0]) if d0 > 0 else np.array([d0])
    I = i0 * (1 + np.linspace(0, 0.30, 16))
    Ll = np.arange(l0, max(0.0, l0 - 5) - 0.5, -1.0)
    combos = np.array(list(itertools.product(U, Dd, I, Ll)))
    Xg = np.repeat(x[None, :], len(combos), axis=0)
    Xg[:, j["util"]], Xg[:, j["debt_ratio"]], Xg[:, j["income"]], Xg[:, j["open_lines"]] = combos.T
    p = pd_fn(Xg)
    cost = ((u0 - combos[:, 0]) / 0.1 + (d0 - combos[:, 1]) / 0.1 + (combos[:, 2] / i0 - 1) / 0.1 * 2.0
            + (l0 - combos[:, 3]) * 0.5)
    feas = p <= tau
    return (float(cost[feas].min()) if feas.any() else None), feas.any()


def test_exact_recourse_not_worse_than_dense_search():
    b, X = _model()
    pd_fn = b.predict
    T = VF.thresholds(b, len(F))
    p = pd_fn(X)
    tau = float(np.quantile(p, 0.6))
    rej = np.nonzero(p > tau)[0][:12]
    checked = 0
    for i in rej:
        x = X[i].copy()
        opt = RC.optimal_recourse(x, pd_fn, F, T, tau)
        assert opt["exact"]
        best, any_feas = _brute(x, pd_fn, tau)
        if opt["feasible"]:
            x_new = x.copy()
            for f, (_, v) in opt["changes"].items():
                x_new[F.index(f)] = v
            assert pd_fn(x_new[None, :])[0] <= tau + 1e-12          # план действительно даёт одобрение
            if any_feas:
                assert opt["cost"] <= best + 1e-9                     # и не дороже плотного перебора
            checked += 1
        else:
            assert not any_feas                                       # «пути нет» подтверждается перебором
    assert checked > 0
