"""Квоты МПЛ: офлайн-решение в пределах лимитов, онлайн-защита держит инвариант на каждом шаге."""
import numpy as np

from pcd import income as IN
from pcd import online as OL
from pcd import portfolio as PF

Q = (0.15, 0.01)


def _options(n=600, M=5, seed=0):
    rng = np.random.default_rng(seed)
    inc = rng.uniform(1000, 10000, n)
    dr = rng.uniform(0.0, 0.7, n)
    a = PF.MENU[None, :M] * inc[:, None]
    pti = dr[:, None] + PF.MENU[None, :M] * PF.ANNUITY
    PDm = np.clip(0.02 + 0.08 * pti + rng.normal(0, 0.01, (n, M)), 0.001, 0.9)
    pi = a * ((1 - PDm) * PF.MARGIN - PDm * PF.LOSS)
    y = (rng.random(n) < PDm[:, 2]).astype(float)
    return a, pti, PDm, pi, y


def test_offline_solution_respects_limits_and_bound():
    a, pti, PDm, pi, y = _options()
    ch, info = PF.solve(a, pti, pi, *Q)
    ev = PF.evaluate(ch, a, pti, PDm, pi, y)
    assert ev["share_pti_gt50"] <= Q[0] + 1e-9 and ev["share_pti_gt80"] <= Q[1] + 1e-9
    assert info["int_profit"] <= info["lp_profit"] + 1e-6
    assert info["dual50"] >= 0 and info["dual80"] >= 0


def _prefix_ok(choice, order, a, pti):
    V = V50 = V80 = 0.0
    for i in order:
        m = choice[i]
        if m < 0:
            continue
        V += a[i, m]
        V50 += a[i, m] * (pti[i, m] > 0.5)
        V80 += a[i, m] * (pti[i, m] > 0.8)
        if V50 > Q[0] * V + 1e-6 or V80 > Q[1] * V + 1e-6:
            return False
    return True


def test_online_guard_keeps_limits_at_every_prefix():
    a, pti, PDm, pi, y = _options(seed=1)
    opts = OL._option_lists(a, pi, OL.consumption(a, pti, Q))
    rng = np.random.default_rng(0)
    for trial in range(5):
        order = rng.permutation(a.shape[0])
        for kw in (dict(myopic=True), dict(lam0=[0.05, 0.01]),
                   dict(lam0=[0.0, 0.0], eta=[0.01, 0.01], adapt=True)):
            ch, *_ = OL.run_policy(opts, a.shape[0], 2, order, guard=True, abar=float(a.mean()), **kw)
            assert _prefix_ok(ch, order, a, pti)


def test_without_guard_myopic_policy_violates():
    a, pti, PDm, pi, y = _options(seed=2)
    opts = OL._option_lists(a, pi, OL.consumption(a, pti, Q))
    ch, *_ = OL.run_policy(opts, a.shape[0], 2, np.arange(a.shape[0]), myopic=True, guard=False)
    ev = OL.evaluate(ch, a, pti, PDm, pi, y, Q)
    assert not ev["compliant"]


def test_income_regime_rules():
    Y = np.array([1000.0, 3000.0, 6000.0, 9000.0])
    asm = IN.IncomeAssumptions(p_white=0.5, p_zero=0.25, known=0.5, dropoff=0.5, seed=3)
    P = IN.population(Y, asm)
    r25, _ = IN.rho("2025", P)
    assert np.all(r25 == 1)
    r26, lost26 = IN.rho("2026H2", P)
    s = 0.9 * np.minimum(1.0, P["R"] / Y)
    expect = np.where(P["known"], np.maximum(P["omega"], s), s)
    assert np.allclose(r26, expect) and not lost26.any()
    asked = np.ones(4, bool)
    r26a, lost26a = IN.rho("2026H2", P, asked=asked)
    assert np.all(lost26a == (~P["known"] & P["drop"]))
    r27, lost27 = IN.rho("2027H2", P)
    assert np.allclose(r27, P["omega"]) and np.all(lost27 == (~P["known"] & P["drop"]))
    pti = np.full((4, 2), 0.4)
    reg = IN.regulatory_pti(pti, np.array([1.0, 0.5, 0.0, 0.8]))
    assert np.allclose(reg[:2, 0], [0.4, 0.8]) and np.isinf(reg[2, 0])
