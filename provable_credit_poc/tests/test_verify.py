"""Сертификат монотонности: ловит внедрённое нарушение и подтверждает монотонную модель."""
import lightgbm as lgb
import numpy as np

from pcd import verify as VF

F = ["util", "debt_ratio"]
DIRS = {"util": 1, "debt_ratio": 1}
P = dict(objective="binary", learning_rate=0.1, num_leaves=7, min_child_samples=20, verbose=-1,
         deterministic=True, force_row_wise=True, num_threads=1, seed=0)


def _data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0, 2, n), rng.uniform(0, 3, n)])
    # по util риск немонотонен (синусоида), по debt_ratio -- растёт
    logit = 2.5 * np.sin(3.0 * X[:, 0]) + 0.8 * X[:, 1] - 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def _train(X, y, mono=None):
    params = dict(P)
    if mono is not None:
        params.update(monotone_constraints=mono, monotone_constraints_method="intermediate")
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=60)


def test_certificate_detects_planted_violation():
    X, y = _data()
    b = _train(X, y)
    cert = VF.certify_trees(b, F, DIRS)
    assert not cert["util"]["certified_monotone"]
    assert cert["util"]["trees_violating"] > 0


def test_certificate_confirms_monotone_model():
    X, y = _data()
    b = _train(X, y, mono=[1, 1])
    cert = VF.certify_trees(b, F, DIRS)
    assert all(v["certified_monotone"] for v in cert.values())


def test_counterexamples_agree_with_certificate():
    X, y = _data()
    free, mono = _train(X, y), _train(X, y, mono=[1, 1])
    for b, expect in ((free, True), (mono, False)):
        T = VF.thresholds(b, 2)
        cx = VF.counterexamples(lambda A, b=b: b.predict(A), X[:300].copy(), F, DIRS, T)
        assert (cx["util"]["share_reversal_gt_1pp"] > 0) == expect
        if not expect:
            assert cx["util"]["max_pd_reversal"] <= 1e-9 and cx["debt_ratio"]["max_pd_reversal"] <= 1e-9


def test_additive_certificate():
    grid = {"util": np.linspace(0, 2, 201), "debt_ratio": np.linspace(0, 3, 201)}
    ref = np.array([1.0, 1.0])
    good = VF.certify_additive(lambda A: A[:, 0] + 0.5 * A[:, 1], ref, F, DIRS, grid)
    bad = VF.certify_additive(lambda A: np.sin(3 * A[:, 0]) + A[:, 1], ref, F, DIRS, grid)
    assert good["util"]["certified_monotone"] and good["debt_ratio"]["certified_monotone"]
    assert not bad["util"]["certified_monotone"] and bad["debt_ratio"]["certified_monotone"]
