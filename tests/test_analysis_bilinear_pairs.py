"""Unit tests for analysis/bilinear_pairs.py on synthetic pairs with a planted rank-2 asymmetric B (known answers)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import check_grad
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analysis_bilinear_pairs", ROOT / "analysis" / "bilinear_pairs.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)

D, N, RANK = 12, 1500, 2
OPT = dict(max_iter=2000, tol=1e-8)


def planted(seed=0, n=N):
    """Pairs whose label depends on x^T (P Q^T) y; the planted B is the same for every ``seed`` (which draws the data only)."""
    rb = np.random.default_rng(99)
    P, Q = rb.normal(size=(D, RANK)), rb.normal(size=(D, RANK))   # planted B = P Q^T (asymmetric)
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(n, D)), rng.normal(size=(n, D))
    z = 1.5 * np.sum((x @ P) * (y @ Q), axis=1) / np.sqrt(D)
    t = rng.random(n) < 1 / (1 + np.exp(-z))
    return x, y, t, (P, Q)


def test_pca_is_deterministic_and_orthonormal():
    x = planted()[0]
    m1, c1, s1 = bp.fit_pca(x, 5)
    m2, c2, s2 = bp.fit_pca(x, 5)
    assert np.array_equal(c1, c2) and s1 == s2
    assert np.allclose(c1.T @ c1, np.eye(5), atol=1e-10)


def test_known_answer_recovers_planted_rank_and_beats_chance():
    x, y, t, _ = planted()
    xt, yt, tt, _ = planted(seed=1)
    pca = bp.fit_pca(np.concatenate([x, y]), D)
    m = bp.fit_bilinear(x, y, t, RANK, 1e-4, pca, **OPT)
    assert roc_auc_score(tt, m.logit(xt, yt)) > 0.8
    # rank 1 cannot represent a rank-2 interaction: held-out loss must be worse (ablation direction)
    m1 = bp.fit_bilinear(x, y, t, 1, 1e-4, pca, **OPT)
    assert bp.log_loss(m, xt, yt, tt) < bp.log_loss(m1, xt, yt, tt) - 0.02


def test_interaction_not_additive():
    """Label depends only on the product x.By: a model of x and y separately (rank-0 interaction) has AUROC ~ 0.5."""
    x, y, t, _ = planted()
    xt, yt, tt, _ = planted(seed=1)
    s = np.sum(x * 0, axis=1)
    from sklearn.linear_model import LogisticRegression
    lin = LogisticRegression(C=1.0, max_iter=2000).fit(np.concatenate([x, y], axis=1), t)
    assert abs(roc_auc_score(tt, lin.predict_proba(np.concatenate([xt, yt], axis=1))[:, 1]) - 0.5) < 0.07


def test_train_label_shuffle_collapses_to_chance():
    x, y, t, _ = planted()
    xt, yt, tt, _ = planted(seed=1)
    pca = bp.fit_pca(np.concatenate([x, y]), D)
    m = bp.fit_bilinear(x, y, np.random.default_rng(0).permutation(t), RANK, 1e-2, pca, **OPT)
    assert abs(roc_auc_score(tt, m.logit(xt, yt)) - 0.5) < 0.07


def test_seed_determinism():
    x, y, t, _ = planted(n=300)
    pca = bp.fit_pca(x, 6)
    a = bp.fit_bilinear(x, y, t, 2, 1e-3, pca, **OPT)
    b = bp.fit_bilinear(x, y, t, 2, 1e-3, pca, **OPT)
    assert np.array_equal(a.logit(x, y), b.logit(x, y))


def test_asymmetric_planted_model_has_a_swap_gap():
    x, y, t, _ = planted()
    pca = bp.fit_pca(np.concatenate([x, y]), D)
    m = bp.fit_bilinear(x, y, t, RANK, 1e-4, pca, **OPT)
    assert np.abs(m.logit(x, y) - m.logit(y, x)).mean() > 0.1


def test_gradients_match_finite_differences():
    x, y, t, _ = planted(n=40)
    xp, yp, tf = x[:, :4], y[:, :4], t.astype(float)
    k, r, l2 = 4, 2, 0.1
    rng = np.random.default_rng(0)
    w0 = rng.normal(size=2 * k * r + 1)

    def f(w):
        U, V, b = w[:k * r].reshape(k, r), w[k * r:2 * k * r].reshape(k, r), w[-1]
        xu, yv = xp @ U, yp @ V
        loss, dz = bp._nll(np.sum(xu * yv, axis=1) + b, tf)
        gU, gV = xp.T @ (dz[:, None] * yv) + l2 * U, yp.T @ (dz[:, None] * xu) + l2 * V
        return loss + 0.5 * l2 * float(np.sum(U * U) + np.sum(V * V)), np.concatenate([gU.ravel(), gV.ravel(), [dz.sum()]])
    num = np.array([(f(w0 + e)[0] - f(w0 - e)[0]) / 2e-6 for e in 1e-6 * np.eye(len(w0))])
    assert np.allclose(num, f(w0)[1], atol=1e-6)


def test_doc_folds_keep_documents_whole():
    docs = np.array(list("aabbccddee"))
    f = bp.doc_folds(docs, 2, 0)
    for d in set(docs.tolist()):
        assert len(set(f[docs == d].tolist())) == 1
    assert set(f.tolist()) == {0, 1}


def test_subset_aggregators_known_answer():
    """Hand-built: the pair logits are read back, product / min follow by inspection; size 2 gives prod == min == pair prob."""
    rng = np.random.default_rng(0)
    xs = rng.normal(size=(6, D))
    pca = bp.fit_pca(xs, 3)
    k = 3
    m = bp.Bilinear(pca[0], pca[1], pca[2], rng.normal(size=(k, 2)), rng.normal(size=(k, 2)), 0.3)
    rows = [np.array([0, 1]), np.array([2, 3, 4]), np.array([1, 3, 5, 4])]
    s = bp.subset_scores(m, xs, rows)
    assert list(s["starts"]) == [0, 1, 4] and len(s["pair_logit"]) == 1 + 3 + 6
    z = s["pair_logit"]
    assert np.isclose(s["min_logit"][1], z[1:4].min())
    assert np.isclose(bp.prob_prod(s)[2], np.prod(1 / (1 + np.exp(-z[4:10]))))
    assert np.isclose(bp.prob_prod(s)[0], bp.prob_min(s)[0]) and np.isclose(bp.prob_min(s)[0], 1 / (1 + np.exp(-m.logit(xs[[0]], xs[[1]])[0])))
    assert np.all(bp.prob_prod(s) <= bp.prob_min(s) + 1e-12)
    # pair (a, b) in shown order is scored as (first, second); swap feeds (second, first)
    assert np.allclose(bp.subset_scores(m, xs, rows, swap=True)["pair_logit"][0], m.logit(xs[[1]], xs[[0]])[0])


def test_select_hparams_prefers_the_planted_rank():
    x, y, t, _ = planted()
    docs = np.array([f"d{i % 10}" for i in range(N)])
    pca = bp.fit_pca(np.concatenate([x, y]), D)
    r, l2, grid = bp.select_hparams(x, y, t, docs, pca, [1, 2], [1e-3], 3, OPT["max_iter"], OPT["tol"], 0)
    assert r == 2 and len(grid) == 2


def test_train_driver_known_answer_oof_and_platt():
    """Documents d0..d5, each with pairs and triples of one planted B; the driver picks rank 2, its out-of-fold scores come from
    models that never saw the document, and the Platt fits are monotone in the aggregator score."""
    x, y, t, _ = planted(n=600)
    xs = np.concatenate([x, y])                                   # span i of the first half pairs with span i + 600
    first, second = np.arange(600), np.arange(600) + 600
    docs = np.array([f"d{i % 6}" for i in range(600)])
    rows_all = [np.array([i, i + 600]) for i in range(600)]       # the subsets are the pairs themselves here
    cfg = {"pca_dim": D, "ranks": [1, 2], "l2s": [1e-3], "cv_folds": 3, "max_iter": 2000, "tol": 1e-8, "platt_C": 1.0}
    out = bp.train(xs, first, second, t, docs, rows_all, t, docs, cfg, 0)
    assert out["rank"] == 2 and set(out["platt"]) == {"prod", "min"}
    assert all(c.coef_[0, 0] > 0 for c in out["platt"].values())
    # for pairs prod == min == pair prob, so the out-of-fold log score is the log sigmoid of the held-out logit
    assert np.allclose(out["oof"]["log_prod"], bp._log_sigmoid(out["oof"]["min_logit"]))
    assert roc_auc_score(t, out["oof"]["min_logit"]) > 0.75
    with pytest.raises(AssertionError, match="bilinear keys"):
        bp.train(xs, first, second, t, docs, rows_all, t, docs, {k: v for k, v in cfg.items() if k != "tol"}, 0)
