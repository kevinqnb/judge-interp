"""Unit tests for analysis/relation_supervised_pca.py on hand-built fixtures (no model, no run on disk).

Incidence fixture, doc ``d`` with three items (the relation_set_detection fixture's):
    li0 = (7, Movie, 01/10/20)   li1 = (8, News, 01/31/20)   li2 = (8, Movie, 02/10/20)
Spans: s0 CH=8 of li1 (clean) -> {li1, li2};  s1 DESC=Movie of li0 (clean) -> {li0, li2};
       s2 ED=01/31/20 shown in li0's prompt (corrupted, li1's value) -> {li1};  s3 CH=7 of li2 (corrupted, li0's) -> {li0}.
So L = A A^T = [[2,1,1,0],[1,2,0,1],[1,0,1,0],[0,1,0,1]].
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from test_analysis_relation_detection import EQ, rr
from vrdu_common import item_keys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analysis_relation_supervised_pca", ROOT / "analysis" / "relation_supervised_pca.py")
sp_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp_)

CH, DESC, SD, ED, AMT = rr.LINE_FIELDS
ITEMS = [{CH: "7", DESC: "Movie", SD: None, ED: "01/10/20", AMT: None},
         {CH: "8", DESC: "News", SD: None, ED: "01/31/20", AMT: None},
         {CH: "8", DESC: "Movie", SD: None, ED: "02/10/20", AMT: None}]
KEYS = {"d": item_keys(ITEMS, rr.LINE_FIELDS, EQ)}
LINES = {"d": [10, 11, 12]}
SPANS = dict(doc_ids=np.array(["d"] * 4), fields=np.array([CH, DESC, ED, CH]), values=np.array(["8", "Movie", "01/31/20", "7"]),
             line_index=np.array([11, 10, 10, 12]), label_valid=np.array([True, True, False, False]))
L_EXPECTED = np.array([[2, 1, 1, 0], [1, 2, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=float)


def _inc(**over):
    s = {**SPANS, **over}
    return sp_.incidence(s["doc_ids"], s["fields"], s["values"], s["line_index"], s["label_valid"], KEYS, LINES, EQ)


def test_incidence_gives_shared_item_counts():
    a, item_doc = _inc()
    assert item_doc.tolist() == ["d"] * 3
    assert np.array_equal((a @ a.T).toarray(), L_EXPECTED)


def test_incidence_rejects_a_clean_span_off_its_item_and_a_corrupted_span_on_it():
    with pytest.raises(AssertionError, match="own item not matched"):
        _inc(line_index=np.array([10, 10, 10, 12]))   # s0 claims li0, which has CH=7
    with pytest.raises(AssertionError, match="own item matched"):
        _inc(line_index=np.array([11, 10, 11, 12]))   # s2 (corrupted) claims li1, whose ED it is


def test_label_rule_from_incidence():
    a, _ = _inc()
    rows = [np.array([0, 1]), np.array([0, 2]), np.array([1, 2]), np.array([0, 1, 2]), np.array([1, 3])]
    y = np.array([True, True, False, False, True])   # share li2; li1; nothing; nothing; li0
    sp_.check_label_rule(a, rows, y)
    with pytest.raises(AssertionError, match="share 0 items but valid=True"):
        sp_.check_label_rule(a, rows[2:3], np.array([True]))


def test_degree_report():
    a, _ = _inc()
    r = sp_.degree_report(a, SPANS["fields"], SPANS["label_valid"])
    assert r[f"degree_{CH}_clean_mean"] == 2 and r[f"degree_{CH}_corrupted_mean"] == 1 and r[f"degree_{ED}_corrupted_zero_share"] == 0


def _planted(seed=0, n_per=40):
    """Three items in 6-d: item t's spans are offset by 3 e_t, plus a nuisance axis e_5 of sd 10 whose values are the
    same for every item (so no item mean differs on it), plus noise of sd 0.3. Every span is one item's, so the centred
    item sums add to 0 and L has rank 2: the supervised directions lie in span(e_0, e_1, e_2). Plain PCA's top: e_5."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((3 * n_per, 6)) * 0.3
    x[:, 5] = np.tile(rng.standard_normal(n_per) * 10, 3)
    a = np.zeros((3 * n_per, 3))
    for t in range(3):
        x[t * n_per:(t + 1) * n_per, t] += 3
        a[t * n_per:(t + 1) * n_per, t] = 1
    return x, a


def test_spca_equals_brute_force_eig():
    import scipy.sparse as sps
    x, a = _planted()
    u, w, tr = sp_.spca_basis(x, sps.csr_matrix(a), 2, 1e-9)
    n = len(x)
    h = np.eye(n) - np.ones((n, n)) / n
    q = x.T @ h @ (a @ a.T) @ h @ x
    wb, vb = np.linalg.eigh(q)
    assert np.allclose(w, wb[::-1][:2]) and np.isclose(tr, np.trace(q))
    assert np.allclose(np.abs(u.T @ vb[:, ::-1][:, :2]), np.eye(2), atol=1e-8)


def test_identity_kernel_is_pca():
    x, _ = _planted()
    u, w, _ = sp_.spca_basis(x, None, 3, 1e-9)
    _, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    assert np.allclose(w, s[:3] ** 2) and np.allclose(np.abs(u.T @ vt[:3].T), np.eye(3), atol=1e-8)


def test_planted_item_directions_recovered_and_pca_misses_them():
    import scipy.sparse as sps
    x, a = _planted()
    u, _, _ = sp_.spca_basis(x, sps.csr_matrix(a), 2, 1e-9)
    assert np.allclose(np.linalg.norm(u[:3], axis=0), 1.0, atol=1e-3) and np.abs(u[5]).max() < 1e-3   # in span(e0, e1, e2)
    up, _, _ = sp_.spca_basis(x, None, 1, 1e-9)
    assert abs(up[5, 0]) > 0.99   # PCA: the nuisance axis


def test_degenerate_spectrum_is_an_error():
    import scipy.sparse as sps
    x, a = _planted()
    with pytest.raises(AssertionError, match="degenerate"):
        sp_.spca_basis(x, sps.csr_matrix(a), 3, 1e-9)   # L (centred) has rank 2


def test_doc_basis_is_spca_of_the_document_capped_at_its_rank():
    import scipy.sparse as sps
    x, a = _planted()
    x = x + 5.0   # an offset: doc_basis centres within the document itself
    u = sp_.doc_basis(x, sps.csr_matrix(a), 5, 1e-9)
    assert u.shape == (6, 2)   # centred L of 3 items covering every span: rank 2
    ref, _, _ = sp_.spca_basis(x, sps.csr_matrix(a), 2, 1e-9)
    assert np.allclose(np.abs(u.T @ ref), np.eye(2), atol=1e-8)
    assert sp_.doc_basis(x, sps.csr_matrix(a), 1, 1e-9).shape == (6, 1)
    assert sp_.doc_basis(x, sps.csr_matrix(np.zeros_like(a)), 3, 1e-9).shape == (6, 0)   # matches no item


def _two_docs(scale_b):
    """Doc A: 3 items planted on e0..e2 (rank 2); doc B: 2 items planted on e3 (rank 1), its activations x scale_b."""
    import scipy.sparse as sps
    xa, aa = _planted(0)
    rng = np.random.default_rng(1)
    xb = rng.standard_normal((40, 6)) * 0.3
    xb[:20, 3] += 3
    ab = np.zeros((40, 2))
    ab[:20, 0] = ab[20:, 1] = 1
    x = np.concatenate([xa, xb * scale_b])
    a = sps.csr_matrix(np.block([[aa, np.zeros((len(aa), 2))], [np.zeros((40, 3)), ab]]))
    return x, a, np.array(["A"] * len(xa) + ["B"] * 40)


def test_projavg_weights_documents_equally():
    x, a, docs = _two_docs(100.0)
    r = sp_.projavg_basis(x, docs, a, 2, 3, 1e-9)
    # P = (P_A + P_B) / 2 with P_A of rank 2 and P_B of rank 1: trace 3/2 and three eigenvalues ~1/2 (exactly 1/2 if the
    # two subspaces were orthogonal; B's noise overlaps A's a little), whatever doc B's scale
    ua, ub = (sp_.doc_basis(x[docs == d], a[docs == d], 2, 1e-9) for d in "AB")
    want = np.sort(np.linalg.eigvalsh((ua @ ua.T + ub @ ub.T) / 2))[::-1][:3]
    assert np.allclose(r["eig"], want) and np.isclose(r["trace"], 1.5) and np.allclose(r["eig"], 0.5, atol=0.02)
    assert (r["n_docs"], r["n_docs_short"], r["n_docs_empty"]) == (2, 1, 0)
    assert np.allclose(np.linalg.norm(r["U"][:4], axis=0), 1.0, atol=1e-3)   # in span(e0..e3)
    # the size-weighted sum (plain spca on the stacked documents) is dominated by the scaled-up document B
    u, _, _ = sp_.spca_basis(x - np.where(docs[:, None] == "A", x[docs == "A"].mean(0), x[docs == "B"].mean(0)), a, 1, 1e-9)
    assert abs(u[3, 0]) > 0.99


def test_sign_fix_and_random_basis():
    u = sp_.random_basis(7, 3, 0)
    assert np.allclose(u.T @ u, np.eye(3)) and np.array_equal(u, sp_.random_basis(7, 3, 0))
    v = sp_.sign_fix(np.array([[0.1, -0.9], [-0.8, 0.2]]))
    assert v.tolist() == [[-0.1, 0.9], [0.8, -0.2]]


def test_distance_readouts_by_hand():
    # d01 = 5, d02 = 1, d12 = sqrt(18); nearest neighbours: 0 -> 1 (pt 2), 1 -> sqrt(18), 2 -> 1; so max nn = sqrt(18)
    z = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 1.0]])
    s = sp_.subset_scores(z, [np.array([0, 1, 2]), np.array([0, 2]), np.array([2, 1])], ["max_dist", "max_nn_dist"])
    assert np.allclose(s["max_dist"], [5.0, 1.0, np.sqrt(18)])
    assert np.allclose(s["max_nn_dist"], [np.sqrt(18), 1.0, np.sqrt(18)])


def test_max_nn_dist_differs_from_max_dist_on_a_chain():
    # four points on a line at 0, 1, 2, 10: nearest-neighbour distances 1, 1, 1, 8 -> max nn 8; max dist 10
    z = np.array([[0.0], [1.0], [2.0], [10.0]])
    s = sp_.subset_scores(z, [np.arange(4), np.arange(3)], ["max_dist", "max_nn_dist"])
    assert np.allclose(s["max_dist"], [10.0, 2.0]) and np.allclose(s["max_nn_dist"], [8.0, 1.0])


def test_similarity_readouts_by_hand():
    # ip: <0,1> = -1, <0,2> = 2, <1,2> = -2 -> min -2; cos: -1/sqrt2, 1, -1/sqrt2 -> min -1/sqrt2
    z = np.array([[1.0, 0.0], [-1.0, 1.0], [2.0, 0.0]])
    s = sp_.subset_scores(z, [np.arange(3), np.array([0, 2])], ["max_neg_ip", "max_neg_cos"])
    assert np.allclose(s["max_neg_ip"], [2.0, -2.0]) and np.allclose(s["max_neg_cos"], [1 / np.sqrt(2), -1.0])


def test_cosine_of_zero_vector_is_an_error():
    with pytest.raises(AssertionError, match="zero vector"):
        sp_.subset_scores(np.array([[0.0, 0.0], [1.0, 0.0]]), [np.arange(2)], ["max_neg_cos"])


def test_scores_chunked_equal_unchunked(monkeypatch):
    rng = np.random.default_rng(0)
    z = rng.standard_normal((30, 4))
    rows = [rng.choice(30, size=k, replace=False) for k in rng.integers(2, 6, size=50)]
    full = sp_.subset_scores(z, rows, list(sp_.READOUTS))
    monkeypatch.setattr(sp_, "SCORE_CHUNK", 3)
    chunked = sp_.subset_scores(z, rows, list(sp_.READOUTS))
    assert all(np.allclose(full[r], chunked[r]) for r in sp_.READOUTS)


def test_normalized_kernel():
    a, _ = _inc()
    an = sp_.normalize_rows(a)
    d = np.sqrt(np.diag(L_EXPECTED))
    assert np.allclose((an @ an.T).toarray(), L_EXPECTED / np.outer(d, d))
    import scipy.sparse as sps
    zero = sp_.normalize_rows(sps.csr_matrix(np.array([[0.0, 0.0], [1.0, 1.0]])))   # a degree-0 span keeps a zero row
    assert np.allclose(zero.toarray(), [[0, 0], [1 / np.sqrt(2), 1 / np.sqrt(2)]])


def test_field_means_and_project():
    x = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 0.0]], dtype=np.float32)
    fidx = np.array([0, 0, 1])
    mu = sp_.field_means(x, fidx, [0, 1])
    assert np.allclose(mu, [[2.0, 3.0], [10.0, 0.0]])
    assert np.allclose(sp_.project(x, fidx, mu, None), [[-1, -1], [1, 1], [0, 0]])
    u = np.array([[1.0], [1.0]]) / np.sqrt(2)
    assert np.allclose(sp_.project(x, fidx, mu, u), (x - mu[fidx]) @ u)
    assert sp_.project(x, fidx, None, None) is x
    with pytest.raises(AssertionError, match="no span of field"):
        sp_.field_means(x, fidx, [0, 1, 2])


def test_doc_folds_partition():
    docs = [f"d{i}" for i in range(11)]
    f = sp_.doc_folds(docs + docs[:3], 3, 0)
    assert set(f) == set(docs) and sorted(np.bincount(list(f.values())).tolist()) == [3, 4, 4]
    assert f == sp_.doc_folds(docs, 3, 0)


def test_permute_within_keeps_groups():
    g = np.array(list("aabbbac"))
    perm = sp_.permute_within(g, 0)
    assert (g[perm] == g).all() and sorted(perm.tolist()) == list(range(7))


def test_fit_dist_lr_short_distance_is_valid():
    rng = np.random.default_rng(0)
    y = np.repeat([True, False], 200)
    f = np.where(y, 1.0, 2.0) + rng.standard_normal(400) * 0.5
    predict, coef, _ = sp_.fit_dist_lr(f, y, {"C": 1.0, "max_iter": 1000, "tol": 1e-6}, 0)
    assert coef < 0 and predict(np.array([0.5]))[0] > 0.9 > 0.1 > predict(np.array([2.5]))[0]


def test_field_r2():
    fields = np.array(["a", "a", "b", "b"])
    assert np.isclose(sp_.field_r2(np.array([[1.0], [1.0], [3.0], [3.0]]), fields), 1.0)
    assert np.isclose(sp_.field_r2(np.array([[1.0], [3.0], [1.0], [3.0]]), fields), 0.0)
