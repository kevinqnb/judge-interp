"""Unit tests for analysis/subspace_methods.py and analysis/relation_subspace.py (hand-built fixtures, no run on disk).

Hand fixture (d = 2): items A = {x0 = (0, 0), x1 = (1, 0)}, B = {x2 = (0, 2), x3 = (1, 2)}.
mu_A = (.5, 0), mu_B = (.5, 2), m = (.5, 1): S_b = diag(0, 4), S_w = diag(1, 0), so lam = lam_rel * 1.
MLDA (p = 1) is e2 with J = 4 / lam; e1 has J = 0. SPCA: class sums of H X are (0, -2), (0, 2): Q = diag(0, 8), e2.

Line fixture (tests/fixtures/relation_detection_mini, items in test_analysis_relation_detection's docstring):
    intra m5 k2, doc-a li0 (ED <- li1, AMT <- li2): CH, DESC, SD -> li0; ED -> li1; AMT -> li2.   Y = [I3 rows 0,0,0,1,2]
    its twin: all li0 (CH=7 is li0's only).                                                         Y = ones(5, 1)
    intra m4 k1, doc-a li1 [CH, SD, ED, AMT], CH <- li0's 7: CH -> li0, rest -> li1; columns (li0, li1).
                                                                                Y = [[1,0],[0,1],[0,1],[0,1]]
    its twin (CH=8): CH -> li1, li2 (a shared value), rest -> li1; columns (li1, li2).  Y = [[1,1],[1,0],[1,0],[1,0]]
    cross_item parents: dropped. Twins kept: doc-a li2 (CH=8 -> li1, li2; rest li2), Y = [[1,1],[0,1]x4];
    doc-b li0, Y = ones(5, 1).
(The k1 sample is m = 4: test_analysis_relation_detection's docstring says m2 [ED, CH]; the fixture file says this.)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import test_analysis_relation_detection as trd

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sm = _load("analysis_subspace_methods", "subspace_methods.py")
rs = _load("analysis_relation_subspace", "relation_subspace.py")
CH, DESC, SD, ED, AMT = trd.rr.LINE_FIELDS
FLOOR = 1e-10

X2 = np.array([[0, 0], [1, 0], [0, 2], [1, 2]], dtype=float)
Y2 = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])


def _lab(x, y, lam_rel=0.5):
    c = sm.core_basis(x, FLOOR)
    return c, sm.label_part(c["z"], y, lam_rel, FLOOR)


# ------------------------------------------------------------------------ subspace_methods
def test_scatter_matrices_by_hand():
    s_w, s_b, s_t = sm.scatter(X2, Y2)
    assert np.allclose(s_w, np.diag([1, 0])) and np.allclose(s_b, np.diag([0, 4])) and np.allclose(s_t, s_w + s_b)


def test_matrix_forms_equal_defining_sums_multi_hot():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 7))
    y = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [1, 0, 1], [0, 0, 1]])
    a_w, a_b, lk = sm.label_matrices(y)
    s_w, s_b, s_t = sm.scatter(x, y)
    assert np.allclose(x.T @ a_w @ x, s_w) and np.allclose(x.T @ a_b @ x, s_b) and np.allclose(s_w + s_b, s_t)
    assert np.allclose(a_w.sum(axis=1), 0) and np.allclose(a_b.sum(axis=1), 0) and np.array_equal(lk, y @ y.T)
    # in the core: the same scatters
    c, lab = _lab(x, y)
    assert c["r"] == 4
    assert np.allclose(c["Q"] @ lab["s_w"] @ c["Q"].T, s_w) and np.allclose(c["Q"] @ lab["s_b"] @ c["Q"].T, s_b)
    xc = x - x.mean(axis=0)
    assert np.allclose(c["Q"] @ lab["l_core"] @ c["Q"].T, xc.T @ (y @ y.T) @ xc)


def test_label_matrices_reject_unlabelled_entity_and_empty_column():
    with pytest.raises(AssertionError, match="entity without a label"):
        sm.label_matrices(np.array([[1, 0], [0, 0], [0, 1]]))
    with pytest.raises(AssertionError, match="column without a member"):
        sm.label_matrices(np.array([[1, 0], [1, 0]]))


def test_mlda_and_spca_known_answer():
    c, lab = _lab(X2, Y2, lam_rel=0.5)
    assert lab["lam"] == pytest.approx(0.5) and lab["rank_b"] == 1 and lab["rank_spca"] == 1
    for method in sm.METHODS:
        v, w = sm.fit(method, lab, 1)
        u = c["Q"] @ v
        assert abs(u[1, 0]) == pytest.approx(1.0), (method, u)
    v, w = sm.fit("mlda", lab, 1)
    assert w[0] == pytest.approx(8.0)
    assert sm.objective(v.T[None], lab["s_w"], lab["s_b"], lab["lam"])[0] == pytest.approx(8.0)
    e1 = c["Q"].T @ np.array([1.0, 0.0])
    assert sm.objective(e1[None, None], lab["s_w"], lab["s_b"], lab["lam"])[0] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(AssertionError):
        sm.fit("mlda", lab, 2)   # rank S_b = 1


def test_sw_zero_has_no_lambda():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
    _, lab = _lab(x, np.eye(3, dtype=int))   # every class a singleton: S_w = 0
    assert lab["lam"] is None and not sm.fittable(lab, 1)


def test_mlda_maximises_and_objective_is_basis_invariant():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 30))
    y = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]])
    c, lab = _lab(x, y)
    v, w = sm.fit("mlda", lab, 2)
    best = sm.objective(v.T[None], lab["s_w"], lab["s_b"], lab["lam"])[0]
    assert best == pytest.approx(w.sum())
    others = sm.objective(np.stack([sm.random_orthonormal(c["r"], 2, rng).T for _ in range(500)]), lab["s_w"], lab["s_b"], lab["lam"])
    assert (others <= best + 1e-9).all()
    rot = np.array([[np.cos(.3), -np.sin(.3)], [np.sin(.3), np.cos(.3)]])
    assert sm.objective((v @ rot).T[None], lab["s_w"], lab["s_b"], lab["lam"])[0] == pytest.approx(best)


def test_similarity_matches_svd_and_extremes():
    rng = np.random.default_rng(2)
    wa = np.stack([sm.random_orthonormal(10, 3, rng) for _ in range(4)])
    wb = np.stack([sm.random_orthonormal(10, 3, rng) for _ in range(5)])
    s = sm.similarity(wa, wb)
    for i in range(4):
        for j in range(5):
            assert s[i, j] == pytest.approx(np.mean(np.linalg.svd(wa[i].T @ wb[j], compute_uv=False) ** 2))
    e = np.eye(10)
    assert sm.similarity(e[None, :, :3], e[None, :, :3])[0, 0] == pytest.approx(1.0)
    assert sm.similarity(e[None, :, :3], e[None, :, 3:6])[0, 0] == pytest.approx(0.0)
    big = np.stack([sm.random_orthonormal(200, 2, rng) for _ in range(200)])
    assert sm.similarity(big[:100], big[100:]).mean() == pytest.approx(2 / 200, rel=0.15)


# ------------------------------------------------------------------------ relation_subspace: labels from the line fixture
def _split_and_data():
    s = trd.make_split()
    li = []
    for r in trd.ROWS:
        li += [r["line_index"]] * len(r["fields"])
    s["line_index"] = np.array(li)
    return s, trd.make_data(), {d: list(range(len(v))) for d, v in trd.ITEMS.items()}


def test_build_extractions_labels_by_hand():
    s, data, lines = _split_and_data()
    exs, counts = rs.build_extractions(s, data, lines, ["intra_document"], require_all=True)
    by = {}
    for e in exs:   # each extraction's line-file row: same document, stratum and shown values
        (r,) = [r for r in trd.ROWS if r["document_id"] == e["doc"] and (r["error_type"] or "clean") == e["stratum"]
                and sorted(r["fields"]) == sorted(e["fields"]) and all(str(s["value"][i]) == r[f] for i, f in zip(e["rows"], e["fields"]))]
        by[(r["cell"], r["valid"])] = e
    assert counts["n_prompts_cross_item"] == 2 and counts["n_prompts_clean"] == 4 and counts["n_prompts_intra_document"] == 2
    assert len(exs) == 6 and {e["stratum"] for e in exs} == {"clean", "intra_document"}
    e = by[("intra_document:k2", False)]
    assert e["fields"] == [CH, DESC, SD, ED, AMT] and e["items"] == [0, 1, 2]
    assert e["y"].tolist() == [[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    e = by[("intra_document:k2", True)]
    assert e["items"] == [0] and e["y"].tolist() == [[1]] * 5
    e = by[("intra_document:k1", False)]
    assert e["fields"] == [CH, SD, ED, AMT] and e["items"] == [0, 1] and e["y"].tolist() == [[1, 0], [0, 1], [0, 1], [0, 1]]
    e = by[("intra_document:k1", True)]
    assert e["items"] == [1, 2] and e["y"].tolist() == [[1, 1], [1, 0], [1, 0], [1, 0]]
    assert ("cross_item:k2", False) not in by
    e = by[("cross_item:k2", True)]   # two twins share the key: the last one, doc-b
    assert e["doc"] == "doc-b" and e["items"] == [0] and e["y"].tolist() == [[1]] * 5
    (a2,) = [e for e in exs if e["doc"] == "doc-a" and e["stratum"] == "clean" and str(s["value"][e["rows"][1]]) == "News"]
    assert a2["items"] == [1, 2] and a2["y"].tolist() == [[1, 1]] + [[0, 1]] * 4


def test_build_extractions_refuses_unlabelled_span():
    s, data, lines = _split_and_data()
    with pytest.raises(AssertionError, match="no item's value"):
        rs.build_extractions(s, data, lines, ["intra_document", "cross_item"], require_all=True)


def test_build_extractions_refuses_wrong_own_item():
    s, data, lines = _split_and_data()
    s["line_index"] = np.where(s["row_error_type"] == "", s["line_index"], (s["line_index"] + 1) % 3)
    with pytest.raises(AssertionError, match="own item"):
        rs.build_extractions(s, data, lines, ["intra_document"], require_all=True)


def test_field_centre_uses_train_means_on_test():
    xs = [np.array([[1.0, 0.0], [3.0, 2.0]]), np.array([[3.0, 0.0], [5.0, 4.0]])]
    fs = [["a", "b"], ["a", "b"]]
    out, means = rs.field_centre(xs, fs, None)
    assert np.allclose(means["a"], [2, 0]) and np.allclose(means["b"], [4, 3])
    te, _ = rs.field_centre([np.array([[2.0, 0.0]])], [["b"]], means)
    assert np.allclose(te[0], [[-2, -3]])
    with pytest.raises(AssertionError, match="no train mean"):
        rs.field_centre([np.array([[2.0, 0.0]])], [["c"]], means)


# ------------------------------------------------------------------------ synthetic end-to-end (predictable result)
PRM = {"methods": ["mlda", "spca"], "controls": ["shuffled", "random_span", "random_ambient"], "dims": [2],
       "corrupted_types": ["intra_document"], "lam_rel": 0.1, "eig_rel_floor": 1e-9, "n_fit_per_type": 20,
       "n_boot": 50, "ci_level": 0.95, "n_determinism": 3, "test_block": 7, "field_center": True}


def _synthetic(n_ex, d, basis, noise, rng, offset):
    """Extractions of 5 entities from 3 items; entity i's activation = basis @ (mean code of its items) + noise.
    Item identity lives in the planted 2-d ``basis`` only. The 3 item codes are an equilateral triangle (randomly
    rotated, side ~5): with random Gaussian codes some extractions' codes are near collinear, the plane's second
    direction is then not expressed in that extraction and no method can recover it (seen: s2/s1 ~ 0.01)."""
    out, xs = [], []
    tri = 3 * np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]])
    for j in range(n_ex):
        a = rng.uniform(0, 2 * np.pi)
        codes = tri @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        y = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int8)
        if j % 2:
            y[4, 0] = 1   # a shared value: a member of two items
        x = (y / y.sum(axis=1, keepdims=True)) @ codes @ basis.T + noise * rng.standard_normal((5, d))
        out.append({"doc": f"doc{offset + j // 2}", "ordinal": j, "stratum": "clean" if j % 2 else "intra_document", "m": 5,
                    "y": y, "fields": [CH, DESC, SD, ED, AMT]})
        xs.append(x)
    return out, xs


def test_synthetic_planted_subspace_is_recovered():
    rng = np.random.default_rng(3)
    d = 40
    basis = sm.random_orthonormal(d, 2, rng)
    tr, xtr = _synthetic(80, d, basis, 0.05, rng, 0)
    te, xte = _synthetic(60, d, basis, 0.05, rng, 1000)
    m = rs.evaluate(rs.prepare(tr, xtr, PRM, 0, "train"), rs.prepare(te, xte, PRM, 0, "test"), d, PRM, 0, None, "syn")
    for s in ("clean", "intra_document"):
        for meth in ("mlda", "spca"):
            # 0.95 was the prediction; MLDA gave 0.92-0.94 at lam_rel 0.1 (it tilts toward core directions with
            # ~zero within-class scatter; test_mlda_recovery_improves_with_lambda). SPCA gave 0.98.
            assert m[f"p2_{meth}_similarity_{s}_to_all_mean"] > 0.9, (meth, s)
            assert m[f"p2_{meth}_minus_random_span_test_J_{s}_to_all_mean_ci_lo"] > 0
            assert m[f"p2_{meth}_minus_shuffled_{meth}_similarity_{s}_to_all_mean_ci_lo"] > 0
        assert m[f"p2_random_ambient_similarity_{s}_to_all_mean"] == pytest.approx(2 / d, rel=0.5)
        assert m[f"p2_random_span_similarity_{s}_to_all_mean"] < 0.3
        assert m[f"p2_mlda_train_J_{s}_mean"] >= m[f"p2_spca_train_J_{s}_mean"]
    assert m["p2_seed_determinism"] == 1.0
    again = rs.evaluate(rs.prepare(tr, xtr, PRM, 0, "train"), rs.prepare(te, xte, PRM, 0, "test"), d, PRM, 0, None, "syn")
    assert again == m


def test_mlda_recovery_improves_with_lambda():
    """MLDA's alignment with the planted plane grows with lam_rel (small lam: overfits the extraction's
    zero-within-scatter directions; seen 0.948 / 0.967 / 0.985 / 0.991 at 0.01 / 0.1 / 1 / 10)."""
    rng = np.random.default_rng(3)
    d = 40
    basis = sm.random_orthonormal(d, 2, rng)
    tr, xtr = _synthetic(80, d, basis, 0.05, rng, 0)
    means = []
    for lr in (0.01, 0.1, 1.0, 10.0):
        pr = rs.prepare(tr, xtr, {**PRM, "lam_rel": lr}, 0, "train")
        means.append(np.mean([np.sum((basis.T @ e["core"]["Q"] @ sm.fit("mlda", e["lab"], 2)[0]) ** 2) / 2 for e in pr]))
    assert np.all(np.diff(means) > 0) and means[-1] > 0.98, means


def test_shuffle_always_moves_labels_unless_rows_equal():
    rng = np.random.default_rng(4)
    exs = [{"doc": "d", "ordinal": j, "stratum": "clean", "m": 2, "y": np.array([[1, 0], [1, 1]], dtype=np.int8),
            "fields": [CH, DESC]} for j in range(30)]
    exs.append({"doc": "d", "ordinal": 30, "stratum": "clean", "m": 2, "y": np.array([[1], [1]], dtype=np.int8), "fields": [CH, DESC]})
    pr = rs.prepare(exs, [rng.standard_normal((2, 6)) for _ in exs], PRM, 0, "train")
    assert not any(e["shuffle_identity"] for e in pr[:30]) and pr[30]["shuffle_identity"]
    assert all(np.allclose(e["lab_sh"]["s_b"], rs.sm.label_part(e["core"]["z"], e["y"][::-1], 0.1, 1e-9)["s_b"]) for e in pr[:30])
