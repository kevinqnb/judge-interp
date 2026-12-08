"""Relation detection on the line subsets by supervised PCA (Barshan et al. 2011): the model's entity activations are
projected to ``p`` dimensions supervised by line-item membership, and a subset is scored by how far apart its members
are there. Same rows, selection, common set, metrics and report as ``analysis/relation_set_detection.py``.

Usage: ``uv run --python 3.12 --extra analysis python analysis/relation_supervised_pca.py analysis/configs/<type>/<id>.yaml``

Per ``params.models`` entry (one layer, per-document mean-centred, as in relation_set_detection):

1. Data matrix ``X`` (n x d): EVERY span of the TRAIN run (each shown field of each parent prompt, clean and corrupted
   parents alike). Nothing of the test split is used to fit.
2. Label kernel ``L = A A^T``: ``A`` (n x items) is the incidence of spans in the split's line items, ``A[i, t] = 1``
   iff item ``t`` is of span ``i``'s document and its value of span ``i``'s field equals the span's value under the
   label rule's equivalence (``vrdu_common.make_eq``). So ``L_ii`` = the number of items the span is a value of,
   ``L_ij`` = the number of items both are values of (0 across documents: an item is one document's). A corrupted
   span can be a real item's value: an intra_document corruption is, by construction, another item's.
3. Supervised PCA: maximise ``tr(H K H L)``, ``K = X U U^T X^T``, s.t. ``U^T U = I`` (``U``: d x p). The solution is
   the top-``p`` eigenvectors of ``Q = X^T H L H X = M^T M`` with ``M = A^T H X`` (items x d): n x n is never formed.
   Eigenvectors are nested, so one fit at ``max(params.spca.dims)`` serves every ``p``.
4. Settings (``params.spca.settings``, each a ``name``, ``kernel`` and ``field_center``), every variant run under each:
   ``kernel: raw`` is ``L`` above; ``kernel: normalized`` is ``L_ij / sqrt(L_ii L_jj)`` (rows of ``A`` scaled by
   ``1 / sqrt(L_ii)``; a span of degree 0 keeps a zero row and so zero kernel entries). ``field_center: true``
   subtracts each field's mean span, estimated on the spans being fit (a fold's fit spans, or all train spans), from
   every span before the fit and before the readout (test spans get the all-train means); ``false`` does not.
5. Readouts (``params.spca.readouts``): a subset's dissimilarity in ``Z = X U``, higher = members further apart:
   ``max_dist`` (largest pairwise Euclidean distance), ``max_nn_dist`` (each member's distance to its nearest other
   member, the largest of these), ``max_neg_ip`` (minus the smallest pairwise inner product), ``max_neg_cos`` (minus the
   smallest pairwise cosine). Probability: a logistic regression on the standardised readout (``params.dist_lr``),
   trained on OUT-OF-FOLD train readouts: train documents are split into ``params.spca.n_folds`` folds and a fold's
   subsets are read with ``U`` (and field means) fit on the other folds, since ``A`` decides every train subset's label
   (in-sample readouts would be optimistically separated and the probabilities overconfident). Test readouts use the
   all-train fit. A 1-D logistic regression is monotone: its AUROC is the readout's (``test_auroc_feature`` =
   AUROC of minus the readout); it sets the calibration.
6. Variants (``params.spca.variants``, ``spca`` required), methods ``<label>_<setting>_<variant>_p<p>_<readout>``:
   ``spca`` (the above); ``pca`` (``L = I``: plain PCA, the unsupervised special case); ``random`` (a random
   orthonormal ``U``); ``perm`` (``A``'s rows permuted within (document, field): degrees kept, item identities
   broken); ``identity`` (no projection, ``U = I``: the readout on the (field-centred) activations themselves, one
   method ``..._identity_full_<readout>``). ``pca``, ``random`` and ``identity`` do not depend on the kernel.
   Supervision should beat every control (``test_auroc_spca_minus_<v>_ci_*``, a document-bootstrap interval).
   Per-document variants. With per-document centring ``H X = X`` and ``L`` is block-diagonal, so ``Q = sum_d Q_d``:
   ``spca`` already sums per-document fits, each weighted by its size. ``projavg`` weights documents equally: each
   train document's own fit (``doc_basis``: ``H_d`` centring, at most ``params.spca.projavg.doc_dim`` non-degenerate
   directions) gives a projector ``U_d U_d^T``; their mean's top-``p`` eigenvectors are ``U`` (out-of-fold as above).
   ``single`` fits ONE randomly drawn train document (``params.spca.single``: ``n_docs`` draws, each a method
   ``single<j>``, at ``single.dims``; a document with fewer than ``max(single.dims)`` directions is skipped, counted)
   and applies it to every other document; the logistic regression is trained on the other documents' subsets (none
   seen by the fit), and the min / mean / max test AUROC over the draws is reported (``..._single_p<k>_<readout>_*``).
7. Checks: every clean span is a value of its own item and no corrupted span is (the build's rule); the label rule
   recomputed from ``A`` (a subset is valid iff its members share an item) equals every scored row's ``valid``; the
   ``hidden`` prefix known answer of relation_set_detection; a same-data refit gives the same ``U``; readouts are
   invariant to the eigenvectors' signs; for size-2 subsets ``max_nn_dist == max_dist``. Diagnostics: degrees per
   field (clean / corrupted), the spectrum share of the top ``p``, and ``field_r2`` (share of the test projection's
   variance explained by the field alone: near 1 means the directions encode which field, not which item).

Direct judges (``params.judges``) are loaded as in relation_set_detection, so the common, balanced rows are its rows.
Outputs go to ``$RUNS_ROOT/<id>/`` and ``analysis/figures/<id>/``.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml
from sklearn.metrics import roc_auc_score

_here = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("analysis_relation_set_detection", _here / "relation_set_detection.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)  # subsets frame, selection, common set, metrics, report
rr, er = rs.rr, rs.er
REPO_ROOT = rr.REPO_ROOT

FIGURES_DIR = _here / "figures"
VARIANTS = ("spca", "pca", "random", "perm", "identity", "projavg", "single")
KERNEL_FREE = ("pca", "random", "identity")   # variants that do not read the label kernel
KERNELS = ("raw", "normalized")
READOUTS = ("max_dist", "max_nn_dist", "max_neg_ip", "max_neg_cos")
FULL = "full"   # the dimension key of the identity variant (no projection)
SCORE_CHUNK = 4096   # subsets per block in subset_scores (bounds the (subsets, k, d) block of the identity variant)


# ------------------------------------------------------------------------ label kernel
def item_lines(run_id: str, runs_root: Path, data: dict) -> dict[str, list[int]]:
    """Each document's items' ``line_index``, in the order of ``data["item_keys"]``.

    Args:
        run_id: the run whose line file ``data`` is (``relation_detection.load_line_data``).
        runs_root: ``$RUNS_ROOT``.
        data: ``relation_detection.load_line_data(run_id, ...)``.

    Returns:
        ``{document: [line_index of item 0, item 1, ...]}``.

    Raises:
        AssertionError: the base file read here does not give ``data``'s item keys, item for item.
    """
    params = yaml.safe_load((runs_root / run_id / "config.snapshot.yaml").read_text())["params"]
    spec = rr.load_dataset_spec(REPO_ROOT / params["dataset_config"])
    path = REPO_ROOT / params["data_root"] / spec.split_path.format(split=params["split"])
    items: dict[str, list[dict]] = defaultdict(list)
    for it in rr.read_base(path.parent / f"{params['split']}_base.json", rr.LINE_FIELDS, ["document_id", "line_index"]):
        items[it["document_id"]].append(it)
    assert set(items) == set(data["item_keys"]), f"{run_id}: base documents differ from the line data's"
    for d, its in items.items():
        assert rr.item_keys(its, rr.LINE_FIELDS, data["eq"]) == data["item_keys"][d], f"{run_id}/{d}: item order differs"
    return {d: [int(it["line_index"]) for it in its] for d, its in items.items()}


def incidence(doc_ids: np.ndarray, fields: np.ndarray, values: np.ndarray, line_index: np.ndarray, label_valid: np.ndarray,
              item_keys: dict[str, list[dict]], lines: dict[str, list[int]], eq) -> tuple[sp.csr_matrix, np.ndarray]:
    """The span-item incidence ``A`` (``L = A A^T``).

    Args:
        doc_ids, fields, values, line_index, label_valid: per span (a split's columns): its document, field, shown value,
            its prompt's item, and whether the value is the item's own (not corrupted).
        item_keys: ``{document: [{field: equivalence key} per item]}`` (``load_line_data``).
        lines: ``{document: [line_index per item]}`` in the same order (``item_lines``).
        eq: the label rule's equivalence (``eq(field, value)``).

    Returns:
        ``(A, item_doc)``: ``A`` (n_spans x n_items, float64 CSR, entries 0/1) with items numbered document by document
        in sorted document order, and each item's document.

    Raises:
        AssertionError: a span's document without items, a clean span that is not a value of its own item, or a
            corrupted span that is (the build rule: a corruption changes every value it touches up to ``eq``).
    """
    n = len(doc_ids)
    assert fields.shape == values.shape == line_index.shape == label_valid.shape == (n,)
    docs = sorted(item_keys)
    offset, item_doc, index = {}, [], {}
    for d in docs:
        offset[d] = len(item_doc)
        item_doc += [d] * len(item_keys[d])
        by_fk: dict[tuple, list[int]] = defaultdict(list)
        for t, ik in enumerate(item_keys[d]):
            for f, k in ik.items():
                if k is not None:
                    by_fk[(f, k)].append(t)
        index[d] = by_fk
    rows, cols = [], []
    for i in range(n):
        d, f = str(doc_ids[i]), str(fields[i])
        assert d in index, f"span {i}: document {d!r} has no line items"
        hits = index[d].get((f, eq(f, str(values[i]))), [])
        own = lines[d].index(int(line_index[i]))
        assert (own in hits) == bool(label_valid[i]), (
            f"span {i} ({d}, {f}={values[i]!r}, valid={bool(label_valid[i])}): own item {'not ' if label_valid[i] else ''}matched")
        rows += [i] * len(hits)
        cols += [offset[d] + t for t in hits]
    a = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(item_doc)), dtype=np.float64)
    assert a.max() == 1.0, "a span matched one item twice"
    return a, np.array(item_doc)


def normalize_rows(a: sp.csr_matrix) -> sp.csr_matrix:
    """``A`` with each row scaled by ``1 / sqrt(L_ii)`` (``L_ii`` = the row's sum of squares), so that
    ``A' A'^T = L_ij / sqrt(L_ii L_jj)``; a zero row (a span of degree 0) stays zero."""
    deg = np.asarray(a.multiply(a).sum(axis=1)).ravel()
    scale = np.zeros_like(deg)
    scale[deg > 0] = 1.0 / np.sqrt(deg[deg > 0])
    out = sp.csr_matrix(sp.diags(scale) @ a)
    assert out.shape == a.shape
    return out


def check_label_rule(a: sp.csr_matrix, rows: list[np.ndarray], y: np.ndarray) -> None:
    """The label rule recomputed from ``A``: a subset is valid iff its members are values of one common item.

    Args:
        a: the incidence (``incidence``).
        rows: each subset's member span indices.
        y: each subset's ``valid``.

    Raises:
        AssertionError: a subset whose label disagrees.
    """
    assert len(rows) == len(y)
    for j, (r, v) in enumerate(zip(rows, y)):
        common = set.intersection(*(set(a.indices[a.indptr[i]:a.indptr[i + 1]].tolist()) for i in r))
        assert bool(common) == bool(v), f"subset {j}: members share {len(common)} items but valid={bool(v)}"


def degree_report(a: sp.csr_matrix, fields: np.ndarray, label_valid: np.ndarray) -> dict:
    """``degree_<field>_<clean|corrupted>_{mean,zero_share}`` of ``L_ii`` (items per span)."""
    deg = np.asarray(a.sum(axis=1)).ravel()
    out = {}
    for f in sorted(set(fields.tolist())):
        for tag, sel in (("clean", label_valid), ("corrupted", ~label_valid)):
            s = (fields == f) & sel
            if s.any():
                out[f"degree_{f}_{tag}_mean"], out[f"degree_{f}_{tag}_zero_share"] = float(deg[s].mean()), float((deg[s] == 0).mean())
    return out


def permute_within(groups: np.ndarray, seed: int) -> np.ndarray:
    """A permutation of ``range(len(groups))`` that maps every position to one of the same group.

    Args:
        groups: each position's group key (strings).
        seed: seeds the permutation.

    Returns:
        ``perm``: ``A[perm]`` gives each span the memberships of a random span of its group.
    """
    rng = np.random.default_rng(seed)
    perm = np.arange(len(groups))
    for g in sorted(set(groups.tolist())):
        idx = np.flatnonzero(groups == g)
        perm[idx] = rng.permutation(idx)
    assert np.array_equal(np.sort(perm), np.arange(len(groups))) and (groups[perm] == groups).all()
    return perm


# ------------------------------------------------------------------------ field centring
def field_means(x: np.ndarray, fields: np.ndarray, field_order: list[str]) -> np.ndarray:
    """``(len(field_order), d)`` float64: each field's mean row of ``x``.

    Raises:
        AssertionError: a field of ``field_order`` with no row, or a row whose field is not in ``field_order``.
    """
    assert set(fields.tolist()) <= set(field_order), (sorted(set(fields.tolist())), field_order)
    out = np.empty((len(field_order), x.shape[1]))
    for j, f in enumerate(field_order):
        sel = fields == f
        assert sel.any(), f"no span of field {f!r} to estimate its mean"
        out[j] = x[sel].mean(axis=0, dtype=np.float64)
    return out


def field_index(fields: np.ndarray, field_order: list[str]) -> np.ndarray:
    """Each row's position in ``field_order``."""
    pos = {f: j for j, f in enumerate(field_order)}
    return np.array([pos[f] for f in fields.tolist()], dtype=np.int64)


def project(x: np.ndarray, fidx: np.ndarray, means: np.ndarray | None, u: np.ndarray | None) -> np.ndarray:
    """``(x - means[fidx]) @ u`` (``means`` None: no field centring; ``u`` None: no projection), as float64 when
    projected, else as ``x``'s dtype (the identity variant keeps float32: one copy of the split)."""
    if u is None:
        return x if means is None else x - means[fidx].astype(x.dtype)
    z = x @ u
    return z if means is None else z - (means @ u)[fidx]


# ------------------------------------------------------------------------ supervised PCA
def sign_fix(u: np.ndarray) -> np.ndarray:
    """Each column multiplied by the sign of its largest-magnitude entry (a deterministic eigenvector sign)."""
    s = np.sign(u[np.abs(u).argmax(axis=0), np.arange(u.shape[1])])
    assert (s != 0).all()
    return u * s


def spca_basis(x: np.ndarray, a: sp.csr_matrix | None, p_max: int, eig_rel_floor: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Top-``p_max`` eigenvectors of ``X^T H L H X``, ``L = A A^T`` (``a`` None: ``L = I``, i.e. PCA).

    Args:
        x: (n x d) data, rows = spans.
        a: (n x items) incidence (possibly row-scaled), or None.
        p_max: the number of directions.
        eig_rel_floor: the ``p_max``-th eigenvalue must exceed this share of the largest (else the directions are
            not determined by the data).

    Returns:
        ``(U, eigenvalues, trace)``: ``U`` (d x p_max, float64, orthonormal columns, ``sign_fix``ed), its eigenvalues
        (descending) and ``tr(Q)``.

    Raises:
        AssertionError: ``p_max`` out of range, or a degenerate spectrum.
    """
    n, d = x.shape
    assert 0 < p_max <= d and (a is None or a.shape[0] == n), (p_max, x.shape, None if a is None else a.shape)
    xc = x.astype(np.float64)
    xc -= xc.mean(axis=0)   # H X
    if a is None:
        q = xc.T @ xc
    else:
        m = np.asarray(a.T @ xc)   # A^T H X: one summed (centred) activation per item
        q = m.T @ m
    w, v = np.linalg.eigh(q)
    order = np.argsort(w)[::-1][:p_max]
    w, v = w[order], v[:, order]
    assert w[-1] > eig_rel_floor * w[0], f"eigenvalue {p_max} is {w[-1]:.3g}, the largest {w[0]:.3g}: degenerate"
    return sign_fix(v), w, float(np.trace(q))


def random_basis(d: int, p_max: int, seed: int) -> np.ndarray:
    """A random orthonormal ``U`` (d x p_max): QR of a Gaussian matrix, ``R``'s diagonal made positive."""
    qm, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, p_max)))
    return qm * np.sign(np.diag(r))


# ------------------------------------------------------------------------ readouts
def subset_scores(z: np.ndarray, rows: list[np.ndarray], readouts: list[str]) -> dict[str, np.ndarray]:
    """Each subset's dissimilarity readouts (higher = members further apart; see the module docstring).

    Args:
        z: (n x p) projected spans.
        rows: each subset's member indices into ``z`` (at least two).
        readouts: names from ``READOUTS``.

    Returns:
        ``{readout: one float64 per subset}``.

    Raises:
        AssertionError: an unknown readout, a subset of fewer than two members, a zero vector (``max_neg_cos``), or a
            non-finite score.
    """
    assert set(readouts) <= set(READOUTS) and readouts, readouts
    sizes = np.array([len(r) for r in rows])
    assert (sizes >= 2).all(), "a subset of fewer than two members"
    out = {r: np.empty(len(rows)) for r in readouts}
    for k in np.unique(sizes):
        sel_all = np.flatnonzero(sizes == k)
        off = ~np.eye(k, dtype=bool)
        for c in range(0, len(sel_all), SCORE_CHUNK):
            sel = sel_all[c:c + SCORE_CHUNK]
            pts = z[np.stack([rows[j] for j in sel])].astype(np.float64)   # (subsets, k, p)
            g = np.einsum("rkp,rlp->rkl", pts, pts)                          # inner products
            sq = np.einsum("rkk->rk", g)
            dist = np.sqrt(np.clip(sq[:, :, None] + sq[:, None, :] - 2 * g, 0.0, None))
            if "max_dist" in readouts:
                out["max_dist"][sel] = dist[:, off].max(axis=1)
            if "max_nn_dist" in readouts:
                out["max_nn_dist"][sel] = np.where(off, dist, np.inf).min(axis=2).max(axis=1)
            if "max_neg_ip" in readouts:
                out["max_neg_ip"][sel] = -g[:, off].min(axis=1)
            if "max_neg_cos" in readouts:
                assert (sq > 0).all(), "a zero vector has no cosine"
                nrm = np.sqrt(sq)
                out["max_neg_cos"][sel] = -(g / (nrm[:, :, None] * nrm[:, None, :]))[:, off].min(axis=1)
    for r, v in out.items():
        assert np.isfinite(v).all(), r
    if {"max_dist", "max_nn_dist"} <= set(readouts):
        two = sizes == 2
        assert np.array_equal(out["max_nn_dist"][two], out["max_dist"][two]), "size 2: max_nn_dist != max_dist"
    return out


def doc_folds(docs: list[str], n_folds: int, seed: int) -> dict[str, int]:
    """Documents to ``n_folds`` folds of (near) equal size, at random (seeded)."""
    docs = sorted(set(docs))
    assert 2 <= n_folds <= len(docs), (n_folds, len(docs))
    perm = np.random.default_rng(seed).permutation(len(docs))
    return {docs[j]: f for f, chunk in enumerate(np.array_split(perm, n_folds)) for j in chunk.tolist()}


def fit_dist_lr(f: np.ndarray, y: np.ndarray, dl: dict, seed: int):
    """The 1-D logistic regression on a standardised readout.

    Args:
        f: the train readouts; y: their labels (valid).
        dl: ``params.dist_lr`` (``C``, ``max_iter``, ``tol``).
        seed: seeds the fit.

    Returns:
        ``(predict, coef, intercept)``: ``predict(readouts) -> P(valid)``, and the fit on the standardised scale.
    """
    mu, sd = float(f.mean()), float(f.std())
    assert sd > 0, "constant train readouts"
    clf = er.fit_logreg(((f - mu) / sd)[:, None], y, {"lr_C": dl["C"], "lr_max_iter": dl["max_iter"], "lr_tol": dl["tol"]}, seed)
    return (lambda g: clf.predict_proba(((g - mu) / sd)[:, None])[:, 1].astype(np.float64)), float(clf.coef_[0, 0]), float(clf.intercept_[0])


def field_r2(z: np.ndarray, fields: np.ndarray) -> float:
    """Share of ``z``'s total variance explained by the field means (1 - within-field / total sum of squares)."""
    z = z.astype(np.float64)
    tot = float(((z - z.mean(axis=0)) ** 2).sum())
    within = sum(float(((z[fields == f] - z[fields == f].mean(axis=0)) ** 2).sum()) for f in set(fields.tolist()))
    assert tot > 0
    return 1.0 - within / tot


# ------------------------------------------------------------------------ one model
def doc_basis(x: np.ndarray, a: sp.csr_matrix, cap: int, eig_rel_floor: float) -> np.ndarray:
    """Supervised PCA of ONE document: the top eigenvectors of ``X_d^T H_d L_d H_d X_d`` (``H_d`` centres within the
    document), as the right singular vectors of ``M_d = A_d^T H_d X_d`` (the document's items x d: small).

    Args:
        x: the document's spans (n_d x d); a: their incidence rows (all item columns; only the document's are nonzero).
        cap: at most this many directions.
        eig_rel_floor: directions whose eigenvalue (squared singular value) is at most this share of the largest are
            dropped (the document's kernel has rank ~ its number of items).

    Returns:
        ``U_d`` (d x k, float64, ``sign_fix``ed), ``k = min(cap, number of non-degenerate directions)``; k may be 0 (a
        document whose spans match no item).
    """
    assert cap > 0 and a.shape[0] == x.shape[0]
    cols = np.unique(a.indices)
    if not len(cols):
        return np.zeros((x.shape[1], 0))
    xc = x.astype(np.float64)
    xc -= xc.mean(axis=0)
    m = np.asarray(a[:, cols].T @ xc)
    _, s, vt = np.linalg.svd(m, full_matrices=False)
    k = min(cap, int((s ** 2 > eig_rel_floor * s[0] ** 2).sum()))
    return sign_fix(vt[:k].T) if k else np.zeros((x.shape[1], 0))


def projavg_basis(x: np.ndarray, docs: np.ndarray, a: sp.csr_matrix, doc_dim: int, p_max: int, eig_rel_floor: float) -> dict:
    """Equal-weight aggregate of per-document supervised PCA: ``P = mean_d U_d U_d^T`` over the documents, ``U_d`` =
    ``doc_basis(..., cap=doc_dim)``; the basis is ``P``'s top-``p_max`` eigenvectors.

    Returns:
        ``{"U" (d x p_max), "eig", "trace" (of P), "n_docs", "n_docs_short" (fewer than doc_dim directions),
        "n_docs_empty" (none)}``.

    Raises:
        AssertionError: a degenerate spectrum of ``P`` at ``p_max``.
    """
    bases = [doc_basis(x[docs == d], a[docs == d], doc_dim, eig_rel_floor) for d in np.unique(docs)]
    ks = np.array([b.shape[1] for b in bases])
    w = np.concatenate(bases, axis=1) / np.sqrt(len(bases))   # W W^T = P
    p = w @ w.T
    ev, v = np.linalg.eigh(p)
    order = np.argsort(ev)[::-1][:p_max]
    ev, v = ev[order], v[:, order]
    assert ev[-1] > eig_rel_floor * ev[0], f"projector average: eigenvalue {p_max} is {ev[-1]:.3g}, the largest {ev[0]:.3g}: degenerate"
    return {"U": sign_fix(v), "eig": ev, "trace": float(np.trace(p)), "n_docs": len(bases),
            "n_docs_short": int((ks < doc_dim).sum()), "n_docs_empty": int((ks == 0).sum())}


def fit_basis(variant: str, x: np.ndarray, fidx: np.ndarray, docs: np.ndarray, a: sp.csr_matrix, a_perm: sp.csr_matrix,
              field_center: bool, n_fields: int, sc: dict, seed: int) -> dict:
    """One variant's fit on these spans (``docs``: each span's document): ``{"U", "means"}`` (+ ``"eig"``, ``"trace"``
    for the eigen variants, + counts for ``projavg``); ``U`` None for ``identity``, ``means`` None without field centring."""
    means = field_means(x, fidx, list(range(n_fields))) if field_center else None
    if variant == "identity":
        return {"U": None, "means": means}
    if variant == "random":
        return {"U": random_basis(x.shape[1], max(sc["dims"]), seed), "means": means}
    xf = x if means is None else x - means[fidx].astype(x.dtype)
    if variant == "projavg":
        return {**projavg_basis(xf, docs, a, sc["projavg"]["doc_dim"], max(sc["dims"]), sc["eig_rel_floor"]), "means": means}
    u, w, tr = spca_basis(xf, {"spca": a, "pca": None, "perm": a_perm}[variant], max(sc["dims"]), sc["eig_rel_floor"])
    return {"U": u, "means": means, "eig": w, "trace": tr}


def run_variant(variant: str, setting: dict, p: dict, seed: int, tr: dict, fidx_tr: np.ndarray, a: sp.csr_matrix, a_perm: sp.csr_matrix,
                rows_tr: list[np.ndarray], y_tr: np.ndarray, docs_tr: np.ndarray, te: dict, fidx_te: np.ndarray, n_fields: int,
                rows_ev: list[np.ndarray], y_ev: np.ndarray) -> tuple[dict, dict, np.ndarray | None]:
    """One variant of one model under one setting, every ``p`` and readout: out-of-fold train readouts, the 1-D
    logistic regression, test probabilities.

    Args:
        variant: one of ``VARIANTS``; setting: a ``params.spca.settings`` entry (``field_center`` read here; the kernel
            is already in ``a``, ``a_perm``).
        p: the config's ``params``; seed: seeds the folds, the random basis and the fits.
        tr: the model's centred train split; fidx_tr: its spans' field positions; a, a_perm: the (setting's) incidence
            and the permuted one.
        rows_tr, y_tr, docs_tr: the scored train subsets' member spans in ``tr``, labels and documents.
        te, fidx_te: the model's centred test split and its spans' field positions; n_fields: the number of fields.
        rows_ev, y_ev: the common test rows' member spans in ``te`` and labels.

    Returns:
        ``(metrics, probs, U)``: metrics keyed ``<dim>_<readout>_<name>`` or ``<dim>_<name>`` (``<dim>`` = ``p<k>`` or
        ``full``), ``{(dim, readout): P(valid) per common row}``, and the all-train ``U`` (None for ``identity``).

    Raises:
        AssertionError: a subset whose members are not all of its document, a fold with one class, a refit that
            differs, or readouts that change with the eigenvector signs.
    """
    sc, fc = p["spca"], setting["field_center"]
    readouts = list(sc["readouts"])
    dims = [FULL] if variant == "identity" else [f"p{k}" for k in sc["dims"]]
    cols = {FULL: None, **{f"p{k}": k for k in sc["dims"]}}
    span_doc = tr["doc_ids"]
    for r, d in zip(rows_tr, docs_tr):
        assert (span_doc[r] == d).all(), "a subset's member outside its document"
    folds = doc_folds(span_doc.tolist(), sc["n_folds"], seed)
    span_fold = np.array([folds[d] for d in span_doc.tolist()])
    sub_fold = np.array([folds[d] for d in docs_tr.tolist()])

    def zk(z, dim):
        return z if cols[dim] is None else z[:, :cols[dim]]

    oof = {(dm, r): np.full(len(rows_tr), np.nan) for dm in dims for r in readouts}
    for f in range(sc["n_folds"]):
        fit = span_fold != f
        assert y_tr[sub_fold == f].any() and (~y_tr[sub_fold == f]).any(), f"fold {f}: one class among its train subsets"
        b = fit_basis(variant, tr["X"][fit], fidx_tr[fit], span_doc[fit], a[fit], a_perm[fit], fc, n_fields, sc, seed)
        z = project(tr["X"], fidx_tr, b["means"], b["U"])
        rows_f = [rows_tr[j] for j in np.flatnonzero(sub_fold == f)]
        for dm in dims:
            for r, v in subset_scores(zk(z, dm), rows_f, readouts).items():
                oof[(dm, r)][sub_fold == f] = v
        del z
    full = fit_basis(variant, tr["X"], fidx_tr, span_doc, a, a_perm, fc, n_fields, sc, seed)
    u = full["U"]
    if variant == "spca":
        again = fit_basis(variant, tr["X"], fidx_tr, span_doc, a, a_perm, fc, n_fields, sc, seed)
        assert np.array_equal(u, again["U"]), f"{variant}: same-data refit gave a different U"
    z_tr, z_te = project(tr["X"], fidx_tr, full["means"], u), project(te["X"], fidx_te, full["means"], u)
    z_te_flip = None
    if u is not None:
        flip = np.where(np.arange(u.shape[1]) % 2, -1.0, 1.0)
        z_te_flip = project(te["X"], fidx_te, full["means"], u * flip)
    m: dict[str, float] = {}
    probs: dict[tuple[str, str], np.ndarray] = {}
    for dm in dims:
        s_te, s_in = subset_scores(zk(z_te, dm), rows_ev, readouts), subset_scores(zk(z_tr, dm), rows_tr, readouts)
        if z_te_flip is not None:
            s_fl = subset_scores(zk(z_te_flip, dm), rows_ev, readouts)
            for r in readouts:
                assert np.allclose(s_te[r], s_fl[r], rtol=1e-9, atol=1e-9 * np.abs(s_te[r]).max()), f"{variant} {dm} {r}: depends on eigenvector signs"
        for r in readouts:
            assert np.isfinite(oof[(dm, r)]).all()
            predict, coef, intercept = fit_dist_lr(oof[(dm, r)], y_tr, p["dist_lr"], seed)
            probs[(dm, r)] = predict(s_te[r])
            m.update({f"{dm}_{r}_lr_coef": coef, f"{dm}_{r}_lr_intercept": intercept,
                      f"{dm}_{r}_train_oof_auroc_feature": float(roc_auc_score(y_tr, -oof[(dm, r)])),
                      f"{dm}_{r}_train_insample_auroc_feature": float(roc_auc_score(y_tr, -s_in[r])),
                      f"{dm}_{r}_test_auroc_feature": float(roc_auc_score(y_ev, -s_te[r]))})
        m[f"{dm}_test_field_r2"] = field_r2(zk(z_te, dm), te["field"])
        if "eig" in full:
            m[f"{dm}_spectrum_share"] = float(full["eig"][:cols[dm]].sum() / full["trace"])
    if variant == "projavg":
        m.update({k: full[k] for k in ("n_docs", "n_docs_short", "n_docs_empty")})
    if variant == "spca":
        m["control_seed_determinism"] = 1.0
    return m, probs, u


def run_single(setting: dict, p: dict, seed: int, tr: dict, fidx_tr: np.ndarray, a: sp.csr_matrix, rows_tr: list[np.ndarray],
               y_tr: np.ndarray, docs_tr: np.ndarray, te: dict, fidx_te: np.ndarray, n_fields: int, rows_ev: list[np.ndarray],
               y_ev: np.ndarray) -> tuple[list[tuple[dict, dict]], dict]:
    """Supervised PCA of single, randomly drawn train documents, each applied to every other document.

    Documents are taken in a seeded random order; a document is drawn if its own fit (``doc_basis``) has at least
    ``max(params.spca.single.dims)`` non-degenerate directions, else skipped (counted), until ``single.n_docs`` are drawn.
    Field means (``field_center``) are those of ALL train spans (label-free). The 1-D logistic regression is trained on
    the train subsets of the OTHER documents: none of them was seen by the fit, so no folds are needed.

    Returns:
        ``(draws, summary)``: per draw ``(metrics, probs)`` as ``run_variant``'s (keys ``p<k>_<readout>_...``, plus
        ``doc_position`` = the document's position among the sorted train documents and ``doc_n_spans``,
        ``doc_n_directions``); ``summary``: ``n_drawn``, ``n_skipped``, and per (p, readout) the min / mean / max test
        AUROC over the draws.

    Raises:
        AssertionError: fewer eligible documents than ``n_docs``, or a train set (other documents) with one class.
    """
    sc, cfg = p["spca"], p["spca"]["single"]
    cap = max(cfg["dims"])
    means = field_means(tr["X"], fidx_tr, list(range(n_fields))) if setting["field_center"] else None
    xf = tr["X"] if means is None else tr["X"] - means[fidx_tr].astype(tr["X"].dtype)
    span_doc = tr["doc_ids"]
    docs = sorted(set(span_doc.tolist()))
    order = np.random.default_rng(seed).permutation(len(docs))
    draws, skipped = [], 0
    for j in order.tolist():
        if len(draws) == cfg["n_docs"]:
            break
        r = span_doc == docs[j]
        u = doc_basis(xf[r], a[r], cap, sc["eig_rel_floor"])
        if u.shape[1] < cap:
            skipped += 1
            continue
        draws.append((j, int(r.sum()), u))
    assert len(draws) == cfg["n_docs"], f"only {len(draws)} documents with >= {cap} directions"
    readouts = list(sc["readouts"])
    out, auc = [], defaultdict(list)
    for j, n_spans, u in draws:
        other = docs_tr != docs[j]
        assert y_tr[other].any() and (~y_tr[other]).any()
        rows_o = [rows_tr[i] for i in np.flatnonzero(other)]
        z_tr, z_te = project(tr["X"], fidx_tr, means, u), project(te["X"], fidx_te, means, u)
        m: dict[str, float] = {"doc_position": j, "doc_n_spans": n_spans, "doc_n_directions": int(u.shape[1])}
        probs = {}
        for k in cfg["dims"]:
            s_tr, s_te = subset_scores(z_tr[:, :k], rows_o, readouts), subset_scores(z_te[:, :k], rows_ev, readouts)
            for rd in readouts:
                predict, coef, intercept = fit_dist_lr(s_tr[rd], y_tr[other], p["dist_lr"], seed)
                probs[(f"p{k}", rd)] = predict(s_te[rd])
                m.update({f"p{k}_{rd}_lr_coef": coef, f"p{k}_{rd}_lr_intercept": intercept,
                          f"p{k}_{rd}_train_auroc_feature": float(roc_auc_score(y_tr[other], -s_tr[rd])),
                          f"p{k}_{rd}_test_auroc_feature": float(roc_auc_score(y_ev, -s_te[rd]))})
                auc[(k, rd)].append(float(roc_auc_score(y_ev, probs[(f"p{k}", rd)])))
            m[f"p{k}_test_field_r2"] = field_r2(z_te[:, :k], te["field"])
        out.append((m, probs))
    summary: dict[str, float] = {"n_drawn": len(draws), "n_skipped": skipped}
    for (k, rd), v in auc.items():
        summary[f"p{k}_{rd}_test_auroc_min"], summary[f"p{k}_{rd}_test_auroc_mean"], summary[f"p{k}_{rd}_test_auroc_max"] = (
            float(np.min(v)), float(np.mean(v)), float(np.max(v)))
    return out, summary


# ----------------------------------------------------------------------------- main
def check_spca_params(sc: dict) -> None:
    """``params.spca``: variants, dims, settings and readouts well formed (a bad one is an error, not a default)."""
    assert "spca" in sc["variants"] and set(sc["variants"]) <= set(VARIANTS) and len(set(sc["variants"])) == len(sc["variants"]), sc["variants"]
    assert sc["dims"] == sorted(set(sc["dims"])) and all(isinstance(k, int) and k > 0 for k in sc["dims"]), sc["dims"]
    assert sc["readouts"] and set(sc["readouts"]) <= set(READOUTS) and len(set(sc["readouts"])) == len(sc["readouts"]), sc["readouts"]
    names = [s["name"] for s in sc["settings"]]
    assert names and len(set(names)) == len(names) and all(n and "_" not in n for n in names), f"setting names {names} (unique, no '_')"
    for s in sc["settings"]:
        assert set(s) == {"name", "kernel", "field_center"} and s["kernel"] in KERNELS and isinstance(s["field_center"], bool), s
    for v, keys in (("projavg", {"doc_dim"}), ("single", {"n_docs", "dims"})):   # their blocks: required iff the variant runs
        assert (v in sc["variants"]) == (v in sc), f"params.spca.{v} must be given iff {v!r} is a variant"
        if v in sc:
            assert set(sc[v]) == keys, (v, sc[v])
    if "projavg" in sc:
        assert isinstance(sc["projavg"]["doc_dim"], int) and sc["projavg"]["doc_dim"] > 0
    if "single" in sc:
        d = sc["single"]["dims"]
        assert isinstance(sc["single"]["n_docs"], int) and sc["single"]["n_docs"] > 0
        assert d == sorted(set(d)) and all(isinstance(k, int) and k > 0 for k in d), d


def run(cfg: dict, runs_root: Path) -> dict:
    """Every model's supervised-PCA settings x variants x readouts and every direct judge on the same test subsets
    (see the module docstring).

    Args:
        cfg: the config (``id``, ``seed``, ``params``).
        runs_root: ``$RUNS_ROOT``; the model and judge runs are read from it and ``<id>/`` is written to it.

    Returns:
        The run's metrics (also written to ``metrics.json`` in the run directory and the figures directory).
    """
    p, seed = cfg["params"], cfg["seed"]
    sc = p["spca"]
    check_spca_params(sc)
    out = runs_root / cfg["id"]
    fig_dir = FIGURES_DIR / cfg["id"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    art_dir = out / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    labels = [s["label"] for s in (*p["models"], *p["judges"])]
    assert len(set(labels)) == len(labels) and p["models"], f"duplicate or no method labels {labels}"
    paths = {k: REPO_ROOT / p[k] for k in ("train_subsets", "test_subsets", "train_parents", "test_parents")}
    assert len(set(paths.values())) == 4, "train and test files overlap"
    sub_tr, sub_te = rs.load_subsets(paths["train_subsets"], paths["train_parents"]), rs.load_subsets(paths["test_subsets"], paths["test_parents"])
    assert not (set(sub_tr["doc"].tolist()) & set(sub_te["doc"].tolist())), "train/test documents overlap"
    selection = p["selection"]
    pos_tr, counts_tr = rs.select_rows(sub_tr, selection)
    pos_te, counts_te = rs.select_rows(sub_te, selection)
    n_selected_train, n_selected_test = len(pos_tr), len(pos_te)
    if selection is not None:
        pos_tr, balance_tr = rs.balance_cells(sub_tr, pos_tr, seed)
        counts_tr.update(balance_tr)
        sub_tr = rs.cut(sub_tr, pos_tr, link_twins=False)

    lms: dict[str, dict] = {}
    metrics: dict[str, float] = {}
    field_order = list(rr.LINE_FIELDS)
    for spec in p["models"]:
        label, layer = spec["label"], spec["layer"]
        assert isinstance(layer, int) and layer > 0, "layer must be a positive int (layer 0 is the constant null control)"
        extra = ("line_index", "value", "pair_id", "cell")
        tr = er.load_split(spec["train_run_id"], runs_root, layer, p["max_docs"], "relation_detection", extra)
        te = er.load_split(spec["test_run_id"], runs_root, layer, p["max_docs"], "relation_detection", extra)
        assert not (set(tr["doc_ids"].tolist()) & set(te["doc_ids"].tolist())), f"{label}: train/test documents overlap"
        for run_id, parents in ((spec["train_run_id"], paths["train_parents"]), (spec["test_run_id"], paths["test_parents"])):
            assert er.run_rows_path(run_id, runs_root, REPO_ROOT, "line") == parents, f"{run_id}: judged another file than {parents}"
        er.center_per_document(tr["X"], tr["doc_ids"])
        er.center_per_document(te["X"], te["doc_ids"])
        inc = {}
        for name, s, run_id in (("tr", tr, spec["train_run_id"]), ("te", te, spec["test_run_id"])):
            data = rr.load_line_data(run_id, runs_root, REPO_ROOT)
            a, _ = incidence(s["doc_ids"], s["field"], s["value"], s["line_index"], s["label_valid"], data["item_keys"],
                             item_lines(run_id, runs_root, data), data["eq"])
            inc[name] = (a, data)
        a_tr, data_tr = inc["tr"]
        idx_tr, rows_tr = rs.lm_member_spans(sub_tr, tr, data_tr, require_all=p["max_docs"] is None)
        idx_te, rows_te = rs.lm_member_spans(sub_te, te, inc["te"][1], require_all=False)
        check_label_rule(a_tr, rows_tr, sub_tr["y"][idx_tr])
        check_label_rule(inc["te"][0], rows_te, sub_te["y"][idx_te])   # a check only: the test incidence is never fit on
        prefix = rs.prefix_match_dev(rs.subset_features(te["X"], rows_te, "sum"), rs.cut(sub_te, idx_te))
        assert prefix[0] <= p["prefix_match_rtol"], f"{label}: hidden rows differ from their twins by {prefix[0]:.3g} -- misaligned spans?"
        metrics.update({f"{label}_layer": layer, f"{label}_prefix_match_dev": prefix[0], f"{label}_prefix_match_exact_share": prefix[1],
                        f"{label}_n_train_spans": int(len(tr["doc_ids"])), f"{label}_n_train_items": int(a_tr.shape[1]),
                        f"{label}_n_train_memberships": int(a_tr.nnz)})
        metrics.update({f"{label}_train_{k}": v for k, v in degree_report(a_tr, tr["field"], tr["label_valid"]).items()})
        perm = permute_within(np.char.add(np.char.add(tr["doc_ids"].astype(str), "|"), tr["field"].astype(str)), seed)
        lms[label] = {"tr": tr, "te": te, "a": a_tr, "perm": perm, "idx_tr": idx_tr, "rows_tr": rows_tr,
                      "idx_te": idx_te, "rows_te": dict(zip(idx_te.tolist(), rows_te)),
                      "fidx_tr": field_index(tr["field"], field_order), "fidx_te": field_index(te["field"], field_order)}
    judges = {spec["label"]: rs.load_judge(spec, runs_root, sub_te) for spec in p["judges"]}

    # The common set, as relation_set_detection: test rows every method scored, then balanced (corrupted-parent selections).
    selected = set(pos_te.tolist())
    scored = {k: sorted(set(i.tolist()) & selected)
              for k, i in {**{k: v["idx_te"] for k, v in lms.items()}, **{k: v["idx"] for k, v in judges.items()}}.items()}
    common = sorted(set.intersection(*(set(i) for i in scored.values())))
    assert common, "no test row was scored by every method"
    evaluated = common
    if selection is not None:
        evaluated, balance_te = rs.balance_cells(sub_te, np.array(common), seed)
        evaluated = evaluated.tolist()
        counts_te.update(balance_te)
    ev = rs.cut(sub_te, np.array(evaluated), link_twins=selection is None)
    metrics.update({"n_test_subsets_file": len(sub_te["subset_id"]), "n_common_test_rows": len(common),
                    "n_selected_train_rows": n_selected_train, "n_selected_test_rows": n_selected_test})
    metrics.update({f"train_{k}": v for k, v in counts_tr.items()})
    metrics.update({f"test_{k}": v for k, v in counts_te.items()})
    for label, i in scored.items():
        metrics[f"{label}_n_test_rows"], metrics[f"{label}_n_dropped_rows"] = len(i), len(i) - len(common)
    metrics.update(rs.structure_baseline(sub_tr, ev, p, seed, selection is not None))

    probs_by_method: dict[str, np.ndarray] = {}
    for spec in p["models"]:
        label, m = spec["label"], lms[spec["label"]]
        rows_ev = [m["rows_te"][i] for i in evaluated]
        y_tr, docs_tr = sub_tr["y"][m["idx_tr"]], sub_tr["doc"][m["idx_tr"]]
        assert y_tr.any() and (~y_tr).any(), f"{label}: one class missing in the train subsets"
        metrics[f"{label}_n_train"], metrics[f"{label}_n_train_valid"] = int(len(y_tr)), int(y_tr.sum())
        kernel_free: dict[tuple[str, bool], tuple] = {}   # pca / random / identity do not read the kernel: fit once per field_center
        saved = {}
        for setting in sc["settings"]:
            a_s = m["a"] if setting["kernel"] == "raw" else normalize_rows(m["a"])
            a_perm = a_s[m["perm"]]
            by_variant: dict[str, dict] = {}
            for variant in sc["variants"]:
                if variant == "single":   # one method per drawn document: single<j>
                    draws, summary = run_single(setting, p, seed, m["tr"], m["fidx_tr"], a_s, m["rows_tr"], y_tr, docs_tr, m["te"],
                                                m["fidx_te"], len(field_order), rows_ev, ev["y"])
                    metrics.update({f"{label}_{setting['name']}_single_{k}": v for k, v in summary.items()})
                    results = [(f"single{j}", vm, vp) for j, (vm, vp) in enumerate(draws)]
                else:
                    key = (variant, setting["field_center"])
                    if variant in KERNEL_FREE and key in kernel_free:
                        vm, vp, u = kernel_free[key]
                    else:
                        vm, vp, u = run_variant(variant, setting, p, seed, m["tr"], m["fidx_tr"], a_s, a_perm, m["rows_tr"], y_tr, docs_tr,
                                                m["te"], m["fidx_te"], len(field_order), rows_ev, ev["y"])
                        if variant in KERNEL_FREE:
                            kernel_free[key] = (vm, vp, u)
                    if variant in ("spca", "projavg"):
                        np.savez_compressed(art_dir / f"{label}_{setting['name']}_{variant}_basis.npz", U=u.astype(np.float32),
                                            dims=np.array(sc["dims"]), layer=spec["layer"], seed=seed)
                    results = [(variant, vm, vp)]
                for vname, vm, vp in results:
                    base = f"{label}_{setting['name']}_{vname}"
                    metrics.update({f"{base}_{k}": v for k, v in vm.items()})
                    by_variant[vname] = vp
                    for (dm, r), probs in vp.items():
                        name = f"{base}_{dm}_{r}"
                        probs_by_method[name] = probs
                        saved[f"prob_valid_{setting['name']}_{vname}_{dm}_{r}"] = probs
                        metrics.update({f"{name}_{k_}": v for k_, v in rs.score_method(name, ev, probs, p, seed).items()})
            # ablation direction: supervision should beat every control, at every p and readout (identity: vs its one
            # method); projavg is compared the same way. Single documents have their own dims: summarised, not compared.
            for variant in sc["variants"]:
                if variant in ("spca", "single"):
                    continue
                for k in sc["dims"]:
                    for r in sc["readouts"]:
                        other = by_variant[variant][(FULL if variant == "identity" else f"p{k}", r)]
                        lo, hi = rs.doc_bootstrap_auroc_diff(ev["y"], by_variant["spca"][(f"p{k}", r)], other, ev["doc"],
                                                             p["report"]["n_boot"], p["ci_level"], seed)
                        key = f"{label}_{setting['name']}_p{k}_{r}_test_auroc_spca_minus_{variant}_ci"
                        metrics[f"{key}_lo"], metrics[f"{key}_hi"] = lo, hi
        np.savez_compressed(art_dir / f"{label}_test_predictions.npz", subset_id=ev["subset_id"], label_valid=ev["y"], **saved)
    for spec in p["judges"]:
        label, j = spec["label"], judges[spec["label"]]
        pos = {int(i): n for n, i in enumerate(j["idx"].tolist())}
        probs = j["probs"][[pos[i] for i in evaluated]].astype(np.float64)
        np.savez_compressed(art_dir / f"{label}_test_predictions.npz", subset_id=ev["subset_id"], prob_valid=probs, label_valid=ev["y"])
        probs_by_method[label] = probs
        for k_, v in {**rs.score_method(label, ev, probs, p, seed), "n_excluded_overlong": j["n_excluded"], **j["extra"]}.items():
            metrics[f"{label}_{k_}"] = v
    metrics.update(rs.report(ev, probs_by_method, metrics, {**p, "bilinear": None}, seed, fig_dir, out))   # no bilinear probe here
    metrics_text = json.dumps(metrics, indent=2) + "\n"
    (out / "metrics.json").write_text(metrics_text)
    (fig_dir / "metrics.json").write_text(metrics_text)
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    """Run the config at ``sys.argv[1]`` (``$RUNS_ROOT`` from the environment); its snapshot is copied to the run directory."""
    cfg_path = Path(sys.argv[1])
    cfg = yaml.safe_load(cfg_path.read_text())
    runs_root = Path(os.environ["RUNS_ROOT"])
    out = runs_root / cfg["id"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, out / "config.snapshot.yaml")
    run(cfg, runs_root)


if __name__ == "__main__":
    main()
