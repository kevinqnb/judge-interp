"""Per-extraction relational subspaces: supervised PCA and multi-label LDA fit on ONE extraction's entities at a time,
evaluated by the multi-label LDA objective on other extractions and by subspace similarity across extractions.

Usage: ``uv run --python 3.12 --extra analysis python analysis/relation_subspace.py analysis/configs/relation_subspace/<id>.yaml``

Data (per ``params.models`` entry: a ``relation_detection`` train run and test run on the line parents, one layer).
An extraction ``E`` is one judged parent prompt (``line/<split>.json``, m = 2-5 shown fields of one line item):

* ``X_E`` (m x d): the activations of its shown values (last token of the value; per-document mean-centred, then,
  if ``params.field_center``, minus each field's mean span, the means estimated on the kept TRAIN spans only and
  applied to both splits).
* ``Y_E`` (m x k, 0/1): ``Y[i, t] = 1`` iff line item ``t`` of the document has, for span ``i``'s field, a value equal
  to the span's under the label rule's equivalence (``vrdu_common.make_eq``). Columns are the document's items with
  at least one member among ``E``'s spans, in document order (``line_index``). A value shared by several items makes
  a span a member of each.

Kept extractions: every clean parent (the twins of every cell) and the corrupted parents whose error type is in
``params.corrupted_types`` (``intra_document``: every corrupted value is another item's, so every span has a label;
asserted). Corrupted ``cross_item`` parents are not kept (a swapped value is usually no item's). Strata: ``clean`` and
each corrupted type.

Methods (``analysis/subspace_methods.py``; both work in the core: the span of the extraction's centred entities,
dimension r <= m - 1): ``mlda`` = top-p generalised eigenvectors of ``(S_b, S_w + lam I)``, ``lam = lam_rel`` times the
mean nonzero eigenvalue of the extraction's ``S_w``; ``spca`` = top-p eigenvectors of ``X^T H Y Y^T H X`` (Barshan et
al. 2011). Controls: ``shuffled_<method>`` (the method fit with ``Y``'s rows permuted within the extraction, seeded;
scored against the TRUE labels), ``random_span`` (a random p-dim subspace of the core), ``random_ambient`` (a random
p-dim subspace of R^d; expected similarity p / d).

An extraction is FITTABLE at p iff, for the true and the shuffled labels alike, ``S_w != 0`` and ``rank S_b`` and
``rank X^T H L H X`` are >= p. It is EVALUABLE iff ``S_w != 0`` and ``S_b != 0`` (else ``J`` is 0 or undefined for
every subspace). The others are counted per stratum, not scored.

Evaluations, per p in ``params.dims``:

1. Train score: ``J(W_E)`` on ``E`` itself, every fittable train extraction (``J`` = ``tr((W^T S_w W + lam I)^{-1}
   W^T S_b W)``, ``W`` orthonormal; the MLDA objective). Checks: ``J(mlda) = sum of its top-p eigenvalues`` and
   ``J(mlda) >= J`` of every other variant (MLDA is the maximiser).
2. Test score: ``params.n_fit_per_type`` fittable train extractions per stratum (seeded draw) are each scored on every
   evaluable TEST extraction; a fit's test score per eval stratum is its mean ``J`` over that stratum.
3. Similarity: each drawn train fit against every fittable test extraction's fit of the same variant: the mean
   squared singular value of ``W_i^T W_j``.
   Train and test documents are disjoint, so no pair shares a document.
Every value is reported per (fit stratum [x eval stratum]): mean, median and a document-bootstrap interval of the
mean (``params.n_boot``, ``params.ci_level``, resampling the fits' train documents), plus the paired difference of
each method against each control, pooled and (suffix ``_rgtp``) over the fits with r > p only (with p = r every in-core
variant is the whole core, so the difference is 0 by construction). Also per fit m, and the share of fits with ``p = r`` (the subspace is the whole
core: every in-core variant then coincides; asserted, mlda vs spca similarity 1).

Outputs: ``$RUNS_ROOT/<id>/metrics.json`` (also ``analysis/figures/<id>/metrics.json``) and
``artifacts/<label>_train.npz`` (per train extraction: ids, stratum, m, r, k, eligibility, train scores),
``artifacts/<label>_p<p>_<variant>_pairs.npz`` (drawn fits x test extractions: ``J`` and similarity matrices).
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
import yaml

_here = Path(__file__).parent
_rr_spec = importlib.util.spec_from_file_location("analysis_relation_detection", _here / "relation_detection.py")
rr = importlib.util.module_from_spec(_rr_spec)
_rr_spec.loader.exec_module(rr)  # line data, label rule, sample grouping
er = rr.er                       # split loader, per-document centring
_sm_spec = importlib.util.spec_from_file_location("analysis_subspace_methods", _here / "subspace_methods.py")
sm = importlib.util.module_from_spec(_sm_spec)
_sm_spec.loader.exec_module(sm)
REPO_ROOT = rr.REPO_ROOT
FIGURES_DIR = _here / "figures"

CLEAN = "clean"
CONTROLS = ("shuffled", "random_span", "random_ambient")
SPLIT_CODE = {"train": 0, "test": 1}
TOL = 1e-8   # relative tolerance of the in-run identities (MLDA optimality, full-core similarity)


# ------------------------------------------------------------------------ extractions
def doc_items(run_id: str, runs_root: Path, data: dict) -> dict[str, list[int]]:
    """Each document's items' ``line_index`` in the order of ``data["item_keys"]`` (``rr.load_line_data``).

    Raises:
        AssertionError: the base file read here gives other items or an order that is not ``line_index`` order
            (document order).
    """
    params = yaml.safe_load((runs_root / run_id / "config.snapshot.yaml").read_text())["params"]
    spec = rr.load_dataset_spec(REPO_ROOT / params["dataset_config"])
    path = REPO_ROOT / params["data_root"] / spec.split_path.format(split=params["split"])
    items: dict[str, list[dict]] = defaultdict(list)
    for it in rr.read_base(path.parent / f"{params['split']}_base.json", rr.LINE_FIELDS, ["document_id", "line_index"]):
        items[it["document_id"]].append(it)
    assert set(items) == set(data["item_keys"]), f"{run_id}: base documents differ from the line data's"
    out = {}
    for d, its in items.items():
        assert rr.item_keys(its, rr.LINE_FIELDS, data["eq"]) == data["item_keys"][d], f"{run_id}/{d}: item order differs"
        li = [int(it["line_index"]) for it in its]
        assert li == sorted(li) and len(set(li)) == len(li), f"{run_id}/{d}: items not in line_index order"
        out[d] = li
    return out


def build_extractions(split: dict, data: dict, lines: dict[str, list[int]], corrupted_types: list[str],
                      require_all: bool) -> tuple[list[dict], dict]:
    """The kept extractions of one split, with their labels.

    Args:
        split: ``er.load_split`` output (with ``line_index``, ``value``, ``pair_id`` columns).
        data: ``rr.load_line_data`` of the same run; lines: ``doc_items``.
        corrupted_types: corrupted parents' error types to keep (clean parents are always kept).
        require_all: every row of the line file must have been judged (a full split; False under ``max_docs``).

    Returns:
        ``(extractions, counts)``. Each extraction: ``{doc, ordinal, stratum, m, rows (span indices, shown order),
        fields, y (m x k, int8), items (the k columns' line_index)}``, sorted by ``(doc, ordinal)``; counts of
        prompts per error type and of kept ones.

    Raises:
        AssertionError: a prompt not in the line file or disagreeing with it, a span with no item, a clean span
            that is not a value of its own item, or a corrupted span that is.
    """
    groups = sorted(rr.group_rows(split), key=lambda g: (g["doc"], g["ordinal"]))
    seen, out, counts = set(), [], defaultdict(int)
    for g in groups:
        et = str(split["row_error_type"][g["rows"][0]])
        key = (g["pair_id"], et == "")
        assert key in data["rows"] and key not in seen, f"{g['doc']}/{g['ordinal']}: prompt {key} not in the line file, or twice"
        seen.add(key)
        row = data["rows"][key]
        assert row["document_id"] == g["doc"] and sorted(row["fields"]) == sorted(g["fields"]), (key, row["fields"], g["fields"])
        assert (row["error_type"] or "") == et, (key, row["error_type"], et)
        counts[f"n_prompts_{et or CLEAN}"] += 1
        if et and et not in corrupted_types:
            continue
        d, keys = g["doc"], data["item_keys"][g["doc"]]
        hits = []
        for i, f in zip(g["rows"], g["fields"]):
            v = str(split["value"][i])
            assert v == row[f], f"{key} {f!r}: span value {v!r} differs from the line file's {row[f]!r}"
            h = [t for t, ik in enumerate(keys) if ik[f] is not None and ik[f] == data["eq"](f, v)]
            assert h, f"{key} {f}={v!r}: a span that is no item's value (error type {et!r})"
            own = lines[d].index(int(split["line_index"][i]))
            assert (own in h) == bool(split["label_valid"][i]), f"{key} {f}={v!r}: own item {'not ' if split['label_valid'][i] else ''}matched"
            hits.append(h)
        cols = sorted(set().union(*hits))
        y = np.zeros((len(hits), len(cols)), dtype=np.int8)
        for i, h in enumerate(hits):
            y[i, [cols.index(t) for t in h]] = 1
        out.append({"doc": d, "ordinal": int(g["ordinal"]), "stratum": et or CLEAN, "m": len(g["rows"]),
                    "rows": np.array(g["rows"]), "fields": list(g["fields"]), "y": y, "items": [lines[d][t] for t in cols]})
    if require_all:
        assert seen == set(data["rows"]), f"{len(set(data['rows']) - seen)} line-file prompts were not judged"
    counts["n_extractions"] = len(out)
    return out, dict(counts)


def field_centre(xs: list[np.ndarray], fields: list[list[str]], means: dict[str, np.ndarray] | None) -> tuple[list[np.ndarray], dict]:
    """Each extraction's ``X`` minus its fields' means (``means`` None: estimate them from these extractions)."""
    if means is None:
        acc: dict[str, list[np.ndarray]] = defaultdict(list)
        for x, fs in zip(xs, fields):
            for row, f in zip(x, fs):
                acc[f].append(row)
        means = {f: np.mean(np.stack(v).astype(np.float64), axis=0) for f, v in acc.items()}
    for fs in fields:
        assert set(fs) <= set(means), f"fields {sorted(set(fs) - set(means))} have no train mean"
    return [x.astype(np.float64) - np.stack([means[f] for f in fs]) for x, fs in zip(xs, fields)], means


# ------------------------------------------------------------------------ per-extraction preparation and fits
def prepare(exs: list[dict], xs: list[np.ndarray], prm: dict, seed: int, split_name: str) -> list[dict]:
    """Core basis, true and shuffled label parts of every extraction (adds ``core``, ``lab``, ``lab_sh``,
    ``shuffle_identity``, ``r``, ``k`` to copies of ``exs``). The shuffle permutes ``Y``'s rows, seeded by (seed, split,
    position), redrawn until it changes ``Y``; it cannot when all rows are equal (``shuffle_identity``; then
    ``S_b = 0`` and the extraction is not fittable)."""
    out = []
    for j, (e, x) in enumerate(zip(exs, xs)):
        assert x.shape[0] == e["y"].shape[0] == e["m"]
        c = sm.core_basis(x, prm["eig_rel_floor"])
        rng = np.random.default_rng([seed, SPLIT_CODE[split_name], j, 0])
        y_sh = e["y"]
        if len({row.tobytes() for row in e["y"]}) > 1:   # redraw until the labels move (terminates: rows differ)
            while np.array_equal(y_sh, e["y"]):
                y_sh = e["y"][rng.permutation(e["m"])]
        out.append({**e, "core": c, "r": c["r"], "k": int(e["y"].shape[1]),
                    "lab": sm.label_part(c["z"], e["y"], prm["lam_rel"], prm["eig_rel_floor"]),
                    "lab_sh": sm.label_part(c["z"], y_sh, prm["lam_rel"], prm["eig_rel_floor"]),
                    "shuffle_identity": bool(np.array_equal(y_sh, e["y"]))})
    return out


def variants(prm: dict) -> list[str]:
    """``params.methods``, then the controls: ``shuffled_<method>`` per method, ``random_span``, ``random_ambient``."""
    out = list(prm["methods"])
    for c in prm["controls"]:
        out += [f"shuffled_{m}" for m in prm["methods"]] if c == "shuffled" else [c]
    return out


def fittable(e: dict, p: int) -> bool:
    """True and shuffled labels both give p-dimensional MLDA and SPCA subspaces."""
    return sm.fittable(e["lab"], p) and sm.fittable(e["lab_sh"], p)


def fit_variant(e: dict, variant: str, p: int, seed: int, split_name: str, pos: int, d: int) -> tuple[bool, np.ndarray]:
    """The variant's subspace for a fittable extraction ``e`` at position ``pos`` of its split: ``(True, V)`` with ``V``
    (r x p) in the core (``W = Q V``) or, for ``random_ambient``, ``(False, W)`` (d x p); orthonormal columns."""
    vcode = {"random_span": 1, "random_ambient": 2}
    if variant in sm.METHODS:
        return True, sm.fit(variant, e["lab"], p)[0]
    if variant.startswith("shuffled_"):
        return True, sm.fit(variant.removeprefix("shuffled_"), e["lab_sh"], p)[0]
    rng = np.random.default_rng([seed, SPLIT_CODE[split_name], pos, vcode[variant], p])
    if variant == "random_span":
        return True, sm.random_orthonormal(e["r"], p, rng)
    assert variant == "random_ambient", variant
    return False, sm.random_orthonormal(d, p, rng)


def ambient(e: dict, fitted: tuple[bool, np.ndarray]) -> np.ndarray:
    """``W`` (d x p) of a ``fit_variant`` result."""
    in_core, m_ = fitted
    return e["core"]["Q"] @ m_ if in_core else m_


def own_score(e: dict, fitted: tuple[bool, np.ndarray]) -> float:
    """``J`` of a ``fit_variant`` result on its own extraction (true labels)."""
    in_core, m_ = fitted
    g = m_.T if in_core else m_.T @ e["core"]["Q"]
    return float(sm.objective(g[None], e["lab"]["s_w"], e["lab"]["s_b"], e["lab"]["lam"])[0])


def test_scores(w: np.ndarray, te: list[dict], block: int) -> np.ndarray:
    """``J`` of each subspace of the stack ``w`` (A x d x p) on each extraction of ``te`` (true labels): (A x len(te)).
    ``W^T Q`` for a block of ``block`` extractions is one matmul."""
    a, d, p = w.shape
    wt = w.transpose(0, 2, 1).reshape(a * p, d)
    out = np.empty((a, len(te)))
    for b0 in range(0, len(te), block):
        chunk = te[b0:b0 + block]
        g = (wt @ np.concatenate([e["core"]["Q"] for e in chunk], axis=1)).reshape(a, p, -1)
        c0 = 0
        for i, e in enumerate(chunk):
            r = e["r"]
            out[:, b0 + i] = sm.objective(g[:, :, c0:c0 + r], e["lab"]["s_w"], e["lab"]["s_b"], e["lab"]["lam"])
            c0 += r
        assert c0 == g.shape[2]
    return out


def evaluable(e: dict) -> bool:
    """``J`` is defined and not identically 0 on ``e``: ``S_w != 0`` and ``S_b != 0``."""
    return e["lab"]["lam"] is not None and e["lab"]["rank_b"] >= 1


# ------------------------------------------------------------------------ statistics
def doc_boot_mean(v: np.ndarray, docs: np.ndarray, n_boot: int, ci_level: float, seed: int) -> tuple[float, float]:
    """Percentile interval of ``mean(v)`` over ``n_boot`` resamples of the documents (each with all its values)."""
    assert len(v) == len(docs) and len(v) and np.isfinite(v).all()
    ud, inv = np.unique(docs, return_inverse=True)
    s, c = np.bincount(inv, weights=v, minlength=len(ud)), np.bincount(inv, minlength=len(ud)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(ud), size=(n_boot, len(ud)))
    boots = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    a = (1 - ci_level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def summarise(prefix: str, v: np.ndarray, docs: np.ndarray, prm: dict, seed: int, ci: bool = True) -> dict:
    """``<prefix>_{n,mean,median}`` and (``ci``) ``<prefix>_mean_ci_{lo,hi}``; nothing if ``v`` is empty."""
    if not len(v):
        return {f"{prefix}_n": 0}
    out = {f"{prefix}_n": int(len(v)), f"{prefix}_mean": float(v.mean()), f"{prefix}_median": float(np.median(v))}
    if ci:
        out[f"{prefix}_mean_ci_lo"], out[f"{prefix}_mean_ci_hi"] = doc_boot_mean(v, docs, prm["n_boot"], prm["ci_level"], seed)
    return out


# ------------------------------------------------------------------------ one model
def evaluate(tr: list[dict], te: list[dict], d: int, prm: dict, seed: int, art_dir: Path | None, label: str) -> dict:
    """Every p and variant on prepared train / test extractions (``prepare``); returns the metrics (keys without the
    model label) and writes the artifacts if ``art_dir`` is given."""
    vs = variants(prm)
    strata = [CLEAN, *prm["corrupted_types"]]
    m_out: dict[str, float] = {}
    for split_name, exs in (("train", tr), ("test", te)):
        for s in strata:
            sel = [e for e in exs if e["stratum"] == s]
            m_out[f"{split_name}_{s}_n_extractions"] = len(sel)
            m_out[f"{split_name}_{s}_n_sw_zero"] = sum(e["lab"]["lam"] is None for e in sel)
            m_out[f"{split_name}_{s}_n_sb_zero"] = sum(e["lab"]["rank_b"] == 0 for e in sel)
            m_out[f"{split_name}_{s}_n_evaluable"] = sum(evaluable(e) for e in sel)
            m_out[f"{split_name}_{s}_n_shuffle_identity"] = sum(e["shuffle_identity"] for e in sel)
            if sel:
                m_out[f"{split_name}_{s}_k_mean"] = float(np.mean([e["k"] for e in sel]))
                m_out[f"{split_name}_{s}_r_mean"] = float(np.mean([e["r"] for e in sel]))
    te_eval = [j for j, e in enumerate(te) if evaluable(e)]
    assert te_eval, "no evaluable test extraction"
    train_rows: dict[str, np.ndarray] = {"doc": np.array([e["doc"] for e in tr]), "ordinal": np.array([e["ordinal"] for e in tr]),
                                         "stratum": np.array([e["stratum"] for e in tr]), "m": np.array([e["m"] for e in tr]),
                                         "r": np.array([e["r"] for e in tr]), "k": np.array([e["k"] for e in tr])}
    for p in prm["dims"]:
        fit_tr = np.array([fittable(e, p) for e in tr])
        fit_te = np.array([fittable(e, p) for e in te])
        train_rows[f"p{p}_fittable"] = fit_tr
        for split_name, exs, ok in (("train", tr, fit_tr), ("test", te, fit_te)):
            for s in strata:
                sel = np.array([e["stratum"] == s for e in exs], dtype=bool)
                m_out[f"p{p}_{split_name}_{s}_n_fittable"] = int((ok & sel).sum())
                m_out[f"p{p}_{split_name}_{s}_n_not_fittable_true"] = int(sum(not sm.fittable(e["lab"], p) for e, q in zip(exs, sel) if q))
                m_out[f"p{p}_{split_name}_{s}_n_not_fittable_shuffled_only"] = int(sum(
                    sm.fittable(e["lab"], p) and not sm.fittable(e["lab_sh"], p) for e, q in zip(exs, sel) if q))
        # 1. train scores, every fittable train extraction; MLDA optimality and the full-core identity
        idx_tr = np.flatnonzero(fit_tr)
        fits_tr = {v: [fit_variant(tr[j], v, p, seed, "train", j, d) for j in idx_tr] for v in vs}
        js = {v: np.array([own_score(tr[j], f) for j, f in zip(idx_tr, fits_tr[v])]) for v in vs}
        eig_sum = np.array([sm.fit("mlda", tr[j]["lab"], p)[1].sum() for j in idx_tr])
        assert np.allclose(js["mlda"], eig_sum, rtol=1e-6, atol=0), "J(mlda) != sum of its top-p eigenvalues"
        for v in vs:
            assert (js[v] <= js["mlda"] * (1 + 1e-6) + 1e-12).all(), f"p{p}: {v} beats mlda on its own extraction"
        full = np.array([tr[j]["r"] == p for j in idx_tr])
        if full.any() and "spca" in vs:
            sim_full = np.array([np.sum((fits_tr["mlda"][a][1].T @ fits_tr["spca"][a][1]) ** 2) / p for a in np.flatnonzero(full)])
            assert np.allclose(sim_full, 1.0, atol=TOL), "p = r but mlda and spca span different subspaces"
        for v in vs:
            col = np.full(len(tr), np.nan)
            col[idx_tr] = js[v]
            train_rows[f"p{p}_{v}_train_J"] = col
        docs_tr = np.array([tr[j]["doc"] for j in idx_tr])
        strat_tr = np.array([tr[j]["stratum"] for j in idx_tr])
        m_tr = np.array([tr[j]["m"] for j in idx_tr])
        for s in strata:
            sel = strat_tr == s
            m_out[f"p{p}_{s}_full_core_share"] = float(full[sel].mean()) if sel.any() else float("nan")
            for v in vs:
                m_out.update(summarise(f"p{p}_{v}_train_J_{s}", js[v][sel], docs_tr[sel], prm, seed))
                for mm in sorted(set(m_tr[sel].tolist())):
                    s2 = sel & (m_tr == mm)
                    m_out.update(summarise(f"p{p}_{v}_train_J_{s}_m{mm}", js[v][s2], docs_tr[s2], prm, seed, ci=False))
            for meth in prm["methods"]:
                for v in vs:
                    if v != meth and v not in prm["methods"]:
                        diff = js[meth] - js[v]
                        m_out.update(summarise(f"p{p}_{meth}_minus_{v}_train_J_{s}", diff[sel], docs_tr[sel], prm, seed))
                        m_out.update(summarise(f"p{p}_{meth}_minus_{v}_train_J_{s}_rgtp", diff[sel & ~full], docs_tr[sel & ~full], prm, seed))
        # 2-3. a seeded draw of fittable train extractions, scored on every evaluable test extraction (J) and compared
        # with every fittable test extraction's fit (similarity)
        rng = np.random.default_rng([seed, p, 7])
        draw = []
        for s in strata:
            cand = idx_tr[strat_tr == s]
            assert len(cand) >= prm["n_fit_per_type"], f"p{p}: only {len(cand)} fittable {s} train extractions"
            draw += sorted(rng.choice(cand, size=prm["n_fit_per_type"], replace=False).tolist())
        draw = np.array(draw)
        pos_in = {j: a for a, j in enumerate(idx_tr)}
        d_docs = np.array([tr[j]["doc"] for j in draw])
        d_strat = np.array([tr[j]["stratum"] for j in draw])
        d_m = np.array([tr[j]["m"] for j in draw])
        d_r = np.array([tr[j]["r"] for j in draw])
        idx_te = np.flatnonzero(fit_te)
        e_strat = np.array([te[j]["stratum"] for j in te_eval])
        f_strat = np.array([te[j]["stratum"] for j in idx_te])
        per_fit: dict[tuple[str, str, str], np.ndarray] = {}
        for v in vs:
            w = np.stack([ambient(tr[j], fits_tr[v][pos_in[j]]) for j in draw])                 # (draw, d, p)
            jm = test_scores(w, [te[j] for j in te_eval], prm["test_block"])                       # (draw, eval)
            w_te = np.stack([ambient(te[j], fit_variant(te[j], v, p, seed, "test", j, d)) for j in idx_te])
            sim = sm.similarity(w, w_te)                                 # (draw, fittable test)
            assert np.isfinite(jm).all() and np.isfinite(sim).all() and (sim >= -TOL).all() and (sim <= 1 + TOL).all()
            if art_dir is not None:
                np.savez_compressed(art_dir / f"{label}_p{p}_{v}_pairs.npz", J=jm.astype(np.float32), similarity=sim.astype(np.float32),
                                    fit_doc=d_docs, fit_ordinal=np.array([tr[j]["ordinal"] for j in draw]), fit_stratum=d_strat,
                                    eval_doc=np.array([te[j]["doc"] for j in te_eval]), eval_ordinal=np.array([te[j]["ordinal"] for j in te_eval]),
                                    eval_stratum=e_strat, sim_doc=np.array([te[j]["doc"] for j in idx_te]),
                                    sim_ordinal=np.array([te[j]["ordinal"] for j in idx_te]), sim_stratum=f_strat)
            for t in strata:
                if (e_strat == t).any():
                    per_fit[(v, "test_J", t)] = jm[:, e_strat == t].mean(axis=1)
                if (f_strat == t).any():
                    per_fit[(v, "similarity", t)] = sim[:, f_strat == t].mean(axis=1)
            per_fit[(v, "test_J", "all")] = jm.mean(axis=1)
            per_fit[(v, "similarity", "all")] = sim.mean(axis=1)
        m_out[f"p{p}_random_ambient_similarity_expected"] = p / d
        for (v, what, t), val in per_fit.items():
            for s in strata:
                sel = d_strat == s
                m_out.update(summarise(f"p{p}_{v}_{what}_{s}_to_{t}", val[sel], d_docs[sel], prm, seed))
                if t == "all":
                    for mm in sorted(set(d_m[sel].tolist())):
                        s2 = sel & (d_m == mm)
                        m_out.update(summarise(f"p{p}_{v}_{what}_{s}_m{mm}_to_all", val[s2], d_docs[s2], prm, seed, ci=False))
        for meth in prm["methods"]:
            for v in vs:
                if v == meth or v in prm["methods"]:
                    continue
                for what in ("test_J", "similarity"):
                    for t in [*strata, "all"]:
                        if (meth, what, t) not in per_fit:
                            continue
                        for s in strata:
                            diff = per_fit[(meth, what, t)] - per_fit[(v, what, t)]
                            for suffix, sel in (("", d_strat == s), ("_rgtp", (d_strat == s) & (d_r > p))):
                                m_out.update(summarise(f"p{p}_{meth}_minus_{v}_{what}_{s}_to_{t}{suffix}", diff[sel], d_docs[sel], prm, seed))
        for s in strata:
            sel = d_strat == s
            m_out[f"p{p}_draw_{s}_full_core_share"] = float(np.mean([tr[j]["r"] == p for j in draw[sel]]))
        # seed determinism: the test fits again
        for v in vs:
            again = np.stack([ambient(te[j], fit_variant(te[j], v, p, seed, "test", j, d)) for j in idx_te[:prm["n_determinism"]]])
            first = np.stack([ambient(te[j], fit_variant(te[j], v, p, seed, "test", j, d)) for j in idx_te[:prm["n_determinism"]]])
            assert np.array_equal(again, first), f"p{p} {v}: refit differs"
        m_out[f"p{p}_seed_determinism"] = 1.0
    if art_dir is not None:
        np.savez_compressed(art_dir / f"{label}_train.npz", **train_rows)
    return m_out


# ----------------------------------------------------------------------------- main
def check_params(prm: dict) -> None:
    """Required keys well formed (a bad value is an error, not a default)."""
    assert prm["methods"] and set(prm["methods"]) <= set(sm.METHODS) and len(set(prm["methods"])) == len(prm["methods"]), prm["methods"]
    assert set(prm["controls"]) <= set(CONTROLS) and len(set(prm["controls"])) == len(prm["controls"]), prm["controls"]
    assert prm["dims"] == sorted(set(prm["dims"])) and all(isinstance(k, int) and k > 0 for k in prm["dims"]), prm["dims"]
    assert set(prm["corrupted_types"]) <= {"intra_document"}, "only intra_document parents label every span"
    assert isinstance(prm["field_center"], bool)
    assert prm["lam_rel"] > 0 and 0 < prm["eig_rel_floor"] < 1e-3 and 0 < prm["ci_level"] < 1
    assert isinstance(prm["n_fit_per_type"], int) and prm["n_fit_per_type"] > 0
    assert all(isinstance(prm[k], int) and prm[k] > 0 for k in ("n_boot", "n_determinism", "test_block")), prm


def load_model(spec: dict, prm: dict, runs_root: Path, paths: dict) -> tuple[dict, dict]:
    """One model's two splits as extraction lists (``build_extractions``) plus their field-centred ``X`` lists."""
    layer = spec["layer"]
    assert isinstance(layer, int) and layer > 0, "layer must be a positive int"
    out, counts = {}, {}
    for name in ("train", "test"):
        run_id = spec[f"{name}_run_id"]
        assert er.run_rows_path(run_id, runs_root, REPO_ROOT, "line") == paths[name], f"{run_id}: judged another file than {paths[name]}"
        s = er.load_split(run_id, runs_root, layer, prm["max_docs"], "relation_detection", ("line_index", "value", "pair_id", "cell"))
        er.center_per_document(s["X"], s["doc_ids"])
        data = rr.load_line_data(run_id, runs_root, REPO_ROOT)
        exs, c = build_extractions(s, data, doc_items(run_id, runs_root, data), prm["corrupted_types"], prm["max_docs"] is None)
        out[name] = (exs, [s["X"][e["rows"]] for e in exs], s["X"].shape[1])
        counts.update({f"{name}_{k}": v for k, v in c.items()})
    assert not ({e["doc"] for e in out["train"][0]} & {e["doc"] for e in out["test"][0]}), "train/test documents overlap"
    assert out["train"][2] == out["test"][2]
    return out, counts


def run(cfg: dict, runs_root: Path) -> dict:
    """Every model's per-extraction subspaces, scored and compared (see the module docstring)."""
    prm, seed = cfg["params"], cfg["seed"]
    check_params(prm)
    out = runs_root / cfg["id"]
    art_dir = out / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = FIGURES_DIR / cfg["id"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = {"train": REPO_ROOT / prm["train_parents"], "test": REPO_ROOT / prm["test_parents"]}
    assert paths["train"] != paths["test"]
    labels = [s["label"] for s in prm["models"]]
    assert labels and len(set(labels)) == len(labels), labels
    metrics: dict[str, float] = {}
    for spec in prm["models"]:
        label = spec["label"]
        splits, counts = load_model(spec, prm, runs_root, paths)
        (ex_tr, x_tr, d), (ex_te, x_te, _) = splits["train"], splits["test"]
        means = None
        if prm["field_center"]:
            x_tr, means = field_centre(x_tr, [e["fields"] for e in ex_tr], None)
            x_te, _ = field_centre(x_te, [e["fields"] for e in ex_te], means)
        tr, te = prepare(ex_tr, x_tr, prm, seed, "train"), prepare(ex_te, x_te, prm, seed, "test")
        metrics.update({f"{label}_layer": spec["layer"], f"{label}_d": d, **{f"{label}_{k}": v for k, v in counts.items()}})
        metrics.update({f"{label}_{k}": v for k, v in evaluate(tr, te, d, prm, seed, art_dir, label).items()})
    text = json.dumps(metrics, indent=2) + "\n"
    (out / "metrics.json").write_text(text)
    (fig_dir / "metrics.json").write_text(text)
    return metrics


def main() -> None:
    """Run the config at ``sys.argv[1]`` (``$RUNS_ROOT`` from the environment); its snapshot is copied to the run dir."""
    cfg_path = Path(sys.argv[1])
    cfg = yaml.safe_load(cfg_path.read_text())
    runs_root = Path(os.environ["RUNS_ROOT"])
    out = runs_root / cfg["id"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, out / "config.snapshot.yaml")
    metrics = run(cfg, runs_root)
    print(f"{len(metrics)} metrics -> {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
