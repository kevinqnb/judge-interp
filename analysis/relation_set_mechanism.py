"""What do the relation-set probes read? Three decompositions of a finished ``relation_set_detection`` run (``params.source_run_id``).

Rows: the run's evaluated test rows (its saved ``<label>_test_predictions.npz``) of the error types in ``params.error_types``. The saved
probabilities are re-scored in parts A and B; part C applies the run's cached probe weights (``<label>_probe.npz``) to the activations.

A. Field set. Per field set: AUROC of P(valid) between that field set's valid and invalid rows (the run balances every (error type,
   field set) cell, so both classes are there).
B. Which member is corrupted. Invalid rows are grouped by size and by the RANKS (positions among the members, in shown order) of their
   corrupted members, e.g. ``size2:r0`` = the first of two members is corrupted, ``size2:r1`` = the second, ``size2:r0r1`` = both.
   Per group: the AUROC of P(valid) between the valid rows and the group's invalid rows, computed WITHIN each field set (that field
   set's valid rows vs the group's rows in it) and averaged weighted by the group's rows there, so the field-set mix of the group does
   not matter. A field set with fewer than ``min_rows_per_class`` of either class is skipped; ``n_used`` / ``n`` report the coverage.
C. Per-member contributions (``params.per_member: true``). The probe is a logistic regression on the SUM of its members' activations, so
   its logit is ``b + sum_j w.x_j``: each member (an entity in the parent's prompt; its activation does not depend on the subset) has a
   fixed contribution ``c = w.x``. The cached ``w, b`` must reproduce the saved probabilities (``params.reproduce_tol``). Then:
   - entity level: AUROC of c between clean and corrupted entities (pooled over fields, and the mean of the within-field AUROCs);
   - rows: AUROC valid vs invalid from the sum (= the probe), from the first / second member's c alone (size 2), from the lowest and
     the highest c among the members: if the lowest alone matches the sum, the probe is a per-entity corruption detector;
   - roles (invalid size-2 rows with one corrupted member): mean c of the corrupted member, of its clean partner, and of members of
     valid size-2 rows;
   - contamination: among clean entities of corrupted prompts, c of those with a corrupted entity EARLIER in the same prompt vs those
     with none (within-field mean difference, and within-field AUROC): a shift means the clean entity's representation carries
     information about the corrupted one before it.

Beyond pairs (``params.sizes``): B also groups invalid rows coarsely, so that size-3 and size-4 groups reach the coverage threshold: by the
number of corrupted members (``size3:n2``), by whether the first (``first_corrupted`` / ``first_clean``) and the last member is
corrupted. C repeats the row AUROCs (sum, lowest, highest member, each rank's member alone) and the roles per size, and reports the mean
sum of contributions of invalid rows by number of corrupted members (does the evidence add up?).

Usage: ``uv run --python 3.12 --extra analysis python analysis/relation_set_mechanism.py analysis/configs/relation_set_mechanism/<id>.yaml``
Outputs: ``$RUNS_ROOT/<id>/metrics.json`` (flat) and ``artifacts/tables.json`` (nested: the field-set and group tables).
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

_here = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("analysis_relation_set_detection", _here / "relation_set_detection.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)
rr, er = rs.rr, rs.er
REPO_ROOT = rr.REPO_ROOT


# ---------------------------------------------------------------------------- pure helpers
def auroc_or_none(y: np.ndarray, s: np.ndarray) -> float | None:
    """AUROC of score ``s`` for the True class of ``y``; None if ``y`` has one class."""
    assert y.shape == s.shape and y.dtype == bool
    return float(roc_auc_score(y, s)) if y.any() and (~y).any() else None


def corrupted_ranks(members: list[str], invalid_fields: list[str]) -> tuple[int, ...]:
    """Positions (among the members, in shown order) of the corrupted members.

    Raises:
        AssertionError: a corrupted field that is not a member.
    """
    assert set(invalid_fields) <= set(members), (members, invalid_fields)
    return tuple(i for i, f in enumerate(members) if f in invalid_fields)


def group_name(size: int, ranks: tuple[int, ...]) -> str:
    """``size2:r0`` etc."""
    return f"size{size}:" + "".join(f"r{i}" for i in ranks)


def within_cell_auroc(y: np.ndarray, p: np.ndarray, cells: np.ndarray, group: np.ndarray, min_rows: int) -> tuple[float | None, int, int]:
    """AUROC of ``p`` between the valid rows and the ``group`` invalid rows, within each cell, averaged weighted by the group's rows.

    Args:
        y: True where valid.
        p: score per row.
        cells: each row's cell (field set).
        group: True for the invalid rows of the group (must all be ``~y``).
        min_rows: a cell is used only if it has at least this many valid rows and this many group rows.

    Returns:
        ``(auroc, or None if no cell qualifies; the group's rows in the cells used; the group's rows)``.
    """
    assert y.shape == p.shape == cells.shape == group.shape and not (group & y).any()
    num = den = 0.0
    for c in sorted(set(cells[group].tolist())):
        in_c = cells == c
        v, g = in_c & y, in_c & group
        if v.sum() < min_rows or g.sum() < min_rows:
            continue
        sel = v | g
        num += g.sum() * roc_auc_score(y[sel], p[sel])
        den += g.sum()
    return (float(num / den) if den else None), int(den), int(group.sum())


def field_averaged_auroc(label: np.ndarray, s: np.ndarray, field: np.ndarray, min_rows: int) -> tuple[float | None, int]:
    """Mean over fields of the within-field AUROC (``label`` True = positive); fields with fewer than ``min_rows`` of a class are skipped.

    Returns:
        ``(mean or None, number of fields used)``.
    """
    aucs = []
    for f in sorted(set(field.tolist())):
        m = field == f
        if (label[m].sum() >= min_rows) and ((~label[m]).sum() >= min_rows):
            aucs.append(roc_auc_score(label[m], s[m]))
    return (float(np.mean(aucs)) if aucs else None), len(aucs)


def field_averaged_diff(flag: np.ndarray, s: np.ndarray, field: np.ndarray, min_rows: int) -> tuple[float | None, int]:
    """Mean over fields of mean(s | flag) - mean(s | ~flag); fields with fewer than ``min_rows`` of either skipped."""
    d = []
    for f in sorted(set(field.tolist())):
        m = field == f
        if flag[m].sum() >= min_rows and (~flag[m]).sum() >= min_rows:
            d.append(s[m & flag].mean() - s[m & ~flag].mean())
    return (float(np.mean(d)) if d else None), len(d)


def preceded_by_corrupted(groups: list[dict], corrupted: np.ndarray) -> dict[int, bool]:
    """For every span of the given prompts: is a corrupted span EARLIER in the same prompt?

    Args:
        groups: prompts (``relation_detection.group_rows``): ``rows`` = span indices in shown order.
        corrupted: per span, True if corrupted.

    Returns:
        ``{span index: bool}``.
    """
    out = {}
    for g in groups:
        seen = False
        for i in g["rows"]:
            out[i] = seen
            seen = seen or bool(corrupted[i])
    return out


# ---------------------------------------------------------------------------- parts A and B
def parts_ab(label: str, sub: dict, pos: np.ndarray, probs: np.ndarray, p: dict, tables: dict) -> dict:
    """Field-set and corrupted-rank tables of one method (see the module docstring); returns its flat metrics."""
    y, fields = sub["y"][pos], sub["fields"][pos]
    ranks = np.array(["" if sub["y"][i] else group_name(int(sub["size"][i]), corrupted_ranks(sub["members"][i], sub["rows"][i]["invalid_fields"]))
                      for i in pos])
    # partitions of the invalid rows into groups: by corrupted ranks (fine) and coarser ones; "" = valid row
    cr = [corrupted_ranks(sub["members"][i], sub["rows"][i]["invalid_fields"]) if not sub["y"][i] else () for i in pos]
    sz = [int(sub["size"][i]) for i in pos]
    partitions = {"ranks": ranks,
                  "ncorr": np.array(["" if sub["y"][i] else f"size{z}:n{len(c)}" for i, c, z in zip(pos, cr, sz)]),
                  "first": np.array(["" if sub["y"][i] else f"size{z}:" + ("first_corrupted" if 0 in c else "first_clean") for i, c, z in zip(pos, cr, sz)]),
                  "last": np.array(["" if sub["y"][i] else f"size{z}:" + ("last_corrupted" if z - 1 in c else "last_clean") for i, c, z in zip(pos, cr, sz)])}
    out: dict[str, float | None] = {}
    for et in p["error_types"]:
        e = sub["error_type"][pos] == et
        assert e.any(), et
        tables[f"{label}/{et}/field_set"] = {
            fs: {"n": int((e & (fields == fs)).sum()), "n_valid": int((e & (fields == fs) & y).sum()),
                 "auroc": auroc_or_none(y[e & (fields == fs)], probs[e & (fields == fs)])}
            for fs in sorted(set(fields[e].tolist()))}
        for pname, part in partitions.items():
            groups = {}
            for g in sorted(set(part[e & ~y].tolist())):
                a, n_used, n = within_cell_auroc(y[e], probs[e], fields[e], (part == g)[e], p["min_rows_per_class"])
                groups[g] = {"auroc": a, "n_used": n_used, "n": n}
                out[f"{label}_{et}_auroc_{g}"], out[f"{label}_{et}_n_{g}"] = a, n
            tables[f"{label}/{et}/corrupted_{pname}"] = groups
            assert sum(v["n"] for v in groups.values()) == int((e & ~y).sum()), f"an invalid row is in no {pname} group"
    return out


# ---------------------------------------------------------------------------- part C
def part_c(label: str, spec: dict, w: dict, p: dict, runs_root: Path, sub: dict, pred: dict) -> dict:
    """Per-member contributions of one model's cached probe (see the module docstring); returns its flat metrics."""
    assert int(w["layer"]) == spec["layer"], (label, int(w["layer"]), spec["layer"])
    te = er.load_split(spec["test_run_id"], runs_root, spec["layer"], p["max_docs"], "relation_detection", ("line_index", "value", "pair_id", "cell"))
    er.center_per_document(te["X"], te["doc_ids"])
    idx_te, rows_te = rs.lm_member_spans(sub, te, rr.load_line_data(spec["test_run_id"], runs_root, REPO_ROOT), require_all=False)
    rows_by_id = dict(zip(sub["subset_id"][idx_te].tolist(), rows_te))
    ids = pred["subset_id"].astype(str)
    have = np.array([s in rows_by_id for s in ids])
    assert have.all() or p["max_docs"] is not None, f"{label}: {int((~have).sum())} evaluated rows are not in the model's run"
    assert have.any(), label
    ids, saved = ids[have], pred["prob_valid"][have].astype(np.float64)
    pos = np.array([sub["index"][s] for s in ids])
    members = [rows_by_id[s] for s in ids]
    coef, b = w["coef"].astype(np.float64), float(w["intercept"])
    assert coef.shape == (te["X"].shape[1],), (coef.shape, te["X"].shape)
    c_span = te["X"].astype(np.float64) @ coef   # every span's contribution
    logit = np.array([c_span[m].sum() for m in members]) + b
    probs = 1.0 / (1.0 + np.exp(-logit))
    dev = float(np.abs(probs - saved).max())
    assert dev <= p["reproduce_tol"], f"{label}: the cached probe differs from the saved predictions by {dev:.3g} > {p['reproduce_tol']}"
    out = {f"{label}_cached_probe_max_abs_dev": dev}
    y, size, docs = sub["y"][pos], sub["size"][pos], sub["doc"][pos]
    corrupted = ~te["label_valid"]
    field = np.asarray(te["field"]).astype(str)
    prec = preceded_by_corrupted([g for g in rr.group_rows(te) if not g["valid"]], corrupted)
    for et in p["error_types"]:
        e = np.flatnonzero(sub["error_type"][pos] == et)
        assert len(e), et
        k = f"{label}_{et}"
        mem_e, ye, se = [members[i] for i in e], y[e], size[e]
        used = np.unique(np.concatenate(mem_e))
        out[f"{k}_entity_n"], out[f"{k}_entity_n_corrupted"] = int(len(used)), int(corrupted[used].sum())
        out[f"{k}_entity_auroc"] = auroc_or_none(~corrupted[used], c_span[used])
        out[f"{k}_entity_auroc_field_avg"], out[f"{k}_entity_n_fields"] = field_averaged_auroc(~corrupted[used], c_span[used], field[used], p["min_rows_per_class"])
        scores = {"sum": np.array([c_span[m].sum() for m in mem_e]), "min": np.array([c_span[m].min() for m in mem_e]),
                  "max": np.array([c_span[m].max() for m in mem_e])}
        assert np.allclose(scores["sum"] + b, logit[e], atol=1e-9)
        two = np.flatnonzero(se == 2)
        for s_name, s in scores.items():
            out[f"{k}_auroc_{s_name}"] = auroc_or_none(ye, s)
            out[f"{k}_auroc_{s_name}_size2"] = auroc_or_none(ye[two], s[two])
        out[f"{k}_auroc_sum_ci"] = list(er.doc_bootstrap_auroc(ye, scores["sum"], docs[e], p["auroc_n_boot"], p["ci_level"], 0))
        out[f"{k}_auroc_min_ci"] = list(er.doc_bootstrap_auroc(ye, scores["min"], docs[e], p["auroc_n_boot"], p["ci_level"], 0))
        for j, nm in ((0, "first"), (1, "second")):
            out[f"{k}_auroc_{nm}_member_size2"] = auroc_or_none(ye[two], np.array([c_span[mem_e[i][j]] for i in two]))
        one = [i for i in two if not ye[i] and int(corrupted[mem_e[i]].sum()) == 1]
        assert one, f"{k}: no invalid size-2 row with one corrupted member"
        out[f"{k}_n_invalid_one_corrupted_size2"] = len(one)
        out[f"{k}_mean_c_corrupted_member"] = float(np.mean([c_span[s] for i in one for s in mem_e[i] if corrupted[s]]))
        out[f"{k}_mean_c_clean_partner"] = float(np.mean([c_span[s] for i in one for s in mem_e[i] if not corrupted[s]]))
        out[f"{k}_mean_c_member_of_valid_size2"] = float(np.mean([c_span[s] for i in two if ye[i] for s in mem_e[i]]))
        for z in p["sizes"]:
            iz = np.flatnonzero(se == z)
            assert len(iz), f"{k}: no row of size {z}"
            kz = f"{k}_size{z}"
            yz = ye[iz]
            out[f"{kz}_n"], out[f"{kz}_n_valid"] = int(len(iz)), int(yz.sum())
            for s_name, sc in scores.items():
                out[f"{kz}_auroc_{s_name}"] = auroc_or_none(yz, sc[iz])
            for s_name in ("sum", "min"):
                out[f"{kz}_auroc_{s_name}_ci"] = list(er.doc_bootstrap_auroc(yz, scores[s_name][iz], docs[e][iz], p["auroc_n_boot"], p["ci_level"], 0))
            for j in range(z):
                out[f"{kz}_auroc_rank{j}_member"] = auroc_or_none(yz, np.array([c_span[mem_e[i][j]] for i in iz]))
            valid_c = [c_span[s] for i in iz if ye[i] for s in mem_e[i]]
            out[f"{kz}_mean_c_member_of_valid"] = float(np.mean(valid_c))
            inv = [i for i in iz if not ye[i]]
            for nc in range(1, z + 1):   # additivity: mean sum of contributions of invalid rows with nc corrupted members
                rows_nc = [i for i in inv if int(corrupted[mem_e[i]].sum()) == nc]
                out[f"{kz}_n_invalid_ncorr{nc}"] = len(rows_nc)
                if rows_nc:
                    out[f"{kz}_mean_sum_c_ncorr{nc}"] = float(np.mean([scores["sum"][i] for i in rows_nc]))
                    out[f"{kz}_mean_c_corrupted_ncorr{nc}"] = float(np.mean([c_span[s] for i in rows_nc for s in mem_e[i] if corrupted[s]]))
                    if nc < z:
                        out[f"{kz}_mean_c_clean_in_invalid_ncorr{nc}"] = float(np.mean([c_span[s] for i in rows_nc for s in mem_e[i] if not corrupted[s]]))
        clean_bad = np.array([s for s in used if not corrupted[s] and s in prec])
        flag = np.array([prec[s] for s in clean_bad])
        out[f"{k}_contam_n_clean"], out[f"{k}_contam_n_preceded"] = int(len(clean_bad)), int(flag.sum())
        out[f"{k}_contam_mean_c_diff_field_avg"], out[f"{k}_contam_n_fields"] = field_averaged_diff(flag, c_span[clean_bad], field[clean_bad], p["min_rows_per_class"])
        out[f"{k}_contam_auroc_field_avg"], _ = field_averaged_auroc(~flag, c_span[clean_bad], field[clean_bad], p["min_rows_per_class"])
    return out


# ---------------------------------------------------------------------------- run
def run(cfg: dict, runs_root: Path) -> dict:
    """Parts A and B for every method; part C if ``params.per_member``. Writes ``metrics.json`` and ``artifacts/tables.json``.

    Raises:
        AssertionError: a saved prediction that disagrees with the subsets file, cached weights that do not reproduce the saved
            predictions, or a check in the helpers.
    """
    p = cfg["params"]
    out_dir = runs_root / cfg["id"]
    (out_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    src_dir = runs_root / p["source_run_id"]
    src = yaml.safe_load((src_dir / "config.snapshot.yaml").read_text())
    assert src["params"]["selection"] in (rs.CORRUPTED_PARENTS, rs.INTRA_DOCUMENT), src["params"]["selection"]
    sub = rs.load_subsets(REPO_ROOT / src["params"]["test_subsets"], REPO_ROOT / src["params"]["test_parents"])
    specs = {m["label"]: m for m in src["params"]["models"]}
    metrics: dict = {}
    tables: dict = {}
    for label in p["methods"]:
        pred = dict(np.load(src_dir / "artifacts" / f"{label}_test_predictions.npz"))
        pos = np.array([sub["index"][s] for s in pred["subset_id"].astype(str)])
        assert np.array_equal(pred["label_valid"], sub["y"][pos]), f"{label}: saved labels differ from the subsets file"
        metrics.update(parts_ab(label, sub, pos, pred["prob_valid"].astype(np.float64), p, tables))
        if p["per_member"]:
            assert label in specs, f"{label} is not a probe of the source run"
            metrics.update(part_c(label, specs[label], dict(np.load(src_dir / "artifacts" / f"{label}_probe.npz")), p, runs_root, sub, pred))
    (out_dir / "artifacts" / "tables.json").write_text(json.dumps(tables, indent=1) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print(json.dumps(metrics, indent=1))
    return metrics


def main() -> None:
    cfg_path = Path(sys.argv[1])
    cfg = yaml.safe_load(cfg_path.read_text())
    runs_root = Path(os.environ["RUNS_ROOT"])
    (runs_root / cfg["id"]).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, runs_root / cfg["id"] / "config.snapshot.yaml")
    run(cfg, runs_root)


if __name__ == "__main__":
    main()
