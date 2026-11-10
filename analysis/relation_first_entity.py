"""Is the relation-set probe just checking that the first shown entity goes with each of the others?

Re-scores the saved test predictions of a ``relation_set_detection`` run (``params.source_run_id``; the probes are NOT refit) on a
new label, for one error type (``params.error_type``):

  first_ok = 1 iff, for every other member f of the subset, the first member's value and f's value are one line item's in the
             document's ground truth (pairwise, ``relation_detection.is_item_pair`` on the two values); 0 otherwise.

``params.first_entity`` picks "first": ``subset`` = the first member of the subset in shown order, or ``parent`` = the first field of the
PARENT's prompt (its shown value, corrupted or not), even if the subset does not contain it (then every member is checked against it;
if it is a member, it is skipped). Below, "first" is the subset mode: the first member of the subset in shown order (the parent's prompt shows its fields in the standard order, and a subset keeps
that order, asserted by ``relation_set_detection.load_subsets``). Every valid row is first_ok = 1 (its values are one item's, so every
pair is), asserted. A size-2 row has first_ok == valid (its one pair is the whole subset), asserted. So the label differs from ``valid``
only for invalid rows of size >= 3 whose first member goes with every other one although the set as a whole is not one item's.

Per probe: AUROC of P(valid) against ``valid`` and against ``first_ok`` (document-bootstrap interval), the same per subset size, the
mean P(valid) and pairwise AUROCs of the three groups (valid; invalid but first_ok; invalid and not first_ok), and a control that
permutes ``first_ok`` (AUROC ~ 0.5, asserted within ``params.shuffle_auroc_tolerance``).

Usage: ``uv run --python 3.12 --extra analysis python analysis/relation_first_entity.py analysis/configs/relation_first_entity/<id>.yaml``
Outputs: ``$RUNS_ROOT/<id>/metrics.json`` and ``artifacts/first_ok.npz``.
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


def first_ok_labels(members: list[list[str]], rows: list[dict], docs: list[str], item_keys: dict, eq,
                    firsts: list[tuple[str, str]] | None = None) -> np.ndarray:
    """The ``first_ok`` label of each row (see the module docstring).

    Args:
        members: each row's member fields, in shown order (at least 2).
        rows: each row's record (the member fields hold the shown values).
        docs: each row's document id.
        item_keys: ``{document: item keys}`` (``relation_detection.load_line_data()["item_keys"]``).
        eq: the label rule's equivalence function.
        firsts: each row's (field, shown value) of the first entity; None = the row's first member and its value.

    Returns:
        Bool array, one per row.
    """
    out = np.zeros(len(rows), dtype=bool)
    for i, (mem, r, d) in enumerate(zip(members, rows, docs)):
        assert len(mem) >= 2, mem
        first, first_value = firsts[i] if firsts is not None else (mem[0], r[mem[0]])
        others = [f for f in mem if f != first]
        assert others and first_value is not None, (mem, first)
        out[i] = all(rr.is_item_pair({first: first_value, f: r[f]}, item_keys[d], eq) for f in others)
    return out


def auroc(y: np.ndarray, p: np.ndarray) -> float | None:
    """AUROC, or None if ``y`` has one class."""
    return float(roc_auc_score(y, p)) if y.any() and (~y).any() else None


def group_report(y: np.ndarray, first_ok: np.ndarray, p: np.ndarray) -> dict:
    """Counts, mean P(valid) and pairwise AUROCs of: valid; invalid and first_ok; invalid and not first_ok."""
    groups = {"valid": y, "invalid_first_ok": ~y & first_ok, "invalid_not_first_ok": ~y & ~first_ok}
    out = {f"n_{g}": int(m.sum()) for g, m in groups.items()}
    out.update({f"mean_p_valid_{g}": float(p[m].mean()) for g, m in groups.items() if m.any()})
    for a, b in (("valid", "invalid_not_first_ok"), ("valid", "invalid_first_ok"), ("invalid_first_ok", "invalid_not_first_ok")):
        keep = groups[a] | groups[b]
        if groups[a].any() and groups[b].any():
            out[f"auroc_{a}_vs_{b}"] = float(roc_auc_score(groups[a][keep], p[keep]))
    return out


def run(cfg: dict, runs_root: Path) -> dict:
    """Score every probe's saved predictions on ``first_ok``; see the module docstring.

    Raises:
        AssertionError: a saved prediction that disagrees with the subsets file, a failed known-answer check or control.
    """
    p, seed = cfg["params"], cfg["seed"]
    out = runs_root / cfg["id"]
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    sub = rs.load_subsets(REPO_ROOT / p["test_subsets"], REPO_ROOT / p["test_parents"])
    data = rr.load_line_data(p["line_data_run_id"], runs_root, REPO_ROOT)
    assert p["first_entity"] in ("subset", "parent"), p["first_entity"]
    parents = {r["sample_id"]: r for r in json.loads((REPO_ROOT / p["test_parents"]).read_text(encoding="utf-8"))}
    metrics: dict[str, float] = {}
    first_ok_by_id: dict[str, bool] = {}
    for label in p["methods"]:
        pred = np.load(runs_root / p["source_run_id"] / "artifacts" / f"{label}_test_predictions.npz")
        ids = pred["subset_id"].astype(str)
        pos = np.array([sub["index"][s] for s in ids])
        assert np.array_equal(pred["label_valid"], sub["y"][pos]), f"{label}: saved labels differ from the subsets file"
        keep = sub["error_type"][pos] == p["error_type"]
        assert keep.any(), p["error_type"]
        pos, probs = pos[keep], pred["prob_valid"][keep].astype(np.float64)
        y, docs, size = sub["y"][pos], sub["doc"][pos], sub["size"][pos]
        mem, rws = [sub["members"][i] for i in pos], [sub["rows"][i] for i in pos]
        first_ok = first_ok_labels(mem, rws, docs.tolist(), data["item_keys"], data["eq"])   # subset mode
        if p["first_entity"] == "subset":
            assert first_ok[y].all(), "a valid row whose first member does not go with every other member"
            assert np.array_equal(first_ok[size == 2], y[size == 2]), "a size-2 row with first_ok != valid"
        else:
            par = [parents[sub["rows"][i]["parent_id"]] for i in pos]
            firsts = [(q["fields"][0], q[q["fields"][0]]) for q in par]
            assert all(q["fields"] == [f for f in rr.LINE_FIELDS if f in q["fields"]] for q in par), "a parent not in the standard field order"
            has_first = np.array([f in m for (f, _), m in zip(firsts, mem)])
            # rows that contain the parent's first field: the same label as the subset mode, so every valid one is 1
            parent_ok = first_ok_labels(mem, rws, docs.tolist(), data["item_keys"], data["eq"], firsts)
            assert np.array_equal(parent_ok[has_first], first_ok[has_first]), "parent mode differs from subset mode on rows containing the first field"
            assert parent_ok[y & has_first].all()
            metrics[f"{label}_n_rows_without_parent_first_field"] = int((~has_first).sum())
            first_ok = parent_ok
        assert (first_ok & ~y).any(), "no invalid row is first_ok: the new label equals valid"
        for s, f in zip(ids[keep].tolist(), first_ok.tolist()):
            assert first_ok_by_id.setdefault(s, f) == f
        m = {"n_rows": int(len(pos)), "n_differs_from_valid": int((first_ok != y).sum()), "first_ok_rate": float(first_ok.mean()),
             "valid_rate": float(y.mean())}
        for name, lab in (("valid", y), ("first_ok", first_ok)):
            m[f"auroc_{name}"] = auroc(lab, probs)
            m[f"auroc_{name}_ci"] = list(er.doc_bootstrap_auroc(lab, probs, docs, p["auroc_n_boot"], p["ci_level"], seed))
            for s in sorted(set(size.tolist())):
                m[f"auroc_{name}_size{s}"] = auroc(lab[size == s], probs[size == s])
                m[f"n_size{s}"] = int((size == s).sum())
        m.update(group_report(y, first_ok, probs))
        big = size >= 3   # a size-2 row can't be invalid_first_ok, so the groups are only comparable at size >= 3
        m.update({f"size3plus_{k}": v for k, v in group_report(y[big], first_ok[big], probs[big]).items()})
        rng = np.random.default_rng(seed)
        shuf = np.mean([roc_auc_score(rng.permutation(first_ok), probs) for _ in range(p["n_shuffles"])])
        assert abs(shuf - 0.5) <= p["shuffle_auroc_tolerance"], f"{label}: AUROC against permuted first_ok {shuf:.4f} is not ~0.5"
        m["control_permuted_first_ok_auroc"] = float(shuf)
        metrics.update({f"{label}_{k}": v for k, v in m.items()})
    ids = sorted(first_ok_by_id)
    np.savez_compressed(out / "artifacts" / "first_ok.npz", subset_id=np.array(ids), first_ok=np.array([first_ok_by_id[s] for s in ids]))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


REPO_ROOT = rr.REPO_ROOT


def main() -> None:
    cfg_path = Path(sys.argv[1])
    cfg = yaml.safe_load(cfg_path.read_text())
    runs_root = Path(os.environ["RUNS_ROOT"])
    (runs_root / cfg["id"]).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, runs_root / cfg["id"] / "config.snapshot.yaml")
    run(cfg, runs_root)


if __name__ == "__main__":
    main()
