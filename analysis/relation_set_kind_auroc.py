"""Per-row-kind AUROC of a finished ``relation_set_detection`` run: each valid kind against the invalid rows.

Read-only post-processing: it changes no metric of ``relation_set_detection.py``. It reads the run's saved test
predictions (``<run>/artifacts/*predictions.npz``: ``subset_id``, ``label_valid``, ``prob_valid*``), takes each row's
kind from the test subsets file (``relation_set_detection.load_subsets``), and for every method and every valid kind
in ``ROW_KINDS`` scores ``AUROC(kind rows (valid) vs all invalid rows)``, with accuracy per kind at
``decision_threshold`` and a percentile interval over ``report.n_boot`` document resamples (``ci_level``).
The overall AUROC and each kind's accuracy are recomputed and asserted equal to the run's ``metrics.json`` (where it has them).

Usage: ``RUNS_ROOT=... python analysis/relation_set_kind_auroc.py analysis/configs/relation_set_detection/<id>.yaml``;
writes ``<RUNS_ROOT>/<id>/kind_auroc.json`` and prints a table.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

_here = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("analysis_relation_set_detection", _here / "relation_set_detection.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)
er = rs.er

SKIP_FILES = ("calibration_predictions.npz",)   # pooled copy of the methods' predictions, not a method


def method_predictions(art_dir: Path) -> dict[str, dict]:
    """Every method's saved test predictions.

    Args:
        art_dir: ``<run>/artifacts``.

    Returns:
        ``{method: {"subset_id": ..., "label_valid": ..., "probs": ...}}``; the method is the file's prefix (before
        ``_test_predictions`` / ``_set_test_predictions``) plus the array's suffix (``prob_valid_<s>`` -> ``_<s>``).

    Raises:
        AssertionError: no predictions, or a duplicate method name.
    """
    out: dict[str, dict] = {}
    for f in sorted(art_dir.glob("*predictions.npz")):
        if f.name in SKIP_FILES:
            continue
        z = np.load(f, allow_pickle=False)
        prefix = f.name.removesuffix("_set_test_predictions.npz").removesuffix("_test_predictions.npz")
        assert prefix != f.name, f"unrecognised predictions file {f.name}"
        for k in z.files:
            if not k.startswith("prob_valid"):
                continue
            name = prefix + k.removeprefix("prob_valid")
            assert name not in out, f"duplicate method {name}"
            out[name] = {"subset_id": z["subset_id"], "label_valid": z["label_valid"].astype(bool), "probs": z[k].astype(np.float64)}
    assert out, f"no predictions under {art_dir}"
    return out


def kind_report(y: np.ndarray, probs: np.ndarray, kind: np.ndarray, docs: np.ndarray, p: dict, seed: int) -> dict:
    """Accuracy and kind-vs-invalid AUROC per valid kind.

    Args:
        y: True where the row is valid.
        probs: ``P(valid)`` per row.
        kind: each row's kind (``ROW_KINDS``).
        docs: each row's document.
        p: the config's ``params`` (``decision_threshold``, ``ci_level``, ``report.n_boot``).
        seed: seeds the bootstrap.

    Returns:
        Per kind present: ``n``, ``accuracy``, and for each valid kind ``auroc``, ``auroc_ci_lo``, ``auroc_ci_hi`` of its
        rows against every invalid row. ``invalid`` has ``n`` and ``accuracy`` only.

    Raises:
        AssertionError: a kind that mixes valid and invalid rows (the kinds are defined by the label), or no invalid row.
    """
    assert y.dtype == bool and probs.shape == y.shape == kind.shape == docs.shape
    inv = kind == "invalid"
    assert (~y[inv]).all() and y[~inv].all(), "a kind mixes valid and invalid rows"
    assert inv.any(), "no invalid rows"
    pred = probs > p["decision_threshold"]
    out: dict[str, dict] = {}
    for k in rs.ROW_KINDS:
        sel = kind == k
        if not sel.any():
            continue
        rec = {"n": int(sel.sum()), "accuracy": float((pred[sel] == y[sel]).mean())}
        if k != "invalid":
            use = sel | inv
            rec["auroc"] = float(roc_auc_score(y[use], probs[use]))
            rec["auroc_ci_lo"], rec["auroc_ci_hi"] = er.doc_bootstrap_auroc(y[use], probs[use], docs[use], p["report"]["n_boot"], p["ci_level"], seed)
        out[k] = rec
    return out


def run(cfg: dict, runs_root: Path) -> dict:
    """The per-kind report of every method of the finished run ``cfg["id"]``.

    Args:
        cfg: the analysis config (``id``, ``seed``, ``params``).
        runs_root: ``$RUNS_ROOT``.

    Returns:
        ``{method: kind_report}``, also written to ``<run>/kind_auroc.json``.

    Raises:
        AssertionError: a subset id missing from the test file, a label that disagrees with the file's, or an overall
            AUROC that differs from the run's ``metrics.json``.
    """
    p, seed = cfg["params"], cfg["seed"]
    run_dir = runs_root / cfg["id"]
    sub = rs.load_subsets(rs.REPO_ROOT / p["test_subsets"], rs.REPO_ROOT / p["test_parents"])
    metrics = json.loads((run_dir / "metrics.json").read_text())
    result: dict[str, dict] = {}
    ids_seen = None
    for name, m in method_predictions(run_dir / "artifacts").items():
        ids = m["subset_id"]
        assert len(set(ids.tolist())) == len(ids), f"{name}: duplicate subset ids"
        assert set(ids.tolist()) <= set(sub["index"]), f"{name}: subset ids not in the test file"
        pos = np.array([sub["index"][s] for s in ids.tolist()])
        assert np.array_equal(sub["y"][pos], m["label_valid"]), f"{name}: labels disagree with the test file"
        if ids_seen is None:
            ids_seen = set(ids.tolist())
        assert set(ids.tolist()) == ids_seen, f"{name}: scored a different row set than the other methods"
        rep = kind_report(m["label_valid"], m["probs"], sub["kind"][pos], sub["doc"][pos], p, seed)
        overall = float(roc_auc_score(m["label_valid"], m["probs"]))
        checked = []
        if f"{name}_test_auroc" in metrics:
            assert abs(metrics[f"{name}_test_auroc"] - overall) < 1e-9, f"{name}: overall AUROC {overall} != metrics.json"
            checked.append("auroc")
        for k, rec in rep.items():   # the run's own per-kind accuracy is a known answer for this script's rows and threshold
            if f"{name}_test_accuracy_{k}" in metrics:
                assert abs(metrics[f"{name}_test_accuracy_{k}"] - rec["accuracy"]) < 1e-9, f"{name}: {k} accuracy differs from metrics.json"
                checked.append(f"accuracy_{k}")
        if not checked:   # a diagnostic variant the run records no metrics for (e.g. deepsets_linear): not reported, since nothing verifies it
            print(f"not reported (no metrics.json entry to verify against): {name}", file=sys.stderr)
            continue
        result[name] = {"overall_auroc": overall, "checked_against_metrics_json": checked, "kinds": rep}
    (run_dir / "kind_auroc.json").write_text(json.dumps(result, indent=2))
    return result


def format_table(result: dict) -> str:
    """Methods as rows; per valid kind ``AUROC (accuracy)``, then the invalid kind's accuracy."""
    kinds = [k for k in rs.ROW_KINDS if any(k in r["kinds"] for r in result.values())]
    lines = ["method | overall AUROC | " + " | ".join(k + (" acc" if k == "invalid" else " AUROC (acc)") for k in kinds)]
    for name, r in result.items():
        cells = []
        for k in kinds:
            c = r["kinds"].get(k)
            cells.append("-" if c is None else f"{c['accuracy']:.3f}" if k == "invalid" else f"{c['auroc']:.3f} ({c['accuracy']:.3f})")
        lines.append(f"{name} | {r['overall_auroc']:.4f} | " + " | ".join(cells))
    return "\n".join(lines)


def main() -> None:
    """Report the run of the config at ``sys.argv[1]`` (``$RUNS_ROOT`` from the environment)."""
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    print(format_table(run(cfg, Path(os.environ["RUNS_ROOT"]))))


if __name__ == "__main__":
    main()
