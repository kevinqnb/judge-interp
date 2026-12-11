"""Known-answer test of analysis/relation_set_kind_auroc.py::kind_report on a hand-built row set.

Rows (P(valid) in brackets): invalid a[.1] b[.2] c[.6]; visible d[.9] e[.5]; hidden f[.15] g[.3].
visible vs invalid: pairs (d,a)(d,b)(d,c)(e,a)(e,b)(e,c) -> d wins 3/3, e wins a,b loses c = 5/6 -> AUROC 5/6.
hidden vs invalid: f beats a (1), ties none, loses b,c; g beats a,b, loses c -> 3/6 = 0.5.
Accuracy at threshold 0.5 (strictly above): invalid called invalid a,b (c is called valid) = 2/3;
visible d valid, e (0.5, not above) invalid = 1/2; hidden both called invalid = 0/2.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("kind_auroc", Path(__file__).parent.parent / "analysis" / "relation_set_kind_auroc.py")
ka = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ka)

P = {"decision_threshold": 0.5, "ci_level": 0.9, "report": {"n_boot": 50}}
KIND = np.array(["invalid"] * 3 + ["visible"] * 2 + ["hidden"] * 2)
PROBS = np.array([.1, .2, .6, .9, .5, .15, .3])
Y = KIND != "invalid"
DOCS = np.array(["d1", "d2", "d3", "d1", "d2", "d3", "d1"])
# 30 documents, each holding a copy of the 7 rows: AUROC and accuracy are unchanged, and every document resample keeps both classes
KIND, PROBS, Y = np.tile(KIND, 30), np.tile(PROBS, 30), np.tile(Y, 30)
DOCS = np.repeat(np.arange(30), 7).astype(str)


def test_hand_worked():
    rep = ka.kind_report(Y, PROBS, KIND, DOCS, P, seed=0)
    assert rep["visible"]["auroc"] == pytest.approx(5 / 6) and rep["hidden"]["auroc"] == pytest.approx(0.5)
    assert rep["invalid"]["accuracy"] == pytest.approx(2 / 3) and rep["visible"]["accuracy"] == 0.5 and rep["hidden"]["accuracy"] == 0.0
    assert "auroc" not in rep["invalid"] and rep["visible"]["n"] == 60


def test_kind_that_mixes_labels_is_refused():
    y = Y.copy()
    y[0] = True   # an "invalid" row labelled valid
    with pytest.raises(AssertionError, match="mixes"):
        ka.kind_report(y, PROBS, KIND, DOCS, P, seed=0)
