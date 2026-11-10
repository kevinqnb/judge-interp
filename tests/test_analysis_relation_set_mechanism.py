"""Unit tests for analysis/relation_set_mechanism.py helpers on hand-built inputs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analysis_relation_set_mechanism", ROOT / "analysis" / "relation_set_mechanism.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


def test_corrupted_ranks_and_group_name():
    members = ["channel", "program_desc", "sub_amount"]
    assert ms.corrupted_ranks(members, ["sub_amount"]) == (2,)
    assert ms.group_name(3, ms.corrupted_ranks(members, ["program_desc", "sub_amount"])) == "size3:r1r2"
    with pytest.raises(AssertionError):
        ms.corrupted_ranks(members, ["program_end_date"])


def test_within_cell_auroc_hand_worked():
    # cell A: valid scores .9 .8, group (invalid) .1 .2 -> AUROC 1 (2 group rows). Cell B: valid .4 .6, group .5 .5 -> AUROC .5 (2 rows).
    # Cell C has one group row only: skipped at min_rows=2. Weighted mean over A, B: (2*1 + 2*.5) / 4 = .75; used 4 of 5 group rows.
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0], dtype=bool)
    p = np.array([.9, .8, .1, .2, .4, .6, .5, .5, .7, .7, .3])
    cells = np.array(list("AAAABBBBCCC"))
    a, used, n = ms.within_cell_auroc(y, p, cells, ~y, 2)
    assert (a, used, n) == (pytest.approx(0.75), 4, 5)
    assert ms.within_cell_auroc(y, p, cells, ~y, 9) == (None, 0, 5)
    with pytest.raises(AssertionError):
        ms.within_cell_auroc(y, p, cells, y, 2)   # the group must be invalid rows only


def test_field_averaged_helpers():
    label = np.array([1, 1, 0, 0, 1, 0, 1, 0], dtype=bool)
    s = np.array([.9, .8, .1, .2, .3, .7, .0, .0])
    field = np.array(list("aaaabbcc"))
    # a: AUROC 1; b has one row per class < min_rows=2: skipped; c: skipped
    assert ms.field_averaged_auroc(label, s, field, 2) == (1.0, 1)
    flag = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
    d, n = ms.field_averaged_diff(flag, s, field, 2)   # a: (.9+.1)/2 - (.8+.2)/2 = 0; others skipped
    assert (d, n) == (pytest.approx(0.0), 1)


def test_preceded_by_corrupted():
    groups = [{"rows": [0, 1, 2, 3]}, {"rows": [4, 5]}]
    corrupted = np.array([0, 1, 0, 0, 0, 0], dtype=bool)
    assert ms.preceded_by_corrupted(groups, corrupted) == {0: False, 1: False, 2: True, 3: True, 4: False, 5: False}
