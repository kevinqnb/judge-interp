"""Unit tests for analysis/relation_first_entity.first_ok_labels on a hand-built document.

Items: li0 = {ch 7, desc Movie, sd 01/05/20, ed 01/10/20, amt $100}, li1 = {8, null, 01/11/20, 01/20/20, $250}, li2 = {8, News, 01/21/20, 01/31/20, $400}.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analysis_relation_first_entity", ROOT / "analysis" / "relation_first_entity.py")
fe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe)
sys.path.insert(0, str(ROOT / "data" / "vrdu"))
from vrdu_common import field_kinds, item_keys, make_eq  # noqa: E402

CH, DESC, SD, ED, AMT = fe.rr.LINE_FIELDS
EQ = make_eq(field_kinds({"name": [], "date": [SD, ED], "amount": [AMT]}), 50)
ITEMS = [{CH: "7", DESC: "Movie", SD: "01/05/20", ED: "01/10/20", AMT: "$100.00"},
         {CH: "8", DESC: None, SD: "01/11/20", ED: "01/20/20", AMT: "$250.00"},
         {CH: "8", DESC: "News", SD: "01/21/20", ED: "01/31/20", AMT: "$400.00"}]
KEYS = {"d": item_keys(ITEMS, fe.rr.LINE_FIELDS, EQ)}


def labels(rows):
    members = [[f for f in fe.rr.LINE_FIELDS if r.get(f) is not None] for r in rows]
    return fe.first_ok_labels(members, rows, ["d"] * len(rows), KEYS, EQ).tolist()


def test_first_ok():
    rows = [
        {CH: "7", DESC: "Movie", ED: "01/10/20"},        # all of li0: ok
        {CH: "7", ED: "01/20/20"},                       # size 2, 7 and li1's end date: not one item -> 0
        {CH: "8", SD: "01/11/20", AMT: "$400.00"},       # 8 pairs with li1's start and li2's amount; the set is no item -> 1 (first_ok, invalid)
        {CH: "8", SD: "01/11/20", AMT: "$100.00"},       # 8 with li0's amount: no item has both -> 0
        {DESC: "News", SD: "01/21/20", AMT: "$100.00"},  # first is the description: News with li2's start ok, News with li0's amount no -> 0
    ]
    assert labels(rows) == [True, False, True, False, False]
