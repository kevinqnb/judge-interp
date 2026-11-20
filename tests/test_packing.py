"""Packing several samples of a document into one multi-question record (``judge_interp.packing``) and the ``values_in_question``
layout of the conditional task in Clef and Jev (model-free; hand-built fixtures, expected output stated by inspection)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dataset_specs import LINE
from judge_interp import clef, jev, packing
from judge_interp.prompts import load_context

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = REPO_ROOT / "tests" / "fixtures" / "clef_samples_mini" / "conditional.json"
DATA_ROOT = "tests/fixtures/relation_detection_mini"


def _u(doc, sid, pair, state="S"):
    return {"doc_id": doc, "context_doc": doc, "sample_id": sid, "pair_id": pair,
            "record": {"id": sid, "state": f"{state}-{doc}", "questions": {"q": f"question {sid}"}}}


# ------------------------------------------------------------------ pack_units / unpack
def test_pack_first_fit_with_a_cap_and_distinct_pair_ids():
    # doc A: s1..s5 with pair ids p1 p1 p2 p2 p3, cap 2, one sample per pair id per record. First fit, in input order:
    # s1 -> r0; s2 (p1 again) -> r1; s3 -> r0 (full); s4 (p2; r0 full, r1 has no p2) -> r1 (full); s5 -> r2.  doc B is never mixed in.
    units = [_u("A", "s1", "p1"), _u("A", "s2", "p1"), _u("B", "b1", "q1"), _u("A", "s3", "p2"), _u("A", "s4", "p2"), _u("A", "s5", "p3"),
             _u("B", "b2", "q1")]
    packed = packing.pack_units(units, 2, "pair_id", None)
    got = [([m["sample_id"] for m in p["members"]], p["member_index"], p["record"]["id"]) for p in packed]
    assert got == [(["s1", "s3"], [0, 3], "A|pack0"), (["s2", "s4"], [1, 4], "A|pack1"), (["s5"], [5], "A|pack2"),
                   (["b1"], [2], "B|pack0"), (["b2"], [6], "B|pack1")]
    assert [list(p["record"]["questions"]) for p in packed][0] == ["q0", "q1"]   # neutral keys, never the sample id
    assert packed[0]["record"]["questions"] == {"q0": "question s1", "q1": "question s3"} and packed[0]["record"]["state"] == "S-A"


def test_pack_without_a_distinct_key_fills_to_the_cap():
    units = [_u("A", f"s{i}", "p") for i in range(5)]
    assert [len(p["members"]) for p in packing.pack_units(units, 2, None, None)] == [2, 2, 1]
    assert [len(p["members"]) for p in packing.pack_units(units, 10, None, None)] == [5]
    assert [len(p["members"]) for p in packing.pack_units(units, 10, "pair_id", None)] == [1] * 5   # all one pair id: nothing may share


def test_pack_refuses_units_that_do_not_share_a_state_or_have_other_questions():
    a, b = _u("A", "s1", "p1"), _u("A", "s2", "p2")
    b["record"]["state"] = "something else"
    with pytest.raises(AssertionError, match="share one state"):
        packing.pack_units([a, b], 2, None, None)
    with pytest.raises(AssertionError, match="single question"):
        packing.pack_units([{**a, "record": {**a["record"], "questions": {"x": 1}}}], 1, None, None)
    for bad in (0, -1, True, 2.0):
        with pytest.raises(AssertionError):
            packing.pack_units([a], bad, None, None)


def test_unpack_restores_input_order_and_each_samples_own_score():
    units = [_u("A", "s1", "p1"), _u("A", "s2", "p1"), _u("A", "s3", "p2")]
    packed = packing.pack_units(units, 2, "pair_id", None)   # r0 = [s1, s3], r1 = [s2]
    results = [{"p_true": np.array([0.1, 0.3]), "logits": np.array([[1., 2.], [3., 4.]], dtype=np.float32), "n_tokens": 50},
               {"p_true": np.array([0.2]), "logits": np.array([[5., 6.]], dtype=np.float32), "n_tokens": 40}]
    members, res = packing.unpack(packed, results)
    assert [m["sample_id"] for m in members] == ["s1", "s2", "s3"]
    assert [float(r["p_true"][0]) for r in res] == [0.1, 0.2, 0.3] and [r["n_tokens"] for r in res] == [50, 40, 50]
    assert [r["logits"].tolist() for r in res] == [[[1., 2.]], [[5., 6.]], [[3., 4.]]]
    with pytest.raises(AssertionError):   # a result with the wrong number of questions
        packing.unpack(packed, [results[1], results[1]])
    members, _ = packing.unpack(packed[1:], results[1:])   # a dropped (over-length) record: the others keep their order
    assert [m["sample_id"] for m in members] == ["s2"]


# ------------------------------------------------------------------ the values-in-question layout
def _contexts(samples):
    return {d: load_context(REPO_ROOT / DATA_ROOT, LINE, d) for d in {s["document_id"] for s in samples}}


@pytest.mark.parametrize("mod", [clef, jev])
def test_values_in_question_moves_the_entities_out_of_the_state(mod):
    samples = clef.load_samples(SAMPLES, LINE, "clef_relation_conditional")
    ctx = _contexts(samples)
    base = mod.conditional_units(samples, LINE, ctx, "state", False)
    new = mod.conditional_units(samples, LINE, ctx, "state", True)
    text = lambda q: q["instructions"] if isinstance(q, dict) else q.instructions
    # c1 and c2 are doc-a's: one shared state now (instructions + context), and no entity value in it
    assert new[0]["record"]["state"] == new[1]["record"]["state"] == new[2]["record"]["state"] != new[3]["record"]["state"]
    st = new[0]["record"]["state"]
    st = st if isinstance(st, str) else "\n".join(map(str, st.values()))
    assert ctx["doc-a"] in st and "Each question lists" in st and "The state has" not in st
    q = text(new[0]["record"]["questions"]["q"])
    assert 'program_start_date: "01/05/20"' in q and 'channel: "7"' in q and 'sub_amount: "$100.00"' in q
    assert q.index("program_start_date") < q.index("channel") < q.index("sub_amount")   # primary first, then the conditions in order
    assert "$100.00" not in st.replace(ctx["doc-a"], "")
    # everything else about a unit is unchanged: the label, the fields, the carried keys
    for b, n in zip(base, new):
        assert {k: v for k, v in b.items() if k != "record"} == {k: v for k, v in n.items() if k != "record"}
    with pytest.raises(ValueError, match="values_in_question"):
        mod.conditional_units(samples, LINE, ctx, "per_question", True)


def test_check_pack_params():
    ok = dict(instruction_placement="state", values_in_question=True, max_questions_per_record=10, pack_distinct_key="pair_id", pack_shuffle=True)
    clef.check_pack_params(ok)
    clef.check_pack_params({**ok, "max_questions_per_record": 1, "pack_distinct_key": None})
    clef.check_pack_params({**ok, "values_in_question": False, "max_questions_per_record": 1, "instruction_placement": "per_question"})
    for bad, msg in (({"max_questions_per_record": 0}, "int >= 1"), ({"max_questions_per_record": 2.5}, "int >= 1"),
                     ({"values_in_question": "yes"}, "bool"), ({"pack_shuffle": 1}, "pack_shuffle"), ({"pack_distinct_key": "sample_id"}, "pack_distinct_key"),
                     ({"values_in_question": False}, "needs values_in_question"),
                     ({"instruction_placement": "per_question"}, "needs instruction_placement")):
        with pytest.raises(ValueError, match=msg):
            clef.check_pack_params({**ok, **bad})


@pytest.mark.parametrize("mod,task", [(clef, "clef_relation_conditional"), (jev, "jev_relation_conditional")])
def test_build_units_packs_per_document(mod, task):
    p = dict(data_root=DATA_ROOT, samples_path="tests/fixtures/clef_samples_mini/conditional.json", context_control="none",
             instruction_placement="state", values_in_question=True, max_questions_per_record=2, pack_distinct_key="pair_id", pack_shuffle=False)
    units, m = mod.build_units(task, p, 0, LINE, REPO_ROOT)
    # doc-a has c1 c2 c3 (pair ids p1 p2 p3), doc-b c4: cap 2 -> [c1, c2], [c3], [c4]
    assert [[x["sample_id"] for x in u["members"]] for u in units] == [["c1", "c2"], ["c3"], ["c4"]]
    assert m["n_items"] == 4 and all(u["context_doc"] == u["doc_id"] for u in units)
    assert [len(u["record"]["questions"]) for u in units] == [2, 1, 1]
    # K = 1 with values_in_question is still packed units (one member each): the layout control
    one, _ = mod.build_units(task, {**p, "max_questions_per_record": 1}, 0, LINE, REPO_ROOT)
    assert [len(u["members"]) for u in one] == [1, 1, 1, 1]
    # the unpacked layout is untouched
    plain, _ = mod.build_units(task, {**p, "values_in_question": False, "max_questions_per_record": 1, "instruction_placement": "per_question"},
                               0, LINE, REPO_ROOT)
    assert all("members" not in u and list(u["record"]["questions"]) == ["q"] for u in plain)


def test_task_params_list_the_pack_params_for_the_conditional_task_only():
    for mod, rel, ent in ((clef, "clef_relation_conditional", "clef_entity_row"), (jev, "jev_relation_conditional", "jev_entity_row")):
        assert set(clef.PACK_PARAMS) <= set(mod.TASK_PARAMS[rel]) and not set(clef.PACK_PARAMS) & set(mod.TASK_PARAMS[ent])


def test_seeded_shuffle_is_deterministic_keeps_the_rules_and_changes_the_grouping():
    units = [_u(d, f"{d}{i}", f"p{i // 6}") for d in "AB" for i in range(30)]   # 5 pair ids of 6 samples per document
    plain = packing.pack_units(units, 4, "pair_id", None)
    a, b, c = (packing.pack_units(units, 4, "pair_id", sd) for sd in (0, 0, 1))
    groups = lambda ps: [[m["sample_id"] for m in p["members"]] for p in ps]
    assert groups(a) == groups(b) != groups(c) and groups(a) != groups(plain)   # same seed same records; another seed or none, others
    for ps in (a, c):
        assert sorted(s for g in groups(ps) for s in g) == sorted(u["sample_id"] for u in units)   # nothing dropped or duplicated
        for p in ps:
            assert len(p["members"]) <= 4 and len({m["pair_id"] for m in p["members"]}) == len(p["members"])   # cap and distinct pair ids
            assert len({m["doc_id"] for m in p["members"]}) == 1
    # each document's shuffle depends on the document, not on which other documents are present
    only_b = packing.pack_units([u for u in units if u["doc_id"] == "B"], 4, "pair_id", 0)
    assert groups(only_b) == [g for g, p in zip(groups(a), a) if p["doc_id"] == "B"]
    # unpack still returns the input order
    res = [{"p_true": np.arange(len(p["members"]), dtype=float), "n_tokens": 1} for p in a]
    members, _ = packing.unpack(a, res)
    assert [m["sample_id"] for m in members] == [u["sample_id"] for u in units]
