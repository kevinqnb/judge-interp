"""``instruction_placement`` of the Clef and Jev entity / conditional tasks (model-free).

``per_question`` must reproduce the prompts of the code before the option existed, byte for byte
(tests/fixtures/judge_prompts_baseline.json, written from the committed code at 2026-11-19 by a script run on a ``git archive`` copy of HEAD),
so every earlier run stays valid. ``state`` must move the instructions into the state and change nothing else:
the document, the record / entity values and the set of questions (so the same predictions come out).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataset_specs import LINE, SPECS
from judge_interp import clef, jev
from judge_interp import entity_detection as edr
from judge_interp.prompts import load_context

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((REPO_ROOT / "tests" / "fixtures" / "judge_prompts_baseline.json").read_text())
SAMPLES = REPO_ROOT / "tests" / "fixtures" / "clef_samples_mini" / "conditional.json"


def _items():
    p = dict(data_root="tests/fixtures/entity_detection_mini", split="train", error_types=["inter_document", "cross_type"],
             rows_per_stratum={"valid": None, "inter_document": None, "cross_type": None}, context_token_limit=None, read_fields="all")
    return edr.build_items(SPECS["main"], p, 0, REPO_ROOT, None)


def _samples():
    return clef.load_samples(SAMPLES, LINE, "clef_relation_conditional")


def _sample_contexts(samples):
    return {d: load_context(REPO_ROOT / "tests/fixtures/relation_detection_mini", LINE, d) for d in {s["document_id"] for s in samples}}


def _ser(units):
    return [{"id": u["record"]["id"], "state": u["record"]["state"],
             "questions": {k: (q if isinstance(q, dict) else {"type": "noul", "instructions": q.instructions})
                           for k, q in u["record"]["questions"].items()}} for u in units]


def _build(name, placement):
    items, samples = _items(), _samples()
    ctx = {it["document_id"]: it["context"] for it in items}
    sctx = _sample_contexts(samples)
    return {
        "clef_entity": lambda: clef.entity_units(items, SPECS["main"], ctx, placement),
        "clef_conditional": lambda: clef.conditional_units(samples, LINE, sctx, placement, False),
        "jev_entity": lambda: jev.entity_units(items, SPECS["main"], ctx, placement),
        "jev_conditional": lambda: jev.conditional_units(samples, LINE, sctx, placement, False),
    }[name]()


NAMES = ("clef_entity", "clef_conditional", "jev_entity", "jev_conditional")


@pytest.mark.parametrize("name", NAMES)
def test_per_question_reproduces_the_prompts_from_before_the_option(name):
    assert len(BASELINE[name]) > 0
    assert _ser(_build(name, "per_question")) == BASELINE[name]


@pytest.mark.parametrize("name", NAMES)
def test_state_placement_keeps_the_questions_and_the_state_content_and_shortens_the_questions(name):
    base, new = _build(name, "per_question"), _build(name, "state")
    assert len(base) == len(new)
    for b, n in zip(base, new):
        assert b["record"]["id"] == n["record"]["id"]
        assert list(b["record"]["questions"]) == list(n["record"]["questions"])   # the same questions, so the same predictions
        bs, ns = b["record"]["state"], n["record"]["state"]
        if name.startswith("clef"):
            assert ns == clef.add_instructions(bs, ns.split("\n\n## ")[0].removeprefix("## INSTRUCTIONS\n")) or ns.endswith(bs)
            assert ns.startswith("## INSTRUCTIONS\n") and ns.endswith(bs) and bs.startswith("## CONTEXT\n")
            assert "## INSTRUCTIONS" not in bs
        else:
            assert list(ns) == ["instructions", *bs] and {k: v for k, v in ns.items() if k != "instructions"} == bs
        qs = lambda u: [q["instructions"] if isinstance(q, dict) else q.instructions for q in u["record"]["questions"].values()]
        assert all(len(a) > 3 * len(c) for a, c in zip(qs(b), qs(n)))   # a short sentence instead of the full text


def test_state_placement_states_the_task_rubric_once_in_the_state():
    spec = SPECS["main"]
    ci = clef.entity_instructions(spec)
    assert "(1) Explicit support" in ci and "(2) Type correspondence" in ci and "as described in the list of fields above" in ci
    assert all(f"- {f}: {spec.field_descriptions[f]}" in ci for f in spec.fields)
    assert "Do not use outside knowledge" in ci and "independently of the record's other fields" in ci
    cc = clef.conditional_instructions(LINE, False)
    assert "A subject is often implicit" in cc and "This is the only criterion" in cc and "link the primary entity and each condition" in cc
    assert all(f"- {f}: {LINE.field_descriptions[f]}" in cc for f in LINE.fields)
    for text in (ci, cc):
        assert "{" not in text and "}" not in text   # every placeholder was filled
    assert jev.conditional_instructions(LINE, False).count("`context`") >= 3 and "CONTEXT" not in jev.conditional_instructions(LINE, False)
    assert "(2) Type correspondence" in jev.entity_instructions(spec)


def test_short_questions_point_at_the_instructions_and_name_what_they_ask_about():
    q = clef.entity_question("property", SPECS["main"], "state")["instructions"]
    assert "`property`" in q and "INSTRUCTIONS" in q and "Explicit support" not in q
    assert "`extracted_record.property`" in jev.entity_question("property", SPECS["main"], "state").instructions
    assert "PRIMARY ENTITY" in clef.conditional_question("channel", ["sub_amount"], LINE, "state")["instructions"]
    assert "`primary_entity`" in jev.conditional_question("channel", ["sub_amount"], LINE, "state").instructions
    with pytest.raises(AssertionError):
        clef.entity_question("nope", SPECS["main"], "state")


def test_an_unknown_placement_is_refused_everywhere():
    for call in (lambda: clef.check_placement("both"), lambda: clef.entity_question("property", SPECS["main"], "x"),
                 lambda: jev.conditional_question("channel", ["sub_amount"], LINE, ""), lambda: clef.entity_units([], SPECS["main"], {}, "x"),
                 lambda: jev.conditional_units([], LINE, {}, None, False)):
        with pytest.raises(ValueError, match="instruction_placement"):
            call()


def test_task_params_require_instruction_placement_except_oneshot():
    for mod, ent, rel, one in ((clef, "clef_entity_row", "clef_relation_conditional", "clef_record_oneshot"),
                               (jev, "jev_entity_row", "jev_relation_conditional", "jev_record_oneshot")):
        assert "instruction_placement" in mod.TASK_PARAMS[ent] and "instruction_placement" in mod.TASK_PARAMS[rel]
        assert "instruction_placement" not in mod.TASK_PARAMS[one]
