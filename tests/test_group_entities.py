"""``group_entities_by_field``: one prompt per (document, field) listing all its unique entities.

Fixture: tests/fixtures/relation_detection_mini (doc-a: 5 rows, doc-b: 1 row pair; see test_relation_detection.py).
Hand-checked group sizes (distinct values of each field over the selected rows, in ``spec.fields`` order):

    doc-a  channel 3 {"$400.00", "7", "8"} (the first and last come from the cross_item swap with sub_amount),
           program_desc 2, program_start_date 3, program_end_date 3, sub_amount 4
    doc-b  channel 2, program_desc 2 (the swap channel <-> program_desc), the three others 1

Model-free tests first; the model tests run the real Qwen2.5-0.5B-Instruct (cached weights, CPU, float32) and check the
known answers: the first entity of a group reads as it does alone (causality), twins read identically, size-1 groups do
not depend on the order while every entity of a larger group does, and two runs of one seed agree bitwise.
"""
from pathlib import Path

import numpy as np
import pytest

from judge_interp import relation_detection as rr
from judge_interp import row_detection as rd
from judge_interp.prompts import load_split
from dataset_specs import LINE

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "tests/fixtures/relation_detection_mini"
CELLS = ["cross_item:k2", "intra_document:k1", "intra_document:k2"]
SIZES = {"doc-a": [3, 2, 3, 3, 4], "doc-b": [2, 2, 1, 1, 1]}
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LAYERS = [0, 8, "last"]
RTOL = 1e-3


def _params(**kw):
    p = dict(data_root=FIXTURE, split="train", error_types=list(LINE.error_types), rows_per_stratum=dict.fromkeys(CELLS),
             context_token_limit=None, one_entity_per_prompt=False, group_entities_by_field=True, entity_order="shuffled")
    p.update(kw)
    return p


def _items(seed=0, **kw):
    return rr.build_items(LINE, _params(**kw), seed, REPO_ROOT)


def _row_items():
    return rr.build_items(LINE, _params(group_entities_by_field=False, entity_order=None), 0, REPO_ROOT)


# ---------------------------------------------------------------- structure (no model)


def test_one_item_per_document_field_with_the_hand_checked_sizes():
    items = _items()
    assert len(items) == 10
    for doc, sizes in SIZES.items():
        mine = [it for it in items if it["document_id"] == doc]
        assert [it["row_ordinal"] for it in mine] == list(range(5))
        assert [len(it["entity_spans"]) for it in mine] == sizes
    # group contents agree with the row file, computed independently of group_items
    rows = load_split(REPO_ROOT / FIXTURE, LINE, "train", list(LINE.error_types))
    for it, (doc, f) in zip(items, [(d, f) for d in ("doc-a", "doc-b") for f in LINE.fields]):
        want = {r[f] for r in rows if r["document_id"] == doc and r[f] is not None}
        got = {ln.split(": ", 1)[1] for ln in it["query"].splitlines()}
        assert len(it["entity_spans"]) == len(want) and len(got) == len(want)
    assert {sp["value"] for sp in items[0]["spans"]} == {"$400.00", "7", "8"}


def test_every_row_span_is_kept_once_and_points_at_its_entitys_closing_quote():
    rows, groups = _row_items(), _items()
    want = sorted((it["document_id"], sp["row_ordinal"], sp["field_position"], sp["value"], sp["label_valid"]) for it in rows for sp in it["spans"])
    got = sorted((it["document_id"], sp["row_ordinal"], sp["field_position"], sp["value"], sp["label_valid"]) for it in groups for sp in it["spans"])
    assert want == got and len(got) == 38
    for it in groups:
        q = it["query"]
        assert q.endswith("\n") and q.count("\n") == len(it["entity_spans"])
        for sp, e in zip(it["spans"], it["span_entity"]):
            assert (sp["char_start"], sp["char_end"]) == (it["entity_spans"][e]["char_start"], it["entity_spans"][e]["char_end"])
            assert q[sp["char_start"]:sp["char_end"]] == '"' and q[sp["char_end"]] == "\n" and q[sp["char_start"] - 1] == " "
            line = q.splitlines()[e]
            assert line.startswith(f"({e + 1}) {sp['field']}: ") and line.endswith(' "') and sp["value"] in line


def test_order_is_seeded_and_reversed_is_the_exact_reverse():
    a, b, again, other = _items(), _items(entity_order="reversed"), _items(), _items(seed=1)
    for x, y, z in zip(a, b, again):
        vx = [ln.split(": ", 1)[1] for ln in x["query"].splitlines()]
        vy = [ln.split(": ", 1)[1] for ln in y["query"].splitlines()]
        assert vx == vy[::-1] and x["query"] == z["query"]
        assert [vx[e] for e in x["span_entity"]] == [vy[e] for e in y["span_entity"]]   # the same entity at every span
    assert [it["query"] for it in a] != [it["query"] for it in other]   # a different seed draws another order


def test_flag_off_is_the_row_items_unchanged():
    off = rr.build_items(LINE, _params(group_entities_by_field=False, entity_order=None), 0, REPO_ROOT)
    ref = rd.build_items(LINE, _params(), 0, REPO_ROOT, None, rr.build_instructions(LINE, False, False), numbered=True, one_entity_per_prompt=False)
    assert off == ref and all("entity_spans" not in it for it in off) and len(off) == 8


def test_config_keys_are_required_and_exclusive():
    for k in ("group_entities_by_field", "entity_order"):
        p = _params()
        del p[k]
        with pytest.raises(KeyError):
            rr.build_items(LINE, p, 0, REPO_ROOT)
    with pytest.raises(AssertionError, match="exclusive"):
        _items(one_entity_per_prompt=True)
    with pytest.raises(AssertionError, match="null iff"):
        _items(entity_order=None)
    with pytest.raises(AssertionError, match="null iff"):
        _items(group_entities_by_field=False)   # an order with the flag off
    with pytest.raises(AssertionError, match="entity_order must be one of"):
        _items(entity_order="sorted")
    with pytest.raises(AssertionError, match="exclusive"):
        rr.build_instructions(LINE, True, True)
    assert set(rr.TASK_PARAMS["relation_detection"]) >= {"group_entities_by_field", "entity_order"}


def test_instructions_name_the_list_and_have_no_placeholders():
    text = rr.build_instructions(LINE, False, True)
    assert "{" not in text and "}" not in text
    assert "All entities of the list are values of the same field" in text and "the other values that this field takes" in text
    assert "Evaluate each entity independently" not in text
    assert text != rr.build_instructions(LINE, False, False) != rr.build_instructions(LINE, True, False)
    for f in LINE.fields:
        assert f"- {f}:" in text
    assert all(it["instructions"] == text for it in _items())


def test_fingerprint_depends_on_the_order_and_the_span_map():
    lm = rd.RowDetectionLM.__new__(rd.RowDetectionLM)
    lm.model_name, lm.prefix_cache = "m", True
    a, b = _items(), _items(entity_order="reversed")
    assert lm._item_fingerprint(a[0]) != lm._item_fingerprint(b[0])
    c = dict(a[0], span_entity=a[0]["span_entity"][::-1])
    assert lm._item_fingerprint(a[0]) != lm._item_fingerprint(c)


def test_a_row_line_that_disagrees_with_the_group_rendering_is_refused():
    rows = _row_items()
    rows[0] = dict(rows[0], query=rows[0]["query"].replace("channel: ", "channel:  ", 1))
    with pytest.raises(AssertionError, match="rendering"):
        rd.group_items(rows, LINE, "train", 0, "shuffled", "x")


# ---------------------------------------------------------------- check_group_entities on a hand-built result


def _good():
    # doc a, group 0 (field f): entity 0 "x" in rows 0 and 1, entity 1 "y" in row 2; group 1 (field g): one entity in row 0
    n = 4
    rep = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    rep[1] = rep[0]
    return {
        "doc_ids": np.array(["a"] * n), "group_ordinal": np.array([0, 0, 0, 1]), "entity_index": np.array([0, 0, 1, 0]),
        "group_size": np.array([2, 2, 2, 1]), "field": np.array(["f", "f", "f", "g"]), "value": np.array(["x", "x", "y", "z"]),
        "prompt_n_tokens": np.array([10, 10, 10, 11]), "token_index": np.array([5, 5, 8, 6]), "representations": {0: rep},
    }


def test_check_group_entities_accepts_a_good_result_and_refuses_each_corruption():
    rd.check_group_entities(_good())
    bad = {
        "twin reads differ": lambda r: r["representations"][0].__setitem__((1, 0), 99.0),
        "entity index gap": lambda r: r.update(entity_index=np.array([0, 0, 2, 0])),
        "one value, two indices": lambda r: r.update(entity_index=np.array([0, 1, 1, 0])),
        "group size wrong": lambda r: r.update(group_size=np.array([3, 3, 3, 1])),
        "field split over groups": lambda r: r.update(field=np.array(["f", "f", "f", "f"])),
        "prompt length differs": lambda r: r.update(prompt_n_tokens=np.array([10, 10, 12, 11])),
    }
    for name, corrupt in bad.items():
        r = _good()
        r["representations"] = {0: r["representations"][0].copy()}
        corrupt(r)
        with pytest.raises(AssertionError):
            rd.check_group_entities(r)
            pytest.fail(f"{name}: accepted")


# ---------------------------------------------------------------- the model (Qwen2.5-0.5B, CPU)


@pytest.fixture(scope="module")
def lm():
    return rr.RelationDetectionLM(model_name=MODEL, layers=LAYERS, device="cpu", dtype="float32",
                                  prefix_cache=True, prefix_cache_check_n=3, prefix_cache_rtol=RTOL)


@pytest.fixture(scope="module")
def runs(lm, tmp_path_factory):
    out = {}
    for name, kw in (("shuffled", {}), ("reversed", {"entity_order": "reversed"}), ("again", {})):
        out[name] = lm.collect_rows(_items(**kw), tmp_path_factory.mktemp(name), verify_read_point=False)
    out["row"] = lm.collect_rows(_row_items(), tmp_path_factory.mktemp("row"), verify_read_point=False)
    return out


def test_counts_and_columns(runs):
    g, r = runs["shuffled"], runs["row"]
    assert len(g["doc_ids"]) == len(r["doc_ids"]) == 38
    for k in ("doc_ids", "row_ordinal", "field", "field_position", "value", "label_valid"):
        assert (g[k] == r[k]).all(), k   # the spans are the rows', in the rows' order
    m = rr.compute_metrics(g, LINE)
    assert m["n_prompts"] == 10 and m["n_rows"] == 8 and m["n_spans"] == 38
    assert (g["prompt_ordinal"] == 0).all()
    assert len(g["efficiency"]["rows"]["n_spans"]) == 10 and int(g["efficiency"]["rows"]["n_spans"].sum()) == sum(sum(v) for v in SIZES.values()) == 22
    assert int(np.unique(g["token_id"]).size) == 1


def test_a_documents_groups_reuse_the_whole_instructions_and_context_prefix(runs):
    eff = runs["shuffled"]["efficiency"]["rows"]
    first = np.array([True] + [False] * 4 + [True] + [False] * 4)
    assert (eff["reused_n_tokens"][first] == 0).all() and (eff["reused_n_tokens"][~first] > 0).all()
    assert len(set(eff["reused_n_tokens"][:5][1:].tolist())) == 1


def test_twin_spans_read_identically_and_seeds_reproduce_bitwise(runs):
    a, b = runs["shuffled"], runs["again"]
    for L in a["representations"]:
        assert np.array_equal(a["representations"][L], b["representations"][L])
    for k in ("token_index", "entity_index", "group_size"):
        assert np.array_equal(a[k], b[k])


def test_the_first_entity_of_a_group_reads_as_it_does_alone(lm, runs):
    """Known answer (causality): an entity's read depends only on the tokens before it, so the first entity of a
    group read inside the whole list equals the same entity as a one-line list."""
    g = runs["shuffled"]
    items = {(it["document_id"], it["row_ordinal"]): it for it in _items()}
    checked = 0
    for doc, gi in items:
        it = items[(doc, gi)]
        first_line = it["query"].splitlines()[0] + "\n"
        alone = lm.judge_row(it["instructions"], it["context"], first_line, [{"char_start": len(first_line) - 2, "char_end": len(first_line) - 1}])
        sel = (g["doc_ids"] == doc) & (g["group_ordinal"] == gi) & (g["entity_index"] == 0)
        assert sel.any()
        i = np.flatnonzero(sel)[0]
        for L in g["layers"].tolist():
            ref, got = alone["representations"][L][0], g["representations"][L][i]
            assert np.abs(ref - got).max() <= RTOL * np.abs(ref).max(), (doc, gi, L)
        checked += 1
    assert checked == 10


def test_reversing_the_order_changes_every_entity_of_a_larger_group_and_no_singleton(runs):
    s, r = runs["shuffled"], runs["reversed"]
    for k in ("doc_ids", "row_ordinal", "field_position", "value"):
        assert (s[k] == r[k]).all()
    x, y = s["representations"][8], r["representations"][8]
    single = s["group_size"] == 1
    assert single.sum() == 6 and (np.abs(x[single] - y[single]).max(axis=1) == 0).all()   # same prompt: bitwise
    assert (np.abs(x[~single] - y[~single]).max(axis=1) > 0).all()   # a different set of earlier entities
    assert (s["entity_index"][~single] + r["entity_index"][~single] == s["group_size"][~single] - 1).all()


def test_group_reads_differ_from_the_row_prompt(runs):
    """Ablation direction: the list of one field is not the row prompt, so the reads move."""
    g, r = runs["shuffled"], runs["row"]
    assert (np.abs(g["representations"][8] - r["representations"][8]).max(axis=1) > 0).all()
