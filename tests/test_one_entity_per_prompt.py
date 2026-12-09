"""One entity per prompt, on the real Qwen2.5-0.5B-Instruct (cached weights, CPU, float32) over tests/fixtures/relation_detection_mini.

Known answers: one prompt per span; every entity prompt after a document's first reuses the whole instructions + context
prefix; cached reads equal an uncached forward; the same entity (document, field, value) reads identically wherever it occurs;
and, as the ablation, an entity read alone differs from the same entity read in its row (it no longer attends to its siblings).
"""
from pathlib import Path

import numpy as np
import pytest

from judge_interp import relation_detection as rr
from dataset_specs import LINE

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "tests/fixtures/relation_detection_mini"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LAYERS = [0, 8, "last"]
CELLS = ["cross_item:k2", "intra_document:k1", "intra_document:k2"]
RTOL = 1e-3


def _items(one):
    p = dict(data_root=FIXTURE, split="train", error_types=list(LINE.error_types), rows_per_stratum=dict.fromkeys(CELLS),
             context_token_limit=None, one_entity_per_prompt=one,
             group_entities_by_field=False, entity_order=None)
    return rr.build_items(LINE, p, 0, REPO_ROOT)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    lm = rr.RelationDetectionLM(model_name=MODEL, layers=LAYERS, device="cpu", dtype="float32",
                                prefix_cache=True, prefix_cache_check_n=3, prefix_cache_rtol=RTOL)
    out = {}
    for name, one in (("entity", True), ("row", False)):
        out[name] = lm.collect_rows(_items(one), tmp_path_factory.mktemp(name), verify_read_point=False)
    out["lm"] = lm
    return out


def test_one_prompt_per_span_and_row_structure_unchanged(runs):
    e, r = runs["entity"], runs["row"]
    n = len(e["doc_ids"])
    assert n == len(r["doc_ids"]) == 38
    assert rr.compute_metrics(e, LINE)["n_prompts"] == n and rr.compute_metrics(r, LINE)["n_prompts"] == 8
    assert rr.compute_metrics(e, LINE)["n_rows"] == 8
    for k in ("doc_ids", "row_ordinal", "field", "field_position", "value", "label_valid"):
        assert (e[k] == r[k]).all(), k
    assert (r["prompt_ordinal"] == 0).all()
    assert (e["prompt_ordinal"][e["field_position"] == 1] == 0).all() and (e["prompt_ordinal"] + 1 == e["field_position"]).all()


def test_every_entity_prompt_after_a_documents_first_reuses_the_whole_prefix(runs):
    eff = runs["entity"]["efficiency"]["rows"]
    docs = runs["entity"]["doc_ids"]
    first_of_doc = np.r_[True, docs[1:] != docs[:-1]]
    assert (eff["n_spans"] == 1).all()
    assert (eff["reused_n_tokens"][~first_of_doc] > 0).all() and (eff["reused_n_tokens"][first_of_doc] == 0).all()
    # every later prompt of a document reuses the same prefix length
    for d in set(docs.tolist()):
        assert len(set(eff["reused_n_tokens"][(docs == d) & ~first_of_doc].tolist())) == 1
    assert (eff["computed_n_tokens"][~first_of_doc] < 40).all()   # just the one entity line (plus the chat suffix)


def test_cached_entity_reads_were_checked_against_the_uncached_forward(runs):
    assert runs["lm"].n_prefix_checked >= 3 and runs["lm"].prefix_cache_max_rel_diff <= RTOL


def test_twin_entities_read_identically_and_siblings_matter_in_row_mode(runs):
    e, r = runs["entity"], runs["row"]
    key = [f"{d}|{f}|{v}" for d, f, v in zip(e["doc_ids"], e["field"], e["value"])]
    assert len(set(key)) < len(key)   # the check below has twins to compare (it also ran inside collect_rows)
    x = e["representations"][8]
    for k in set(key):
        idx = [i for i, kk in enumerate(key) if kk == k]
        assert all(np.array_equal(x[idx[0]], x[i]) for i in idx)
    # ablation direction: a non-first entity differs once its siblings are removed from the prompt
    later = e["field_position"] > 1
    assert (np.abs(e["representations"][8][later] - r["representations"][8][later]).max(axis=1) > 0).all()
