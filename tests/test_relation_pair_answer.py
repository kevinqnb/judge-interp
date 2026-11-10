"""Tests for judge_interp.relation_pair_answer on tests/fixtures/relation_pair_detection_mini (pairs: see
tests/test_relation_pair_detection.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from judge_interp import relation_pair_answer as pa
from judge_interp import relation_pair_detection as rp
from dataset_specs import LINE

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "tests/fixtures/relation_pair_detection_mini"
ORDER = [("sub_amount", "channel"), ("program_desc", "program_start_date"), ("channel", "program_desc")]


def _items(prompt):
    p = dict(data_root=FIXTURE, split="train", error_types=["intra_document"], rows_per_stratum={"intra_document:k1": None},
             context_token_limit=None, subsets_path="vrdu/line/{split}_subsets.json")
    return pa.PROMPTS[prompt][1](LINE, p, 0, REPO_ROOT)


def test_response_text_hand_worked():
    assert pa.response_text("full", ORDER, [True, False, True]) == (
        "sub_amount, channel: true\nprogram_desc, program_start_date: false\nchannel, program_desc: true\n")
    assert pa.response_text("values", ORDER, [False, True, False]) == "false\ntrue\nfalse\n"


def test_parse_free_stops_at_the_first_line_out_of_format():
    assert pa.parse_free("values", "true\nfalse\ntrue", ORDER) == [True, False, True]
    assert pa.parse_free("values", "true\nmaybe\ntrue\n", ORDER) == [True, None, None]
    assert pa.parse_free("full", "sub_amount, channel: false\nprogram_desc, program_start_date: true\nchannel, program_desc: true",
                         ORDER) == [False, True, True]
    # the fields must be the shown pair in the shown orientation
    assert pa.parse_free("full", "channel, sub_amount: false\n", ORDER) == [None, None, None]
    assert pa.parse_free("values", "", ORDER) == [None, None, None]


def test_prompts_are_the_probe_tasks():
    assert _items("full") == rp.build_items(LINE, dict(data_root=FIXTURE, split="train", error_types=["intra_document"],
                                                       rows_per_stratum={"intra_document:k1": None}, context_token_limit=None,
                                                       subsets_path="vrdu/line/{split}_subsets.json"), 0, REPO_ROOT)
    assert pa.PROMPTS["values"][0] == "relation_pair_values" and pa.PROMPTS["full"][0] == "relation_pair_detection"


@pytest.mark.parametrize("model", ["Qwen/Qwen2.5-0.5B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"])
@pytest.mark.parametrize("prompt", ["full", "values"])
def test_answer_tokens_are_single_and_the_response_tokenizes_canonically(model, prompt):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    before, cands = pa.SLOT_FORMAT[prompt]
    ids = [tok.encode(c, add_special_tokens=False) for c in (*cands, pa.NEWLINE)]
    assert all(len(i) == 1 for i in ids)
    for answers in ([True, False, True], [False, False, True]):
        fed = []
        for (fa, fb), a in zip(ORDER, answers):
            fed += tok.encode(before(fa, fb), add_special_tokens=False) if before(fa, fb) else []
            fed += [ids[0 if a else 1][0], ids[2][0]]
        assert fed == tok.encode(pa.response_text(prompt, ORDER, answers), add_special_tokens=False)


@pytest.fixture(scope="module")
def lms():
    return {p: pa.PairAnswerLM(model_name="Qwen/Qwen2.5-0.5B-Instruct", device="cpu", dtype="float32", prompt=p,
                               decode_check_atol=1e-4) for p in ("full", "values")}


@pytest.mark.parametrize("prompt", ["full", "values"])
def test_cached_decoding_equals_uncached_is_deterministic_and_restores_the_prefix(lms, prompt):
    lm = lms[prompt]
    items = _items(prompt)
    for it in items:
        res = lm.answer_row(it)
        n = len(it["spans"])
        assert res["logits"].shape == (n, 2) and len(res["answers"]) == n
        assert res["answers"] == [bool(z[0] >= z[1]) for z in res["logits"]]     # the model's own argmax, not the label
        assert ((res["cand_mass"] > 0) & (res["cand_mass"] <= 1)).all()
        assert lm.check_uncached(res) <= 1e-4
        assert np.array_equal(lm.answer_row(it)["logits"], res["logits"])
        assert lm._kv.get_seq_length() == len(lm._prefix_ids)                   # cropped back to the prefix
    # the response is read after the prompt: its tokens follow the generation prompt
    it = items[0]
    res = lm.answer_row(it)
    prompt_ids = lm._build_prompt(it["instructions"], it["context"], it["query"])
    assert res["seq_ids"][: len(prompt_ids)] == prompt_ids and res["positions"][0] >= len(prompt_ids) - 1


def test_free_generation_agrees_with_the_constrained_answers_where_in_format(lms, tmp_path):
    lm = lms["values"]
    items = _items("values")[:2]
    p = {"decode_check_n": 1, "determinism_check_n": 1, "n_free_generations": 2, "free_generation_max_new_tokens": 40}
    result, checks = pa.collect(lm, items, p, tmp_path / "free.jsonl")
    assert checks["n_free_generations"] == 2 and checks["n_free_slots"] == sum(len(it["spans"]) for it in items)
    assert checks["n_free_slots_agree"] == checks["n_free_slots_in_format"]
    assert len(result["p_true"]) == checks["n_free_slots"]
    assert np.allclose(result["p_true"], 1 / (1 + np.exp(-(result["logit_true"] - result["logit_false"]))))
    assert (result["answer_true"] == (result["logit_true"] >= result["logit_false"])).all()
    assert (tmp_path / "free.jsonl").read_text().count("\n") == 2


def test_fixture_config_loads():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "experiments"))
    import run_experiment as run

    cfg = run.load_config(REPO_ROOT / "tests/fixtures/relation_pair_answer_tiny_e2e.yaml")
    assert cfg["task"] == "relation_pair_answer" and cfg["params"]["prompt"] == "values"
