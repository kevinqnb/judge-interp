"""``row_detection._n_prompts`` on hand-built results: its count is by prompt, whichever the prompt unit."""
import numpy as np

from judge_interp import row_detection as rd


def _res(**cols):
    return {k: np.asarray(v) for k, v in cols.items()}


def test_row_prompts_one_per_row():
    r = _res(doc_ids=["a", "a", "a", "b"], row_ordinal=[0, 0, 1, 0], prompt_ordinal=[0, 0, 0, 0])
    assert rd._n_prompts(r) == 3


def test_entity_prompts_one_per_span():
    r = _res(doc_ids=["a", "a", "a", "b"], row_ordinal=[0, 0, 1, 0], prompt_ordinal=[0, 1, 0, 0])
    assert rd._n_prompts(r) == 4


def test_group_prompts_one_per_document_group_whatever_the_rows():
    # doc a: groups 0 (spans of rows 0, 1, 2) and 1 (rows 0, 2); doc b: group 0 (row 0). Row ordinals do not matter.
    r = _res(doc_ids=["a", "a", "a", "a", "a", "b"], row_ordinal=[0, 1, 2, 0, 2, 0], prompt_ordinal=[0] * 6,
             group_ordinal=[0, 0, 0, 1, 1, 0])
    assert rd._n_prompts(r) == 3
