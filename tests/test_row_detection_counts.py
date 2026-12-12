"""``row_detection._n_prompts`` on hand-built results: one prompt per ``(document, row_ordinal)``."""
import numpy as np

from judge_interp import row_detection as rd


def test_row_prompts_one_per_row():
    r = {"doc_ids": np.asarray(["a", "a", "a", "b"]), "row_ordinal": np.asarray([0, 0, 1, 0])}
    assert rd._n_prompts(r) == 3
