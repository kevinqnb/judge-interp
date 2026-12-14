"""Known-answer tests of the prefix-cache gate (``RowDetectionLM._check_against_uncached``): per-span relative L2.

The reads are stubbed (no model), so every expected number is computed by hand from the fixture below.
"""
import numpy as np
import pytest
import torch

from judge_interp.row_detection import RowDetectionLM

HIDDEN = 3840


def _lm(ref: dict, rtol: float) -> RowDetectionLM:
    lm = RowDetectionLM.__new__(RowDetectionLM)
    lm.layers = sorted(ref)
    lm.prefix_cache_rtol = rtol
    lm.n_prefix_checked, lm.prefix_cache_max_rel_diff, lm.prefix_cache_max_span_l2 = 0, None, None
    lm._trace_reads = lambda input_ids, token_index, cache: {L: torch.tensor(v) for L, v in ref.items()}
    return lm


def _ref(n_spans=2):
    r = np.ones((n_spans, HIDDEN), np.float32)
    r[:, 7] = 100.0          # one large-activation channel, as in the post-norm layer
    return {1: r.copy(), 2: r.copy()}


def test_uniform_10_percent_shift_is_l2_0_10_and_gated_on_the_tolerance():
    ref = _ref()
    cached = {L: v * 1.10 for L, v in ref.items()}
    lm = _lm(ref, rtol=0.15)
    lm._check_against_uncached([0], [0, 1], cached)
    assert lm.prefix_cache_max_span_l2 == pytest.approx(0.10, abs=1e-4)
    assert lm.prefix_cache_max_rel_diff == pytest.approx(0.10, abs=1e-4)   # max|diff| / max|ref| = 10 / 100
    with pytest.raises(AssertionError, match="per-span relative L2"):
        _lm(ref, rtol=0.05)._check_against_uncached([0], [0, 1], cached)


def test_one_large_channel_off_by_10_4_percent_fails_the_old_metric_but_passes_the_l2_gate():
    """The 2026-12-10 gemma12b layer-48 case: max-abs relative 0.104 > 0.1, per-span L2 = 10.4 / sqrt(3839 + 100**2) = 0.0884."""
    ref = _ref()
    cached = {L: v.copy() for L, v in ref.items()}
    cached[2][:, 7] += 10.4
    lm = _lm(ref, rtol=0.15)
    lm._check_against_uncached([0], [0, 1], cached)
    assert lm.prefix_cache_max_rel_diff == pytest.approx(0.104, abs=1e-4)
    assert lm.prefix_cache_max_span_l2 == pytest.approx(10.4 / np.sqrt(3839 + 100.0 ** 2), abs=1e-4)
    assert lm.prefix_cache_max_span_l2 < 0.15 < 1.0 and lm.prefix_cache_max_rel_diff > 0.1


def test_the_worst_span_decides():
    ref = _ref()
    cached = {L: v.copy() for L, v in ref.items()}
    cached[1][1] *= 1.20      # span 1 of layer 1 off by 20%: L2 0.20 > 0.15
    with pytest.raises(AssertionError, match="layer 1 .*0.2"):
        _lm(ref, rtol=0.15)._check_against_uncached([0], [0, 1], cached)


def test_unrelated_reads_fail_the_gate():
    """Negative control: a wrong cache moves reads by order 1 in relative L2."""
    ref = _ref()
    rng = np.random.default_rng(0)
    cached = {L: rng.standard_normal(v.shape).astype(np.float32) * 10 for L, v in ref.items()}
    with pytest.raises(AssertionError, match="per-span relative L2"):
        _lm(ref, rtol=0.15)._check_against_uncached([0], [0, 1], cached)


def test_a_zero_uncached_read_is_an_error_not_a_pass():
    ref = _ref()
    ref[1][0] = 0.0
    with pytest.raises(AssertionError, match="all zero"):
        _lm(ref, rtol=0.15)._check_against_uncached([0], [0, 1], {L: v.copy() for L, v in ref.items()})
