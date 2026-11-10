"""Relation pair answers: the model's own true / false answer for every pair, in the prompts the pair probes read.

Behavioural check for ``relation_pair_detection`` / ``relation_pair_values``. Each row's prompt is built exactly as for
the probe task named by ``params.prompt`` (``full`` = ``relation_pair_detection``, ``values`` =
``relation_pair_values``: same rows, pair order, orientation, instructions and record text; ``build_items`` of that
task). The model then answers in the format the instructions ask for, one line per pair in the order shown, with
constrained greedy decoding:

* ``full``: line ``<field_a>, <field_b>: true|false`` -- the slot is scored after ``<field_a>, <field_b>:``, over the
  tokens `` true`` / `` false``;
* ``values``: line ``true|false`` -- the slot is scored at the start of the line, over ``true`` / ``false``.

At each slot: ``P(true)`` = the two-way softmax of the two candidate logits; ``cand_mass`` = the share of the
full-vocabulary probability on the two candidates (how much the model is answering in the format at all); the answer
fed back is the model's own argmax of the two (never the label), followed by a newline. One forward per slot over the
pending tokens, on a KV cache of the prompt (the instructions + context prefix is cached across a document's rows,
as in ``RowDetectionLM``); every cached forward passes an explicit all-ones attention mask.

Checks:
* the answer tokens fed, concatenated, are the canonical tokenization of the response text (asserted per row);
* ``decode_check_n`` rows: every slot's two logits equal an uncached forward of prompt + answers so far, within
  ``decode_check_atol`` on ``P(true)`` (asserted);
* ``determinism_check_n`` rows are rescored and must give identical logits (asserted);
* ``n_free_generations`` rows are also decoded freely (greedy, ``free_generation_max_new_tokens``); the text is saved
  and parsed, and where the free answer lines follow the format their answers are compared with the constrained ones
  (counts in the metrics).

Outputs ``artifacts/pair_answers.npz`` (one row per pair: ``PAIR_META_KEYS``, ``doc_ids``, ``logit_true``,
``logit_false``, ``p_true``, ``cand_mass``, ``answer_true``, ``top_token``) and ``artifacts/free_generations.jsonl``.
No scoring here: the analysis scores ``p_true`` against the labels.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from judge_interp import relation_pair_detection as rp
from judge_interp.dataset_spec import DatasetSpec
from judge_interp.representationlm import RepresentationLM, to_npz_array
from judge_interp.row_detection import _prompt_groups

PROMPTS = {"full": ("relation_pair_detection", rp.build_items), "values": ("relation_pair_values", rp.build_values_items)}
# per prompt: the text before a slot's answer, given the pair, and the two candidate answers (true first)
SLOT_FORMAT = {"full": (lambda fa, fb: f"{fa}, {fb}:", (" true", " false")),
               "values": (lambda fa, fb: "", ("true", "false"))}
NEWLINE = "\n"
ANSWER_COLS = ("logit_true", "logit_false", "p_true", "cand_mass", "answer_true", "top_token")
TASK_PARAMS = {"relation_pair_answer": (
    "data_root", "model", "dataset_config", "split", "dtype", "device", "context_token_limit", "error_types",
    "rows_per_stratum", "subsets_path", "prompt", "decode_check_n", "decode_check_atol", "determinism_check_n",
    "n_free_generations", "free_generation_max_new_tokens",
)}


def response_text(prompt: str, order: list[tuple[str, str]], answers: list[bool]) -> str:
    """The full response the instructions ask for, given each pair's answer."""
    before, cands = SLOT_FORMAT[prompt]
    return "".join(f"{before(fa, fb)}{cands[0] if a else cands[1]}{NEWLINE}" for (fa, fb), a in zip(order, answers))


def parse_free(prompt: str, text: str, order: list[tuple[str, str]]) -> list[bool | None]:
    """The answers of a freely generated response, slot by slot, up to the first line not in the format (``None``)."""
    lines = text.split(NEWLINE)
    out: list[bool | None] = []
    for j, (fa, fb) in enumerate(order):
        line = lines[j].strip() if j < len(lines) else ""
        pat = rf"{re.escape(fa)}, {re.escape(fb)}: (true|false)" if prompt == "full" else r"(true|false)"
        m = re.fullmatch(pat, line)
        if m is None:
            out += [None] * (len(order) - j)
            break
        out.append(m.group(1) == "true")
    return out


class PairAnswerLM(RepresentationLM):
    """The prompt builder of ``RepresentationLM`` plus constrained decoding of the pair answers (see the module docstring)."""

    def __init__(self, *args, prompt: str, decode_check_atol: float, **kwargs):
        super().__init__(*args, layers=[0], **kwargs)   # layers are unused: nothing is read
        assert prompt in PROMPTS, prompt
        self.prompt = prompt
        self.decode_check_atol = float(decode_check_atol)
        if not self.llm.dispatched:   # nnsight loads the weights lazily (on the first trace); no trace runs here
            self.llm.dispatch()
        self.hf = self.llm._model
        assert self.hf.device.type != "meta", "model weights are not loaded"
        self.hf.eval()
        before, cands = SLOT_FORMAT[prompt]
        self.cand_ids = []
        for c in cands:
            ids = self.tokenizer.encode(c, add_special_tokens=False)
            assert len(ids) == 1, f"candidate {c!r} is {len(ids)} tokens"
            self.cand_ids.append(ids[0])
        nl = self.tokenizer.encode(NEWLINE, add_special_tokens=False)
        assert len(nl) == 1, "the newline is not one token"
        self.nl_id = nl[0]
        self._prefix_ids: list[int] | None = None
        self._kv: DynamicCache | None = None
        self.max_decode_check_diff: float | None = None

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False)) if text else []

    def _forward(self, ids: list[int], cache: DynamicCache) -> torch.Tensor:
        """Feed ``ids`` after the cached tokens; the float32 logits of the last position. The cache grows by ``ids``."""
        total = cache.get_seq_length() + len(ids)
        with torch.no_grad():
            out = self.hf(input_ids=torch.tensor([ids], device=self.hf.device), past_key_values=cache, use_cache=True,
                          attention_mask=torch.ones(1, total, dtype=torch.long, device=self.hf.device), logits_to_keep=1)
        return out.logits[0, -1].float()

    def _prefix_cache_for(self, prefix_ids: list[int]) -> DynamicCache:
        """The KV cache of the instructions + context prefix, recomputed only when it changes."""
        if self._prefix_ids == prefix_ids:
            assert self._kv.get_seq_length() == len(prefix_ids)
            return self._kv
        self._kv, self._prefix_ids = None, None
        cache = DynamicCache()
        self._forward(prefix_ids, cache)
        self._kv, self._prefix_ids = cache, list(prefix_ids)
        return cache

    def answer_row(self, item: dict) -> dict:
        """Constrained greedy answers for one row's pairs (``item`` as ``relation_pair_detection.build_items``).

        Returns:
            ``{logits: float32 [n, 2] (true, false), answers: [bool], cand_mass: float64 [n], top_token: [str],
            seq_ids: prompt + response tokens, positions: [int] (where each slot's logits are read in seq_ids)}``,
            pairs in shown order.
        """
        spans = item["spans"]
        order = [(s["field_a"], s["field_b"]) for s in spans]
        assert [s["pair_position"] for s in spans] == list(range(1, len(spans) + 1))
        input_ids, offsets, shift = self._build_prompt_with_offsets(item["instructions"], item["context"], item["query"])
        prefix_n = sum(1 for _, e in offsets if e <= shift)
        assert all(e <= shift or s >= shift for s, e in offsets), "a token straddles the start of the record"
        assert 0 < prefix_n < len(input_ids)
        cache = self._prefix_cache_for(input_ids[:prefix_n])
        before, _ = SLOT_FORMAT[self.prompt]
        pending = list(input_ids[prefix_n:])
        logits, answers, mass, top = [], [], [], []
        for fa, fb in order:
            pending += self._encode(before(fa, fb))
            z = self._forward(pending, cache)
            pair = z[self.cand_ids]
            logp = torch.log_softmax(z.double(), dim=-1)
            logits.append(pair.cpu().numpy())
            mass.append(float(torch.exp(torch.logsumexp(logp[self.cand_ids], dim=0))))
            top.append(self.tokenizer.decode([int(torch.argmax(z))]))
            a = bool(pair[0] >= pair[1])
            answers.append(a)
            pending =[self.cand_ids[0] if a else self.cand_ids[1], self.nl_id]
        cache.crop(prefix_n - cache.get_seq_length())   # back to the prefix (a negative length drops from the end)
        assert cache.get_seq_length() == prefix_n
        # the fed answer tokens are the canonical tokenization of the response
        fed: list[int] = []
        positions: list[int] = []
        for (fa, fb), a in zip(order, answers):
            fed += self._encode(before(fa, fb))
            positions.append(len(input_ids) + len(fed) - 1)   # the slot's logits are read at this token
            fed += [self.cand_ids[0] if a else self.cand_ids[1], self.nl_id]
        assert fed == self._encode(response_text(self.prompt, order, answers)), (
            f"{item['document_id']}: the fed answer tokens are not the response's canonical tokenization")
        return {"logits": np.stack(logits).astype(np.float32), "answers": answers, "cand_mass": np.asarray(mass),
                "top_token": top, "seq_ids": input_ids + fed, "positions": positions}

    def check_uncached(self, res: dict) -> float:
        """Max |P(true) cached - P(true) uncached| over a row's slots; asserts it is within ``decode_check_atol``."""
        ids = torch.tensor([res["seq_ids"]], device=self.hf.device)
        with torch.no_grad():
            h = self.hf.model(input_ids=ids).last_hidden_state[0, res["positions"]]
            z = self.hf.lm_head(h).float()[:, self.cand_ids].cpu().numpy()
        p_ref = 1.0 / (1.0 + np.exp(-(z[:, 0] - z[:, 1]).astype(np.float64)))
        lz = res["logits"].astype(np.float64)
        p = 1.0 / (1.0 + np.exp(-(lz[:, 0] - lz[:, 1])))
        diff = float(np.abs(p - p_ref).max())
        print(f"decode check: max|P(true) cached - uncached| = {diff:.4g}")
        assert diff <= self.decode_check_atol, f"cached decoding moves P(true) by {diff:.4g} > decode_check_atol {self.decode_check_atol}"
        self.max_decode_check_diff = diff if self.max_decode_check_diff is None else max(self.max_decode_check_diff, diff)
        return diff

    def free_generate(self, item: dict, max_new_tokens: int) -> str:
        """Unconstrained greedy response to the row's prompt (no cache sharing)."""
        ids = torch.tensor([self._build_prompt(item["instructions"], item["context"], item["query"])], device=self.hf.device)
        with torch.no_grad():
            out = self.hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                   do_sample=False, temperature=None, top_p=None, top_k=None,
                                   pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def collect(lm: PairAnswerLM, items: list[dict], p: dict, free_path: Path) -> tuple[dict, dict]:
    """Answer every row, with the decode / determinism / free-generation checks; the per-pair columns and check counts."""
    cols: dict[str, list] = {k: [] for k in (*rp.PAIR_META_KEYS, "doc_ids", *ANSWER_COLS)}
    checks = {"n_decode_checked": 0, "n_determinism_checked": 0, "n_free_generations": 0, "n_free_slots": 0,
              "n_free_slots_in_format": 0, "n_free_slots_agree": 0}
    t0 = time.time()
    with free_path.open("w", encoding="utf-8") as fh:
        for n, it in enumerate(items):
            res = lm.answer_row(it)
            if n < p["decode_check_n"]:
                lm.check_uncached(res)
                checks["n_decode_checked"] += 1
            if n < p["determinism_check_n"]:
                again = lm.answer_row(it)
                assert np.array_equal(again["logits"], res["logits"]), f"{it['document_id']}: rescoring gave different logits"
                checks["n_determinism_checked"] += 1
            order = [(s["field_a"], s["field_b"]) for s in it["spans"]]
            if n < p["n_free_generations"]:
                text = lm.free_generate(it, p["free_generation_max_new_tokens"])
                parsed = parse_free(lm.prompt, text, order)
                ok = [x for x in parsed if x is not None]
                checks["n_free_generations"] += 1
                checks["n_free_slots"] += len(order)
                checks["n_free_slots_in_format"] += len(ok)
                checks["n_free_slots_agree"] += sum(x == a for x, a in zip(ok, res["answers"]))
                fh.write(json.dumps({"document_id": it["document_id"], "row_ordinal": it["row_ordinal"], "text": text,
                                     "parsed": parsed, "constrained": res["answers"]}) + "\n")
            z = res["logits"].astype(np.float64)
            for j, s in enumerate(it["spans"]):
                for k in rp.PAIR_META_KEYS:
                    cols[k].append(s[k])
                cols["doc_ids"].append(it["document_id"])
                cols["logit_true"].append(float(z[j, 0]))
                cols["logit_false"].append(float(z[j, 1]))
                cols["p_true"].append(float(1.0 / (1.0 + np.exp(-(z[j, 0] - z[j, 1])))))
                cols["cand_mass"].append(float(res["cand_mass"][j]))
                cols["answer_true"].append(bool(res["answers"][j]))
                cols["top_token"].append(res["top_token"][j])
            if (n + 1) % 50 == 0 or n + 1 == len(items):
                print(f"{n + 1}/{len(items)} rows, {time.time() - t0:.0f}s", flush=True)
    out = {k: to_npz_array(v) for k, v in cols.items()}
    return out, checks


def compute_metrics(result: dict, checks: dict, lm: PairAnswerLM, spec: DatasetSpec) -> dict:
    """Counts and answer-format statistics (no scoring against the labels)."""
    valid, parent_valid = result["label_valid"].astype(bool), result["parent_valid"].astype(bool)
    m = {"n_spans": int(len(valid)), "n_prompts": int(len(_prompt_groups(result)[0])), "n_valid_spans": int(valid.sum()),
         "n_spans_corrupted_parent": int((~parent_valid).sum()), "n_valid_spans_corrupted_parent": int((valid & ~parent_valid).sum()),
         "frac_answer_true": float(result["answer_true"].mean()), "mean_cand_mass": float(result["cand_mass"].mean()),
         "min_cand_mass": float(result["cand_mass"].min()), "frac_top_token_is_candidate": float(np.isin(
             result["top_token"], [lm.tokenizer.decode([i]) for i in lm.cand_ids]).mean()),
         "decode_check_max_abs_diff_p_true": lm.max_decode_check_diff, **checks}
    for et in spec.error_types:
        m[f"n_spans_{et}"] = int((result["row_error_type"] == et).sum())
    return m


def run(cfg: dict, spec: DatasetSpec, run_dir: Path, repo_root: Path, model_cfg: None) -> dict:
    """Answer every selected row's pairs; write ``artifacts/pair_answers.npz`` and ``free_generations.jsonl``."""
    from transformers import AutoTokenizer

    assert model_cfg is None
    p, seed = cfg["params"], int(cfg["seed"])
    assert p["prompt"] in PROMPTS, f"prompt must be one of {sorted(PROMPTS)}, got {p['prompt']!r}"
    for k in ("decode_check_n", "determinism_check_n", "n_free_generations", "free_generation_max_new_tokens"):
        assert isinstance(p[k], int) and not isinstance(p[k], bool) and p[k] >= 0, (k, p[k])
    lm = PairAnswerLM(model_name=p["model"], device=p["device"], dtype=p["dtype"], verbose=True, prompt=p["prompt"],
                      decode_check_atol=p["decode_check_atol"])
    tokenizer = AutoTokenizer.from_pretrained(p["model"]) if p["context_token_limit"] is not None else None
    items = PROMPTS[p["prompt"]][1](spec, p, seed, repo_root, tokenizer)
    print(f"{cfg['id']}: {len(items)} row prompt(s), prompt={p['prompt']}, split={p['split']}")
    art = run_dir / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    result, checks = collect(lm, items, p, art / "free_generations.jsonl")
    rp.check_pair_invariants(result)
    np.savez_compressed(art / "pair_answers.npz", **result)
    return compute_metrics(result, checks, lm, spec)
