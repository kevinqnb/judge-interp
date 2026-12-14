"""Pack several sample units of one document into one judge record (several questions over one shared state).

Model-free. Used by ``clef`` and ``jev`` for the conditional relation task when ``max_questions_per_record`` > 1 or
``values_in_question`` is true: the document (and the instructions, with ``instruction_placement: state``) is then read once per
record, and each sample is one short question that carries its own entity values.

A unit going in has ``doc_id``, ``context_doc``, a ``record`` with one question ``"q"`` and a ``record["state"]`` that does not depend on
the sample (only on the document). A packed unit has ``doc_id``, ``context_doc``, ``members`` (the input units),
``member_index`` (their positions in the input list) and a ``record`` whose questions are ``q0, q1, ...`` in member order.
The keys are neutral on purpose: Clef writes a question's id into the prompt, and a sample id names its label.

Packing rule (deterministic): the units of a document, in input order, are placed first-fit into the document's records; a record
holds at most ``max_questions`` samples and, if ``distinct_key`` is not ``None``, at most one sample per value of that unit key
(``pair_id``: the invalid parent's subsets and its clean twin's never share a record, so a question cannot see its sibling's values).
With ``seed`` given, each document's units are first put in a seeded random order (``sub_seed(seed, "pack", doc_id)``), so which samples share a
record, and their order inside it, do not follow the samples file's order (which lists a pair's subsets together, smallest first);
with ``seed=None`` the file's order is kept.
"""
from __future__ import annotations

import random
from collections import defaultdict

from judge_interp.prompts import sub_seed


def n_members(unit: dict) -> int:
    """Samples a unit stands for: its members if packed, else 1."""
    return len(unit["members"]) if "members" in unit else 1


def pack_units(units: list[dict], max_questions: int, distinct_key: str | None, seed: int | None) -> list[dict]:
    """Pack ``units`` into per-document multi-question records (see the module docstring).

    Args:
        units: sample units (one question ``"q"`` each); within a document they must share one ``record["state"]``.
        max_questions: most questions in one record, >= 1.
        distinct_key: unit key whose value may occur at most once per record, or ``None``.
        seed: shuffle each document's units with this seed first (see the module docstring), or ``None`` for the input order.

    Returns:
        The packed units, documents in order of first appearance, records of a document in the order they were opened.

    Raises:
        AssertionError: a bad argument, a unit without the single question ``"q"``, or a document whose units' states differ.
    """
    assert isinstance(max_questions, int) and not isinstance(max_questions, bool) and max_questions >= 1, max_questions
    assert units, "no units to pack"
    by_doc: dict[str, list[int]] = defaultdict(list)
    for i, u in enumerate(units):
        assert list(u["record"]["questions"]) == ["q"], f"{u['record']['id']}: expected the single question 'q'"
        by_doc[u["doc_id"]].append(i)
    packed = []
    for doc, idxs in by_doc.items():
        if seed is not None:
            random.Random(sub_seed(seed, "pack", doc)).shuffle(idxs)
        chunks: list[dict] = []
        for i in idxs:
            key = None if distinct_key is None else units[i][distinct_key]
            for c in chunks:
                if len(c["idx"]) < max_questions and (key is None or key not in c["keys"]):
                    break
            else:
                c = {"idx": [], "keys": set()}
                chunks.append(c)
            c["idx"].append(i)
            c["keys"].add(key)
        for j, c in enumerate(chunks):
            members = [units[i] for i in c["idx"]]
            state = members[0]["record"]["state"]
            assert all(m["record"]["state"] == state for m in members), f"{doc}: the units do not share one state"
            assert all(m["context_doc"] == members[0]["context_doc"] for m in members), doc
            packed.append({
                "doc_id": doc, "context_doc": members[0]["context_doc"], "members": members, "member_index": c["idx"],
                "record": {"id": f"{doc}|pack{j}", "state": state,
                           "questions": {f"q{m}": u["record"]["questions"]["q"] for m, u in enumerate(members)}},
            })
    assert sorted(i for p in packed for i in p["member_index"]) == list(range(len(units))), "packing dropped or duplicated a unit"
    return packed


def unpack(units: list[dict], results: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split scored packed records back into one (unit, result) per sample, in the original input order.

    Args:
        units: packed units (``pack_units`` output, possibly with some records removed, e.g. over-length ones).
        results: one scorer result per packed unit: ``p_true`` ``[n_questions]``, ``n_tokens`` and, for Clef, ``logits`` ``[n_questions, 2]``.

    Returns:
        ``(member_units, member_results)``: a member's result has ``p_true`` of length 1, ``logits`` ``[1, 2]`` if present, and
        ``n_tokens`` = its record's input tokens (shared by the record's samples).
    """
    assert len(units) == len(results)
    rows = []
    for u, r in zip(units, results):
        assert len(r["p_true"]) == len(u["members"]) == len(u["record"]["questions"]), u["record"]["id"]
        for m, (i, member) in enumerate(zip(u["member_index"], u["members"])):
            res = {"p_true": r["p_true"][m:m + 1], "n_tokens": r["n_tokens"]}
            if "logits" in r:
                res["logits"] = r["logits"][m:m + 1]
            rows.append((i, member, res))
    rows.sort(key=lambda t: t[0])
    assert len({t[0] for t in rows}) == len(rows), "a sample was scored twice"
    return [t[1] for t in rows], [t[2] for t in rows]
