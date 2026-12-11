"""Shared machinery of the row-based detection tasks: one prompt per dataset row, hidden
states read at each entity's closing quote.

``entity_detection`` and ``relation_detection`` differ only in their instruction text (and
that relation needs a dataset with ``supports_relation``); everything else lives here:

1. ``build_items`` loads the spec's split file, draws a stratified subset of rows
   (``select_rows``), renders each row (``render_row``) and attaches a per-entity label
   from the row's ``field_errors``. The instruction text is passed in by the task.
2. ``RowDetectionLM.collect_rows`` runs one prefill pass per row and stores, per layer, the
   hidden state at the token covering each closing quote, in resumable per-document shards.
3. ``check_row_invariants`` and ``compute_metrics`` check label bookkeeping and summarise
   span counts. No verdict is read: the model is never asked to answer.

Rendering: only non-null fields are shown (a null field has no line). Every value is a JSON
string followed by one pad space before its closing quote, and the query ends with a newline.
The tokenizers (Qwen2.5, Llama-3.1) pre-tokenize punctuation plus following newlines as one unit,
so the pad, the closing quote and the newline become one token, ``READ_TOKEN`` (' "\\n'). The pad is
what keeps the value's last character out of it (without it, a value ending in ``)`` or ``.``
would be read at ``)"\\n`` etc.), so the read position carries no entity text. Every entity of every
prompt must be read at exactly this token; ``judge_row`` and ``compute_metrics`` assert it.

Labels are per entity: ``field_errors[field]`` is null for a correct entity and
``{"error_type", "source"}`` for a corrupted one. Null fields have no quote and no span.
Layers are whatever the config lists; no logits are materialised (``logits_to_keep=1``).
Field names, descriptions, error types and the file layout come from a ``DatasetSpec``
passed to every function.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from judge_interp import efficiency as eff
from judge_interp.dataset_spec import DatasetSpec
from judge_interp.prompts import load_context, load_split, render_query, shown_fields, sub_seed
from judge_interp.representationlm import RepresentationLM, to_npz_array

_SOURCE_SCOPES = ("other_document", "same_document")
_PAD = " "  # inserted before each closing quote; see the module docstring
READ_TOKEN = _PAD + '"\n'  # the one token every entity is read at: pad, closing quote and newline merged


# Span metadata columns, in shard order. All values are str / int / bool.
SPAN_META_KEYS = (
    "dataset", "row_ordinal", "line_index", "row_error_type", "row_k", "field", "field_position",
    "value", "label_valid", "field_error_type", "source_scope", "source_dataset", "source_field",
    "source_line_index", "exchanged_with", "pair_id", "cell", "patch_target", "parent_k",
)
# ``read_fields`` (a patched dataset's rows only): which spans of a patched row are read.
READ_FIELDS = ("all", "target_only")
# Error types whose same-document sources record the swap partner (``exchanged_with``).
_EXCHANGE_TYPES = ("cross_type", "cross_item")
# Per-span columns the model side adds.
# ``prompt_ordinal``: the span's prompt within its row: 0 for every span of a row prompt, the entity's index
# (0..n-1, in ``field_position`` order) when each entity has its own prompt (``one_entity_per_prompt``).
_MODEL_KEYS = ("token_index", "token_id", "token_n_chars", "prompt_n_tokens", "prompt_ordinal")
# Per-span columns of a run with one prompt per (document, field) group (``group_entities_by_field``) only:
# ``group_ordinal`` (the group's index within its document, in field order), ``entity_index`` (the span's unique
# entity's position in the group's order, 0-based) and ``group_size`` (unique entities in the group).
GROUP_KEYS = ("group_ordinal", "entity_index", "group_size")
# Per-row measurements of ``judge_row`` (see ``efficiency``); stored in each shard as ``eff_<key>``.
EFFICIENCY_KEYS = (
    "seconds_prompt", "seconds_trace", "seconds_readout", "seconds_cleanup",
    "prompt_n_tokens", "reused_n_tokens", "computed_n_tokens", "n_spans", "peak_alloc_bytes", "peak_reserved_bytes",
)


def row_index(row: dict, spec: DatasetSpec) -> int | None:
    """The row's index within its document, or ``None`` for a dataset with one row per document."""
    return None if spec.row_index_key is None else row[spec.row_index_key]


# ----------------------------------------------------------------------
# Rows: validation and labels


def check_row(row: dict, spec: DatasetSpec) -> None:
    """Assert that a row's label fields agree with each other.

    Args:
        row: a dataset row with ``valid``, ``error_type``, ``k``, ``num_invalid_fields``,
            ``invalid_fields``, ``field_errors`` and one key per field of ``spec``.
        spec: the dataset; selects the expected field list.

    Raises:
        AssertionError: the label fields disagree, a corrupted field has a null value,
            a ``source`` entry is malformed for its scope, or (ordered / paired datasets) the
            ``fields``, ``m`` or ``cell`` keys are missing or inconsistent.
    """
    fields = list(spec.fields)
    where = f"{row['document_id']!r}/{row_index(row, spec)}"
    shown = shown_fields(row, spec)
    if spec.ordered_fields:
        assert row["m"] == len(shown), f"{where}: m {row['m']!r} != {len(shown)} shown fields"
    if spec.pair_key is not None:
        assert isinstance(row[spec.pair_key], str) and isinstance(row["cell"], str), f"{where}: pair id / cell"
    fe = row["field_errors"]
    assert list(fe) == fields, f"{where}: field_errors keys {list(fe)} != {fields}"
    bad = [f for f in fields if fe[f] is not None]
    assert row["valid"] == (row["error_type"] is None), f"{where}: valid vs error_type"
    assert row["valid"] == (not bad), f"{where}: valid vs field_errors"
    assert row["k"] == row["num_invalid_fields"] == len(bad) == len(row["invalid_fields"]), where
    assert set(row["invalid_fields"]) == set(bad), f"{where}: invalid_fields vs field_errors"
    if not row["valid"]:
        assert row["error_type"] in spec.error_types, f"{where}: error_type {row['error_type']!r}"
    for f in fields:
        v = row[f]
        assert v is None or isinstance(v, str), f"{where}/{f}: non-str value {v!r}"
        e = fe[f]
        if e is None:
            continue
        assert v is not None, f"{where}/{f}: corrupted field has a null value"
        assert set(e) == {"error_type", "source"}, f"{where}/{f}: {sorted(e)}"
        assert e["error_type"] == row["error_type"], f"{where}/{f}: field vs row error_type"
        src = e["source"]
        assert src["scope"] in _SOURCE_SCOPES, f"{where}/{f}: scope {src['scope']!r}"
        assert isinstance(src.get("null_fill"), bool), f"{where}/{f}: source null_fill {src.get('null_fill')!r}"
        if src["scope"] == "same_document":
            need = {"scope", "null_fill", "dataset", "field", "line_index"}
            if row["error_type"] in _EXCHANGE_TYPES:
                need.add("exchanged_with")
            assert set(src) == need, f"{where}/{f}: source keys {sorted(src)}"
            assert isinstance(src["dataset"], str) and isinstance(src["field"], str), f"{where}/{f}"
        else:
            assert set(src) == {"scope", "null_fill"}, f"{where}/{f}: source keys {sorted(src)}"


def _source_columns(entry: dict | None) -> dict:
    """Flatten a ``field_errors`` entry's ``source`` into span metadata columns.

    Args:
        entry: ``field_errors[field]`` (``{"error_type", "source"}``), or ``None`` for a
            correct entity.

    Returns:
        Dict with ``source_scope``, ``source_dataset``, ``source_field``,
        ``source_line_index`` and ``exchanged_with``; ``""`` (``-1`` for the index)
        where the entry has no such value.
    """
    out = {"source_scope": "", "source_dataset": "", "source_field": "", "source_line_index": -1,
           "exchanged_with": ""}
    if entry is None:
        return out
    src = entry["source"]
    out["source_scope"] = src["scope"]
    if src["scope"] == "same_document":
        out["source_dataset"] = src["dataset"]
        out["source_field"] = src["field"]
        out["source_line_index"] = -1 if src["line_index"] is None else src["line_index"]
        if "exchanged_with" in src:
            out["exchanged_with"] = "" if src["exchanged_with"] is None else src["exchanged_with"]
    return out


# ----------------------------------------------------------------------
# Rendering


def render_row(row: dict, spec: DatasetSpec, numbered: bool) -> dict:
    """Render a row as the query text and locate each entity's closing quote.

    The text equals ``prompts.render_query`` (non-null fields only) with one pad space
    before each value's closing quote and a trailing newline (asserted line by line). If
    ``numbered``, each line is also prefixed ``(n) `` with n the 1-based position among the shown fields.

    Args:
        row: a dataset row; every field of ``spec`` must be a ``str`` or ``None``.
        spec: the dataset.
        numbered: prefix each line with its entity number.

    Returns:
        ``{"text": str, "spans": [(field, char_start, char_end), ...]}``: one span per
        non-null field in ``prompts.shown_fields`` order, covering exactly the closing ``"``
        (offsets into ``text``, exclusive end).
    """
    lines: list[str] = []
    spans: list[tuple[str, int, int]] = []
    offset = 0
    shown = shown_fields(row, spec)
    for n, f in enumerate(shown, start=1):
        v = row[f]
        assert isinstance(v, str), f"{f}: non-str value {v!r}"
        prefix = f"({n}) {f}: " if numbered else f"{f}: "
        encoded = json.dumps(v)[:-1] + _PAD + '"'
        lines.append(prefix + encoded)
        close = offset + len(prefix) + len(encoded) - 1
        spans.append((f, close, close + 1))
        offset += len(lines[-1]) + 1
    assert lines, "row with no non-null field"
    text = "\n".join(lines) + "\n"

    base = render_query(row, spec).split("\n")
    assert len(base) == len(lines), "render_row diverged from prompts.render_query"
    for n, (f, b, mine) in enumerate(zip(shown, base, lines), start=1):
        assert mine == (f"({n}) " if numbered else "") + b[:-1] + _PAD + '"', f"{f}: render_row diverged from prompts.render_query"
    for f, a, b in spans:
        assert text[a:b] == '"', f"{f}: span does not cover a closing quote"
    return {"text": text, "spans": spans}


# ----------------------------------------------------------------------
# Item building


def _stratum(row: dict, spec: DatasetSpec) -> str:
    """Stratum name of a row: its ``cell`` for a paired dataset, else ``"valid"`` or its error type."""
    if spec.pair_key is not None:
        return row["cell"]
    return "valid" if row["valid"] else row["error_type"]


def _sort_key(row: dict, spec: DatasetSpec) -> tuple:
    """Total order of rows: document, index within it, stratum, k (then sample id for a paired dataset)."""
    idx = row_index(row, spec)
    key = (row["document_id"], -1 if idx is None else idx, _stratum(row, spec), row["k"], row.get("patch_target") or "")
    return key if spec.pair_key is None else (*key, row["sample_id"])


def select_rows(rows: list[dict], spec: DatasetSpec, split: str, rows_per_stratum: dict, seed: int) -> list[dict]:
    """Draw a stratified subset of rows.

    Strata are ``"valid"`` plus each error type present in ``rows`` (a patched row -- one with a ``patch_target`` --
    is not drawn on its own: it comes with its parent row); for a paired dataset
    (``spec.pair_key``) they are the ``cell`` values present, and the draw is by pair: a
    count is a number of pairs, and both rows of a drawn pair are kept.

    Args:
        rows: rows from ``prompts.load_split``.
        spec: the dataset; its ``name`` seeds the per-stratum draw.
        split: ``"train"`` or ``"test"``; seeds the per-stratum draw.
        rows_per_stratum: stratum name -> number of rows (pairs) to draw (``None`` takes all);
            keys must equal the strata present exactly.
        seed: run seed.

    Returns:
        The drawn rows, in ``_sort_key`` order.

    Raises:
        ValueError: key mismatch, a count that is not ``None`` or an int >= 1, or a
            stratum smaller than its requested count.
    """
    units: dict[str, list[list[dict]]] = {}   # stratum -> draw units (a row + its patched rows, or the two rows of a pair)
    if spec.pair_key is None:
        patched: dict[tuple, list[dict]] = {}   # parent (document, error type, k) -> its patched rows: drawn with it
        for r in rows:
            if r.get("patch_target") is not None:
                patched.setdefault((r["document_id"], r["error_type"], r["parent_k"]), []).append(r)
        for r in rows:
            if r.get("patch_target") is None:
                units.setdefault(_stratum(r, spec), []).append([r, *patched.pop((r["document_id"], r["error_type"], r["k"]), [])])
        assert not patched, f"patched rows without a parent row: {sorted(patched)[:3]}"
    else:
        pairs: dict[str, list[dict]] = {}
        for r in rows:
            pairs.setdefault(r[spec.pair_key], []).append(r)
        for pid, members in pairs.items():
            assert sorted(m["valid"] for m in members) == [False, True], f"pair {pid!r} is not one invalid + one valid row"
            assert members[0]["cell"] == members[1]["cell"], f"pair {pid!r} spans two cells"
            units.setdefault(members[0]["cell"], []).append(sorted(members, key=lambda m: _sort_key(m, spec)))
    strata = sorted(units)
    if sorted(rows_per_stratum) != strata:
        raise ValueError(f"rows_per_stratum keys {sorted(rows_per_stratum)} != strata present {strata}")
    chosen: list[dict] = []
    for s in strata:
        pool = sorted(units[s], key=lambda u: _sort_key(u[0], spec))   # a unit's first row is the original row
        n = rows_per_stratum[s]
        if n is None:
            chosen.extend(r for u in pool for r in u)
            continue
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError(f"rows_per_stratum[{s!r}] must be null or an int >= 1, got {n!r}")
        if n > len(pool):
            raise ValueError(f"stratum {s!r}: {n} rows requested but only {len(pool)} available")
        chosen.extend(r for u in random.Random(sub_seed(seed, spec.name, split, s)).sample(pool, n) for r in u)
    return sorted(chosen, key=lambda r: _sort_key(r, spec))


def build_items(spec: DatasetSpec, params: dict, seed: int, repo_root: Path, tokenizer, instructions: str, numbered: bool,
                one_entity_per_prompt: bool) -> list[dict]:
    """Build one ``RowDetectionLM.collect_rows`` item per selected row.

    Args:
        spec: the dataset.
        params: config ``params`` with ``data_root``, ``split``, ``error_types``,
            ``rows_per_stratum`` and ``context_token_limit``.
        seed: run seed for the stratified draw.
        repo_root: directory that ``params["data_root"]`` is relative to.
        tokenizer: HF tokenizer used to enforce ``context_token_limit``; must be given
            (not ``None``) if and only if the limit is not ``None``.
        instructions: the ``## INSTRUCTIONS:`` text, identical for every item.
        numbered: render each entity line with an ``(n) `` prefix (see ``render_row``).
        one_entity_per_prompt: give every entity its own prompt. Each item then also has ``entity_queries``, one
            query per span (the entity's own line, ``numbered`` must be False), and the span offsets are relative to
            that query; ``query`` is the row's whole rendering, kept for reference and not judged.

    Returns:
        Items ordered by ``select_rows``: ``document_id``, ``row_ordinal`` (0-based
        within the document), ``instructions``, ``context``, ``query`` and ``spans``
        (one dict per non-null field with ``char_start``, ``char_end`` and every key
        of ``SPAN_META_KEYS``; only the target's for a patched row if ``params["read_fields"]`` is
        ``"target_only"``). ``params["read_fields"]`` is required iff the row file has patched rows.

    Raises:
        ValueError: tokenizer/limit mismatch, or a context
            longer than ``context_token_limit`` tokens.
    """
    assert isinstance(one_entity_per_prompt, bool), f"one_entity_per_prompt must be a bool, got {one_entity_per_prompt!r}"
    assert not (one_entity_per_prompt and numbered), "an entity alone in its prompt has no number: numbered must be False"
    data_root = repo_root / params["data_root"]
    split = params["split"]
    limit = params["context_token_limit"]
    if (limit is None) != (tokenizer is None):
        raise ValueError("tokenizer must be given iff context_token_limit is not null")

    rows = load_split(data_root, spec, split, params["error_types"])
    for r in rows:
        check_row(r, spec)
    patched_file = {"patch_target" in r for r in rows}
    assert len(patched_file) == 1, "some rows carry patch_target and some do not"
    patched_file = patched_file.pop()
    assert patched_file == ("read_fields" in params), "params.read_fields is required iff the row file has patched rows"
    read_fields = params["read_fields"] if patched_file else None
    assert read_fields in (None, *READ_FIELDS), f"read_fields must be one of {READ_FIELDS}, got {read_fields!r}"
    selected = select_rows(rows, spec, split, params["rows_per_stratum"], seed)

    contexts: dict[str, str] = {}
    items: list[dict] = []
    ordinal: dict[str, int] = {}
    for r in selected:
        doc_id = r["document_id"]
        if doc_id not in contexts:
            text = load_context(data_root, spec, doc_id)
            if limit is not None:
                n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
                if n_tokens > limit:
                    raise ValueError(
                        f"context for {doc_id!r} is {n_tokens} tokens > context_token_limit {limit}"
                    )
            contexts[doc_id] = text
        j = ordinal.get(doc_id, 0)
        ordinal[doc_id] = j + 1
        rendered = render_row(r, spec, numbered)
        spans = []
        entity_queries = []
        target = r["patch_target"] if patched_file else None
        line_start = 0
        lines = rendered["text"].split("\n")[:-1]
        assert len(lines) == len(rendered["spans"]), "render_row: lines != spans"
        for pos, ((f, c0, c1), line) in enumerate(zip(rendered["spans"], lines), start=1):
            this_start = line_start
            line_start += len(line) + 1
            if target is not None and read_fields == "target_only" and f != target:
                continue
            entry = r["field_errors"][f]
            if one_entity_per_prompt:
                # the entity's own line (it ends with the newline that is part of the read token); offsets relative to it
                assert rendered["text"][this_start:this_start + len(line)] == line and c0 - this_start < len(line)
                entity_queries.append(line + "\n")
            spans.append({
                "char_start": c0 - this_start if one_entity_per_prompt else c0,
                "char_end": c1 - this_start if one_entity_per_prompt else c1,
                "dataset": spec.name,
                "row_ordinal": j,
                "line_index": -1 if row_index(r, spec) is None else row_index(r, spec),
                "row_error_type": "" if r["valid"] else r["error_type"],
                "row_k": r["k"],
                "field": f,
                "field_position": pos,
                "value": r[f],
                "label_valid": entry is None,
                "field_error_type": "" if entry is None else entry["error_type"],
                **_source_columns(entry),
                "patch_target": target or "",
                "parent_k": r["parent_k"] if patched_file else r["k"],
                "pair_id": "" if spec.pair_key is None else r[spec.pair_key],
                "cell": "" if spec.pair_key is None else r["cell"],
            })
        assert spans, f"{doc_id!r}: row with no non-null field"
        assert target is None or any(sp["field"] == target for sp in spans), f"{doc_id!r}: no span for patch target {target!r}"
        item = {
            "document_id": doc_id,
            "row_ordinal": j,
            "instructions": instructions,
            "context": contexts[doc_id],
            "query": rendered["text"],
            "spans": spans,
        }
        if one_entity_per_prompt:
            assert len(entity_queries) == len(spans)
            for q, sp in zip(entity_queries, spans):
                assert q[sp["char_start"]:sp["char_end"]] == '"' and q.endswith('"\n') and q.count("\n") == 1, q
            item["entity_queries"] = entity_queries
        items.append(item)
    assert len(items) == len(selected), "row count changed while building items"
    return items


# ``entity_order`` of ``group_items``: the order of a group's entities in its prompt.
ENTITY_ORDERS = ("shuffled", "reversed")


def group_items(row_items: list[dict], spec: DatasetSpec, split: str, seed: int, entity_order: str, instructions: str) -> list[dict]:
    """Regroup row items into one item per ``(document, field)``: all the document's unique entities of one field in one prompt.

    The group of a field is the set of distinct values (raw string equality) that the field takes over the selected
    rows of the document (so it does not depend on which row a span belongs to). A row item's spans are re-pointed at
    their entity's line in the group's query; the model reads each unique entity once and the read is broadcast to
    every span with that value (``RowDetectionLM._judge_document_rows``).

    Order: the distinct values are sorted, shuffled by ``random.Random(sub_seed(seed, dataset, split, document, field,
    "entity_order"))``, and for ``entity_order == "reversed"`` then reversed (so the control is the exact reverse of
    ``"shuffled"``). Lines are numbered ``(n) field: value`` from 1 in that order.

    Args:
        row_items: ``build_items`` output (``numbered=False``, ``one_entity_per_prompt=False``) with their ``query``.
        spec: the dataset.
        split: ``"train"`` or ``"test"`` (seeds the order).
        seed: run seed.
        entity_order: one of ``ENTITY_ORDERS``.
        instructions: the group instruction text (replaces the row items').

    Returns:
        One item per group, ordered by document then ``spec.fields``: ``document_id``, ``row_ordinal`` (the group's
        index within its document, 0-based), ``instructions``, ``context``, ``query`` (the group's lines), ``spans``
        (every row span of the group, in ``(row_ordinal, field_position)`` order, with its own ``row_ordinal`` and
        metadata, ``char_start`` / ``char_end`` at its entity's closing quote), ``entity_spans`` (one
        ``{"char_start", "char_end"}`` per unique entity, in order) and ``span_entity`` (per span, its entity's index).

    Raises:
        AssertionError: a row's rendered line disagrees with the group's rendering of the same entity, a span is lost
            or duplicated, or the row items are not in ``row_ordinal`` order within a document.
    """
    assert entity_order in ENTITY_ORDERS, f"entity_order must be one of {ENTITY_ORDERS}, got {entity_order!r}"
    by_doc: dict[str, list[dict]] = {}
    for it in row_items:
        by_doc.setdefault(it["document_id"], []).append(it)
    out: list[dict] = []
    for doc_id, doc_rows in by_doc.items():
        assert [it["row_ordinal"] for it in doc_rows] == list(range(len(doc_rows))), f"{doc_id!r}: row items not in row_ordinal order"
        assert len({it["context"] for it in doc_rows}) == 1
        n_spans_doc = 0
        g = 0
        for field in spec.fields:
            members = []   # (row item, span) of this field, in (row_ordinal, field_position) order
            for it in doc_rows:
                lines = it["query"].split("\n")
                for sp in it["spans"]:
                    if sp["field"] == field:
                        members.append((it, sp, lines[sp["field_position"] - 1]))
            if not members:
                continue
            values = sorted({sp["value"] for _, sp, _ in members})
            random.Random(sub_seed(seed, spec.name, split, doc_id, field, "entity_order")).shuffle(values)
            if entity_order == "reversed":
                values.reverse()
            lines, entity_spans, line_of = [], [], {}
            offset = 0
            for n, v in enumerate(values, start=1):
                assert isinstance(v, str), f"{doc_id!r}/{field}: non-str value {v!r}"
                encoded = json.dumps(v)[:-1] + _PAD + '"'
                line = f"({n}) {field}: {encoded}"
                close = offset + len(line) - 1
                entity_spans.append({"char_start": close, "char_end": close + 1})
                lines.append(line)
                line_of[v] = f"{field}: {encoded}"
                offset += len(line) + 1
            query = "\n".join(lines) + "\n"
            for e in entity_spans:
                assert query[e["char_start"]:e["char_end"]] == '"' and query[e["char_end"]] == "\n"
            spans, span_entity = [], []
            for it, sp, row_line in members:
                assert row_line == line_of[sp["value"]], f"{doc_id!r}/{field}: the row's line {row_line!r} != the group's rendering"
                e = values.index(sp["value"])
                spans.append({**sp, "char_start": entity_spans[e]["char_start"], "char_end": entity_spans[e]["char_end"]})
                span_entity.append(e)
            assert set(span_entity) == set(range(len(values))), f"{doc_id!r}/{field}: an entity has no span"
            n_spans_doc += len(spans)
            out.append({
                "document_id": doc_id, "row_ordinal": g, "instructions": instructions, "context": doc_rows[0]["context"],
                "query": query, "spans": spans, "entity_spans": entity_spans, "span_entity": span_entity,
            })
            g += 1
        assert n_spans_doc == sum(len(it["spans"]) for it in doc_rows), f"{doc_id!r}: spans lost or duplicated by grouping"
    assert sum(len(it["spans"]) for it in out) == sum(len(it["spans"]) for it in row_items)
    return out




# ----------------------------------------------------------------------
# Model side


class RowDetectionLM(RepresentationLM):
    """``RepresentationLM`` that reads hidden states at each entity's closing quote.

    Every ``judge_row`` is measured (``efficiency``). nnsight loads the weights lazily, on the
    first trace, so construction excludes the load and no weights are on the device yet:
    ``verify_seconds`` (the first trace, when ``verify_read_point`` is on) carries the load, and
    ``weights_bytes`` is read at the end of ``collect_rows``.

    A task whose spans are not one entity each (``relation_pair_detection``) overrides
    ``span_meta_keys``, ``check_invariants`` and ``compute_metrics``; one that renders its spans differently
    (``relation_pair_values``) overrides ``read_token``, the token every span must resolve to.
    """

    span_meta_keys: tuple[str, ...] = SPAN_META_KEYS
    read_token: str = READ_TOKEN

    def check_invariants(self, result: dict) -> None:
        """Label bookkeeping of the aggregated spans (``check_row_invariants``)."""
        check_row_invariants(result)

    def compute_metrics(self, result: dict, spec: DatasetSpec) -> dict:
        """The run's flat metrics (``compute_metrics``)."""
        return compute_metrics(result, spec)

    def __init__(self, *args, prefix_cache: bool, prefix_cache_check_n: int, prefix_cache_rtol: float, **kwargs):
        if not isinstance(prefix_cache, bool):
            raise ValueError(f"prefix_cache must be a bool, got {prefix_cache!r}")
        if not (isinstance(prefix_cache_check_n, int) and not isinstance(prefix_cache_check_n, bool) and prefix_cache_check_n >= 0):
            raise ValueError(f"prefix_cache_check_n must be a non-negative int, got {prefix_cache_check_n!r}")
        if not (isinstance(prefix_cache_rtol, (int, float)) and not isinstance(prefix_cache_rtol, bool) and prefix_cache_rtol >= 0):
            raise ValueError(f"prefix_cache_rtol must be a non-negative number, got {prefix_cache_rtol!r}")
        if prefix_cache_check_n > 0 and not prefix_cache:
            raise ValueError("prefix_cache_check_n > 0 needs prefix_cache: there is nothing to compare")
        super().__init__(*args, **kwargs)
        self.read_token, self.read_char_offset = self.resolve_read_token(self.tokenizer)
        self.prefix_cache, self.prefix_cache_check_n, self.prefix_cache_rtol = prefix_cache, prefix_cache_check_n, prefix_cache_rtol
        self.meter = eff.Meter(self.device)
        self.weights_bytes = None   # set at the end of collect_rows
        self.verify_seconds = None  # first-trace time (weight load + verify_read_point); None if verify_read_point is off
        self.shard_write_seconds: list[float] = []  # this process only; a resumed shard's write is not re-measured
        self._prefix_ids: list[int] | None = None   # token ids of the prefix held in ``_kv``
        self._kv: DynamicCache | None = None        # KV of ``_prefix_ids`` (instructions + context); never holds more
        self.n_prefix_checked = 0                   # rows compared against an uncached forward
        self.prefix_cache_max_rel_diff: float | None = None  # largest per-layer max|cached - uncached| / max|uncached| over the checked rows (recorded, NOT gated)
        self.prefix_cache_max_span_l2: float | None = None   # largest per-span ||cached - uncached|| / ||uncached|| over the checked rows and layers (the gated metric)

    @classmethod
    def resolve_read_token(cls, tokenizer) -> tuple[str, int]:
        """The token each entity is read at, and its character offset from the closing quote.

        A subclass that overrides ``read_token`` (the pair task) keeps its own token, read at the quote.
        Otherwise ``READ_TOKEN`` (' "\\n') must tokenize either to one token (Llama, Qwen: read there,
        offset 0) or to ``' "'`` + ``'\\n'`` (Gemma-4: read at the newline token, offset 1, the character
        after the closing quote). Any other split is an error.

        Args:
            tokenizer: the model's tokenizer.

        Returns:
            ``(read_token, read_char_offset)``.

        Raises:
            AssertionError: ``READ_TOKEN`` tokenizes in neither way.
        """
        if cls.read_token != READ_TOKEN:
            return cls.read_token, 0
        pieces = [tokenizer.decode([i]) for i in tokenizer(READ_TOKEN, add_special_tokens=False)["input_ids"]]
        if pieces == [READ_TOKEN]:
            return READ_TOKEN, 0
        assert pieces == [_PAD + '"', "\n"], f"READ_TOKEN {READ_TOKEN!r} tokenizes to {pieces!r}: no read point defined for this tokenizer"
        return "\n", 1

    def _trace_reads(self, input_ids: list[int], positions: list[int], cache: DynamicCache | None) -> dict[int, "torch.Tensor"]:
        """One forward pass; the hidden state at ``positions`` of ``input_ids`` for every layer.

        Args:
            input_ids: the tokens fed to the model: the whole prompt, or with ``cache`` only what follows the cached prefix.
            positions: indices into ``input_ids`` (not into the whole prompt) to read.
            cache: KV of the prefix preceding ``input_ids``, or ``None`` for the whole prompt. The forward
                appends ``input_ids`` to it; the caller crops it back.

        Returns:
            ``{layer: float32 [len(positions), hidden]}`` saved tensors (valid after the call).
        """
        idx = torch.tensor(positions, dtype=torch.long)
        kv = {}
        if cache is not None:
            # The explicit all-ones mask is required: without it transformers' packed-sequence detection reads the
            # suffix's position_ids (which start at the prefix length) as a new sequence and masks the cached
            # prefix out, silently (reads move by about the signal's size).
            total = cache.get_seq_length() + len(input_ids)
            kv = {"past_key_values": cache, "use_cache": True, "attention_mask": torch.ones(1, total, dtype=torch.long)}
        saved: dict[int, "torch.Tensor"] = {}
        with torch.no_grad(), self.llm.trace(input_ids, logits_to_keep=1, **kv):
            for layer in self.layers:
                h = self._read_point(layer)
                seq = h[0] if h.ndim == 3 else h
                saved[layer] = seq[idx, :].detach().to(torch.float32).save()
        return saved

    def _prefix_cache_for(self, prefix_ids: list[int]) -> tuple[DynamicCache, int]:
        """The KV cache of ``prefix_ids``, computed only if it is not the one held.

        Args:
            prefix_ids: the prompt's tokens before the extracted record.

        Returns:
            ``(cache, reused)``: the cache, holding exactly ``prefix_ids``, and the number of tokens
            reused (``len(prefix_ids)`` on a hit, 0 when it had to be computed).
        """
        if self._prefix_ids == prefix_ids:
            assert self._kv.get_seq_length() == len(prefix_ids)
            return self._kv, len(prefix_ids)
        self._kv, self._prefix_ids = None, None   # free the old prefix before building the next
        cache = DynamicCache()
        with torch.no_grad(), self.llm.trace(prefix_ids, past_key_values=cache, use_cache=True, logits_to_keep=1):
            pass
        assert cache.get_seq_length() == len(prefix_ids), (cache.get_seq_length(), len(prefix_ids))
        self._kv, self._prefix_ids = cache, list(prefix_ids)
        return cache, 0

    def judge_row(self, instructions: str, context: str, query: str, spans: list[dict]) -> dict:
        """Run one prefill pass and read the hidden state at each closing quote.

        Args:
            instructions: the ``## INSTRUCTIONS:`` text.
            context: the ``## CONTEXT:`` text.
            query: the ``## EXTRACTED RECORD:`` text; ``spans`` offsets are relative to it.
            spans: dicts with one-character ``char_start`` / ``char_end`` covering a
                closing quote in ``query``.

        Returns:
            Dict with ``representations`` (``{layer: float32 [n_spans, hidden]}``),
            ``token_index``, ``token_id`` and ``token_n_chars`` (each ``[n_spans]``),
            ``prompt_n_tokens`` and ``efficiency`` (see ``EFFICIENCY_KEYS``). Every ``token_id`` is
            that of ``self.read_token``.

        Raises:
            ValueError: ``spans`` is empty or the prompt exceeds
                ``max_position_embeddings``.
        """
        if not spans:
            raise ValueError("spans is empty")
        t0 = self.meter.now()
        input_ids, offsets, shift = self._build_prompt_with_offsets(instructions, context, query)
        prompt_n_tokens = len(input_ids)
        if prompt_n_tokens > self.max_position_embeddings:
            raise ValueError(
                f"prompt is {prompt_n_tokens} tokens > max_position_embeddings "
                f"{self.max_position_embeddings}; truncation would cut into the "
                "query, not spare context -- fix the input rather than truncate."
            )

        token_index: list[int] = []
        token_id: list[int] = []
        n_chars: list[int] = []
        for n_span, span in enumerate(spans):
            assert span["char_end"] - span["char_start"] == 1, "a span must be exactly one character"
            pos = shift + span["char_start"] + self.read_char_offset
            idx = self._last_token_covering(offsets, pos)
            s, e = offsets[idx]
            assert s <= pos < e
            # The context may contain the same strings; the read must be in the query.
            assert shift <= s < shift + len(query), (
                f"span {n_span}: token {idx} starts outside the EXTRACTED RECORD block"
            )
            tid = int(input_ids[idx])
            assert self.tokenizer.decode([tid]) == self.read_token, (
                f"span {n_span}: read token {idx} is {self.tokenizer.decode([tid])!r}, expected {self.read_token!r}"
            )
            token_index.append(idx)
            token_id.append(tid)
            n_chars.append(e - s)
        assert len(set(token_index)) == len(token_index), "two quotes resolved to the same token"
        prefix_n = 0
        if self.prefix_cache:
            # The prefix is every token before the record. The split must fall between tokens, and every read
            # must be in the suffix; the model is causal, so the prefix's KV does not depend on the record.
            prefix_n = sum(1 for _, e in offsets if e <= shift)
            assert all(e <= shift or s >= shift for s, e in offsets), "a token straddles the start of the record"
            assert 0 < prefix_n <= min(token_index), (prefix_n, min(token_index))

        t1 = self.meter.now()
        self.meter.reset_peaks()
        if self.prefix_cache:
            cache, reused = self._prefix_cache_for(input_ids[:prefix_n])
            saved = self._trace_reads(input_ids[prefix_n:], [i - prefix_n for i in token_index], cache)
            cache.crop(-(len(input_ids) - prefix_n))   # drop the suffix; a positive length is deprecated
            assert cache.get_seq_length() == prefix_n, (cache.get_seq_length(), prefix_n)
        else:
            reused = 0
            saved = self._trace_reads(input_ids, token_index, None)
        t2 = self.meter.now()

        representations = {
            layer: np.asarray(t.cpu().numpy(), dtype=np.float32) for layer, t in saved.items()
        }
        n_spans = len(spans)
        for layer, arr in representations.items():
            assert arr.shape == (n_spans, self.hidden_size), (layer, arr.shape)
            assert np.isfinite(arr).all(), f"non-finite representation at layer {layer}"
        t3 = self.meter.now()
        peaks = self.meter.peaks()

        del saved
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        t4 = self.meter.now()
        efficiency = {
            "seconds_prompt": t1 - t0,       # tokenization, offsets, read-position resolution (CPU)
            "seconds_trace": t2 - t1,        # forward pass + in-trace gather/cast/save of the read layers
            "seconds_readout": t3 - t2,      # device-to-host copy and finiteness checks
            "seconds_cleanup": t4 - t3,      # empty_cache + gc, run after every row
            "prompt_n_tokens": prompt_n_tokens,
            "reused_n_tokens": reused,                    # prefix tokens served from the KV cache
            "computed_n_tokens": prompt_n_tokens - reused,  # tokens actually run through the model
            "n_spans": n_spans,
            **peaks,
        }
        assert set(efficiency) == set(EFFICIENCY_KEYS), sorted(efficiency)
        if self.n_prefix_checked < self.prefix_cache_check_n:
            self._check_against_uncached(input_ids, token_index, representations)
        return {
            "efficiency": efficiency,
            "representations": representations,
            "token_index": np.asarray(token_index, dtype=np.int64),
            "token_id": np.asarray(token_id, dtype=np.int64),
            "token_n_chars": np.asarray(n_chars, dtype=np.int64),
            "prompt_n_tokens": prompt_n_tokens,
        }

    def _check_against_uncached(self, input_ids: list[int], token_index: list[int], cached: dict[int, np.ndarray]) -> None:
        """Require the cached reads of a row to match an uncached forward of the whole prompt.

        Args:
            input_ids: the whole prompt.
            token_index: the read positions in it.
            cached: the row's representations as read with the prefix cache.

        Raises:
            AssertionError: some span's read differs by more than ``prefix_cache_rtol`` in relative L2 norm, ``||cached - uncached|| /
                ||uncached||``, at some layer. (Until 2026-12-10 the gate was max|cached - uncached| / max|uncached| over the layer; one
                large-activation channel in the post-norm layer made it exceed bf16 noise: see the 2026-12-10 gemma12b diagnostic.)
        """
        ref = self._trace_reads(input_ids, token_index, None)
        worst_max_abs, worst_l2 = 0.0, 0.0
        for layer in self.layers:
            r = np.asarray(ref[layer].cpu().numpy(), dtype=np.float32)
            c = cached[layer]
            assert r.shape == c.shape and r.ndim == 2, (layer, r.shape, c.shape)
            scale = float(np.abs(r).max())
            assert scale > 0, f"layer {layer}: uncached reads are all zero, a relative comparison is meaningless"
            norms = np.linalg.norm(r, axis=1)
            assert (norms > 0).all(), f"layer {layer}: an uncached read is all zero, a per-span relative L2 is meaningless"
            diff = float(np.abs(r - c).max())
            max_abs = diff / scale                                   # recorded, not gated: dominated by one large-activation channel
            l2 = float((np.linalg.norm(r - c, axis=1) / norms).max())  # gated: worst span's ||cached - uncached|| / ||uncached||
            print(f"prefix_cache check: layer {layer:>2d} max|cached - uncached| = {diff:.4g}, max|uncached| = {scale:.4g}, max-abs relative = {max_abs:.4g}, worst per-span relative L2 = {l2:.4g}")
            assert l2 <= self.prefix_cache_rtol, (
                f"prefix cache changes layer {layer} reads by a per-span relative L2 of {l2:.4g} > prefix_cache_rtol {self.prefix_cache_rtol} (max-abs relative {max_abs:.4g})"
            )
            worst_max_abs, worst_l2 = max(worst_max_abs, max_abs), max(worst_l2, l2)
        self.n_prefix_checked += 1
        self.prefix_cache_max_rel_diff = worst_max_abs if self.prefix_cache_max_rel_diff is None else max(self.prefix_cache_max_rel_diff, worst_max_abs)
        self.prefix_cache_max_span_l2 = worst_l2 if self.prefix_cache_max_span_l2 is None else max(self.prefix_cache_max_span_l2, worst_l2)

    def _item_fingerprint(self, it: dict) -> str:
        """Hash of everything that determines an item's stored rows.

        Args:
            it: an item from ``build_items``.

        Returns:
            Hex digest over model name, ``prefix_cache``, instructions, context and query (an item with
            ``entity_queries``: those, after a marker).
        """
        h = hashlib.sha256()
        # an entity-per-prompt item hashes its entity queries (and a marker) instead of the row's whole query
        parts = (self.model_name, f"prefix_cache={self.prefix_cache}", it["instructions"], it["context"], it["query"])
        if "entity_queries" in it:
            parts = (*parts[:4], "one_entity_per_prompt", *it["entity_queries"])
        if "entity_spans" in it:   # the query holds the order; the span -> entity map decides what is stored
            parts = (*parts[:4], "group_entities_by_field", json.dumps([(sp["row_ordinal"], sp["field_position"], e) for sp, e in zip(it["spans"], it["span_entity"])]))
        for part in parts:
            h.update(part.encode())
            h.update(b"\x00")
        return h.hexdigest()

    def collect_rows(self, items: list[dict], cache_dir: str | Path, verify_read_point: bool) -> dict:
        """Run every item and aggregate the spans, with one resumable shard per document.

        A cached shard is reused only if its item fingerprints and span count match.

        Args:
            items: output of ``build_items``; each document's ``row_ordinal`` values
                must be 0..n-1 in order.
            cache_dir: directory for the ``<document_id>.npz`` shards (created if missing).
            verify_read_point: run ``verify_read_point`` on the first item first.

        Returns:
            Parallel arrays with one entry per span, ordered by ``(document_id,
            row_ordinal, field_position)``: ``representations`` (``{layer: float32
            [n, hidden]}``), ``layers``, ``doc_ids``, the model columns, and every key
            of ``SPAN_META_KEYS``.

        Raises:
            ValueError: ``items`` is empty.
        """
        if not items:
            raise ValueError("items is empty")
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        by_doc: dict[str, list[dict]] = {}
        for it in items:
            by_doc.setdefault(it["document_id"], []).append(it)
        for doc_id, doc_items in by_doc.items():
            assert [it["row_ordinal"] for it in doc_items] == list(range(len(doc_items))), (
                f"{doc_id!r}: items are not row_ordinal 0..n-1 in order"
            )
            for it in doc_items:
                assert it["spans"], f"{doc_id!r}: item with no spans"
                for sp in it["spans"]:
                    assert set(sp) == {"char_start", "char_end", *self.span_meta_keys}, sorted(sp)
                if "entity_queries" in it:
                    assert len(it["entity_queries"]) == len(it["spans"]), f"{doc_id!r}: entity_queries != spans"
                if "entity_spans" in it:
                    assert len(it["span_entity"]) == len(it["spans"]) and set(it["span_entity"]) == set(range(len(it["entity_spans"]))), f"{doc_id!r}: span_entity"
                    assert not ("entity_queries" in it), "an item cannot be both one-entity-per-prompt and a group"
        assert len({("entity_queries" in it, "entity_spans" in it) for it in items}) == 1, "items are of mixed prompt units (row / entity / group)"

        self.n_shards_resumed = 0
        if verify_read_point:
            first = items[0]
            t0 = self.meter.now()
            self.verify_read_point(first["instructions"], first["context"], first["entity_queries"][0] if "entity_queries" in first else first["query"])
            self.verify_seconds = self.meter.now() - t0

        for i, doc_id in enumerate(sorted(by_doc)):
            shard = cache_dir / f"{doc_id}.npz"
            fps = [self._item_fingerprint(it) for it in by_doc[doc_id]]
            n_spans = sum(len(it["spans"]) for it in by_doc[doc_id])   # stored spans (a group run reads fewer: unique entities)
            if shard.is_file():
                with np.load(shard, allow_pickle=False) as z:
                    if list(z["item_fingerprints"]) == fps and int(z["n_spans"]) == n_spans:
                        if self.verbose:
                            print(f"[{i + 1}/{len(by_doc)}] {doc_id}: cached, skipping")
                        self.n_shards_resumed += 1
                        continue
                shard.unlink()  # incomplete / stale -- recompute
            if self.verbose:
                print(f"[{i + 1}/{len(by_doc)}] {doc_id}: judging {len(fps)} row(s), {n_spans} span(s)")
            self._judge_document_rows(by_doc[doc_id], fps, shard)

        if self.meter.cuda:
            torch.cuda.empty_cache()
        self.weights_bytes = self.meter.allocated_bytes()   # weights only: every per-row tensor is freed
        return self._aggregate_rows(by_doc, cache_dir)

    def _judge_document_rows(self, doc_items: list[dict], fps: list[str], shard: Path) -> None:
        """Judge one document's items and write its shard.

        Args:
            doc_items: the document's items, in ``row_ordinal`` order.
            fps: ``_item_fingerprint`` of each item.
            shard: destination ``.npz`` path, written atomically via a temporary file.
        """
        per_layer: dict[int, list[np.ndarray]] = {L: [] for L in self.layers}
        group_run = "entity_spans" in doc_items[0]
        cols: dict[str, list] = {k: [] for k in (*_MODEL_KEYS, *(GROUP_KEYS if group_run else ()))}
        meta: dict[str, list] = {k: [] for k in self.span_meta_keys}
        row_eff: list[dict] = []

        for it in doc_items:
            if group_run:   # one prompt for the group; each unique entity is read once and broadcast to its spans
                res = self.judge_row(it["instructions"], it["context"], it["query"], it["entity_spans"])
                se = np.asarray(it["span_entity"], dtype=np.int64)
                assert len(res["token_index"]) == len(it["entity_spans"]) and se.max() < len(it["entity_spans"])
                row_eff.append(res["efficiency"])
                for L in self.layers:
                    per_layer[L].append(res["representations"][L][se])
                for k in ("token_index", "token_id", "token_n_chars"):
                    cols[k].extend(res[k][se].tolist())
                n = len(se)
                cols["prompt_n_tokens"].extend([res["prompt_n_tokens"]] * n)
                cols["prompt_ordinal"].extend([0] * n)
                cols["group_ordinal"].extend([it["row_ordinal"]] * n)
                cols["entity_index"].extend(se.tolist())
                cols["group_size"].extend([len(it["entity_spans"])] * n)
                for sp in it["spans"]:
                    for k in self.span_meta_keys:
                        meta[k].append(sp[k])
                continue
            if "entity_queries" in it:   # one prompt per entity; all share the instructions + context prefix
                results = [self.judge_row(it["instructions"], it["context"], q, [sp]) for q, sp in zip(it["entity_queries"], it["spans"])]
            else:
                results = [self.judge_row(it["instructions"], it["context"], it["query"], it["spans"])]
            assert sum(len(r["token_index"]) for r in results) == len(it["spans"])
            for k_prompt, res in enumerate(results):
                row_eff.append(res["efficiency"])
                n = len(res["token_index"])
                for L in self.layers:
                    per_layer[L].append(res["representations"][L])
                for k in ("token_index", "token_id", "token_n_chars"):
                    cols[k].extend(res[k].tolist())
                cols["prompt_n_tokens"].extend([res["prompt_n_tokens"]] * n)
                cols["prompt_ordinal"].extend([k_prompt if "entity_queries" in it else 0] * n)
            for sp in it["spans"]:
                for k in self.span_meta_keys:
                    meta[k].append(sp[k])

        if group_run:   # restore the (row_ordinal, field_position) order the analyses and invariants expect
            order = np.lexsort((np.asarray(meta["field_position"]), np.asarray(meta["row_ordinal"])))
            assert len(order) == len(cols["token_index"])
            for L in self.layers:
                per_layer[L] = [np.concatenate(per_layer[L], axis=0)[order]]
            for d in (cols, meta):
                for k in d:
                    d[k] = [d[k][i] for i in order]
        payload = {
            "n_spans": np.asarray(len(cols["token_index"]), dtype=np.int64),
            "item_fingerprints": np.asarray(fps, dtype=object).astype("U"),
            "layers": np.asarray(self.layers, dtype=np.int64),
            "eff_gpu_name": np.asarray(eff.hardware(self.device)["gpu_name"] or "cpu"),
        }
        for k, v in eff.unit_columns(row_eff).items():
            payload[f"eff_{k}"] = v
        for k, v in cols.items():
            payload[k] = to_npz_array(v)
        for L in self.layers:
            payload[f"rep_{L}"] = np.concatenate(per_layer[L], axis=0).astype(np.float32)
        for k in self.span_meta_keys:
            payload[f"meta_{k}"] = to_npz_array(meta[k])

        tmp = shard.with_name(shard.stem + ".tmp.npz")
        t0 = time.perf_counter()
        np.savez(tmp, **payload)
        tmp.rename(shard)
        self.shard_write_seconds.append(time.perf_counter() - t0)

    def _aggregate_rows(self, by_doc: dict, cache_dir: Path) -> dict:
        """Concatenate the per-document shards in sorted document order.

        Args:
            by_doc: document_id -> its items.
            cache_dir: directory holding one shard per document.

        Returns:
            The dict described in ``collect_rows``, after ``check_row_invariants``.
        """
        rep_blocks: dict[int, list[np.ndarray]] = {L: [] for L in self.layers}
        group_run = "entity_spans" in next(iter(by_doc.values()))[0]
        cols: dict[str, list[np.ndarray]] = {k: [] for k in (*_MODEL_KEYS, *(GROUP_KEYS if group_run else ()))}
        meta: dict[str, list[np.ndarray]] = {k: [] for k in self.span_meta_keys}
        doc_id_col: list[np.ndarray] = []
        eff_parts: dict[str, list[np.ndarray]] = {k: [] for k in EFFICIENCY_KEYS}
        gpu_names: set[str] = set()

        for doc_id in sorted(by_doc):
            with np.load(cache_dir / f"{doc_id}.npz", allow_pickle=False) as z:
                assert list(z["layers"]) == self.layers, (doc_id, z["layers"])
                n = int(z["n_spans"])
                assert n == sum(len(it["spans"]) for it in by_doc[doc_id]), (doc_id, n)
                gpu_names.add(str(z["eff_gpu_name"]))
                for k in EFFICIENCY_KEYS:
                    eff_parts[k].append(z[f"eff_{k}"])
                n_doc_prompts = sum(len(it["spans"]) if "entity_queries" in it else 1 for it in by_doc[doc_id])
                assert [len(p[-1]) for p in eff_parts.values()] == [n_doc_prompts] * len(EFFICIENCY_KEYS), doc_id
                n_read = sum(len(it["entity_spans"]) if group_run else len(it["spans"]) for it in by_doc[doc_id])
                assert int(eff_parts["n_spans"][-1].sum()) == n_read, doc_id
                for L in self.layers:
                    rep_blocks[L].append(z[f"rep_{L}"])
                for k in cols:
                    cols[k].append(z[k])
                for k in self.span_meta_keys:
                    meta[k].append(z[f"meta_{k}"])
                doc_id_col.append(np.asarray([doc_id] * n, dtype=object).astype("U"))

        out: dict = {
            "representations": {
                L: np.concatenate(rep_blocks[L], axis=0).astype(np.float32) for L in self.layers
            },
            "layers": np.asarray(self.layers, dtype=np.int64),
            "doc_ids": np.concatenate(doc_id_col, axis=0),
        }
        for parts_by_key in (cols, meta):
            for k, parts in parts_by_key.items():
                out[k] = np.concatenate(parts, axis=0)

        n = len(out["doc_ids"])
        assert n == sum(len(it["spans"]) for v in by_doc.values() for it in v), "row count mismatch"
        for L in self.layers:
            assert out["representations"][L].shape == (n, self.hidden_size), L
            assert np.isfinite(out["representations"][L]).all(), f"non-finite reps at layer {L}"
        for k, v in out.items():
            if k not in ("representations", "layers"):
                assert len(v) == n, f"{k}: len {len(v)} != n {n}"
        self.check_invariants(out)
        if (out["prompt_ordinal"] > 0).any():
            check_repeated_entities(out)
        if group_run:
            check_group_entities(out)
        assert len(gpu_names) == 1, f"shards were measured on different devices: {sorted(gpu_names)}"
        rows = {k: np.concatenate(v, axis=0) for k, v in eff_parts.items()}
        n_prompts = _n_prompts(out)
        assert all(len(v) == n_prompts for v in rows.values()), "efficiency rows != prompts"
        n_read_total = sum(len(it["entity_spans"]) if group_run else len(it["spans"]) for v in by_doc.values() for it in v)
        assert int(rows["n_spans"].sum()) == n_read_total and int(rows["prompt_n_tokens"].sum()) > 0
        out["efficiency"] = {"rows": rows, "gpu_name": gpu_names.pop(), "n_shards_resumed": self.n_shards_resumed}
        return out


# ----------------------------------------------------------------------
# Checks and metrics


def _prompt_groups(result: dict) -> tuple[np.ndarray, np.ndarray]:
    """Group spans by prompt, i.e. by ``(document, row_ordinal)``.

    Args:
        result: aggregated arrays with ``doc_ids`` and ``row_ordinal``.

    Returns:
        ``(keys, inverse)``: the sorted unique prompt keys and, per span, the index of
        its prompt in ``keys``.
    """
    key = np.char.add(
        np.char.add(result["doc_ids"], "|"), result["row_ordinal"].astype(str)
    )
    uniq, inverse = np.unique(key, return_inverse=True)
    return uniq, inverse.reshape(-1)


def check_repeated_entities(result: dict) -> None:
    """Known answer of one prompt per entity: an entity's prompt is its document, field and value alone, so spans with the
    same ``(document, field, value)`` (the same entity in a row and its twin, or in other rows) must have identical
    representations. Identical inputs and identical cached prefix: bitwise, or the run is not deterministic.

    Raises:
        AssertionError: no entity occurs twice (the check would test nothing), or a repeated entity's reads differ.
    """
    key = np.char.add(np.char.add(np.char.add(result["doc_ids"], "\x00"), result["field"].astype(str)),
                      np.char.add("\x00", result["value"].astype(str)))
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    assert (counts > 1).any(), "no entity occurs twice: the repeated-entity check has nothing to compare"
    first = np.unique(inv, return_index=True)[1]
    for L, x in result["representations"].items():
        assert np.array_equal(x, x[first][inv]), f"layer {L}: the same entity (document, field, value) has different representations"


def check_group_entities(result: dict) -> None:
    """Known answers of a group run (one prompt per ``(document, field)``, each unique entity read once).

    Per ``(document, group_ordinal)``: one field and one ``group_size``; ``entity_index`` covers ``0..group_size-1``;
    an entity index has one value, and a value one entity index; every span of the group has the same prompt length
    and the spans of one entity have bitwise-identical representations. A ``(document, field)`` is one group.

    Raises:
        AssertionError: any of the above fails.
    """
    doc, g, e = result["doc_ids"], result["group_ordinal"], result["entity_index"]
    gkey = np.char.add(np.char.add(doc, "|"), g.astype(str))
    ekey = np.char.add(np.char.add(gkey, "|"), e.astype(str))
    for name, key in (("group", gkey), ("entity", ekey)):
        u, first, inv = np.unique(key, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        cols = ("field", "group_size", "prompt_n_tokens") if name == "group" else ("value", "token_index")
        for c in cols:
            assert (result[c] == result[c][first][inv]).all(), f"{c} is not constant within a {name}"
        if name == "entity":
            for L, x in result["representations"].items():
                assert np.array_equal(x, x[first][inv]), f"layer {L}: the spans of one entity have different representations"
    ug, first_g, inv_g = np.unique(gkey, return_index=True, return_inverse=True)
    dfield = np.char.add(np.char.add(doc, "|"), result["field"].astype(str))
    assert len(np.unique(dfield)) == len(ug), "a (document, field) is split over several groups, or a group mixes fields"
    n_ent = np.zeros(len(ug), dtype=np.int64)
    for gi in range(len(ug)):
        es = np.unique(e[inv_g.reshape(-1) == gi])
        assert (es == np.arange(len(es))).all() and len(es) == result["group_size"][first_g[gi]], f"group {ug[gi]}: entity_index is not 0..group_size-1"
        n_ent[gi] = len(es)
    vk = np.char.add(np.char.add(dfield, "\x00"), result["value"].astype(str))
    assert len(np.unique(vk)) == len(np.unique(ekey)), "a (document, field, value) has several entity indices"


def _n_prompts(result: dict) -> int:
    """Number of prompts: ``(document, row_ordinal, prompt_ordinal)`` triples (one per row, or one per entity), or, in a
    group run (``group_ordinal`` present), ``(document, group_ordinal)`` pairs (one per field group)."""
    if "group_ordinal" in result:
        key = np.char.add(np.char.add(result["doc_ids"], "|"), result["group_ordinal"].astype(str))
        return int(len(np.unique(key)))
    key = np.char.add(np.char.add(np.char.add(result["doc_ids"], "|"), result["row_ordinal"].astype(str)),
                      np.char.add("|", result["prompt_ordinal"].astype(str)))
    return int(len(np.unique(key)))


def check_row_invariants(result: dict) -> None:
    """Assert per-prompt label consistency on the aggregated arrays.

    Within every ``(document, row_ordinal)`` group: ``row_k`` and ``row_error_type``
    are constant, the number of invalid spans equals ``row_k``, a valid row has no
    invalid span and vice versa, each invalid span's ``field_error_type`` equals the
    row's, valid spans have an empty one, and ``field_position`` increases strictly
    from 1. A patched row (``patch_target`` set; ``row_k`` counts its remaining corruptions, ``parent_k`` = ``row_k`` + 1)
    has its target as one valid span; read at the target alone it has just that span, so the count and position checks
    are skipped for it.

    Args:
        result: aggregated arrays from ``_aggregate_rows``.

    Raises:
        AssertionError: any of the conditions above fails.
    """
    uniq, inv = _prompt_groups(result)
    label_valid = result["label_valid"].astype(bool)
    n_groups = len(uniq)
    n_invalid = np.bincount(inv, weights=(~label_valid).astype(np.float64), minlength=n_groups)

    row_k = result["row_k"]
    lo = np.full(n_groups, np.iinfo(np.int64).max)
    hi = np.full(n_groups, np.iinfo(np.int64).min)
    np.minimum.at(lo, inv, row_k)
    np.maximum.at(hi, inv, row_k)
    assert (lo == hi).all(), "row_k is not constant within a prompt"
    first = np.unique(inv, return_index=True)[1]
    n_spans_per = np.bincount(inv, minlength=n_groups)
    target = result["patch_target"]
    patched = target[first] != ""
    assert (target == target[first][inv]).all(), "patch_target is not constant within a prompt"
    only_target = patched & (n_spans_per == 1)   # a patched row read at its target alone: the other spans are not stored
    assert (n_spans_per[only_target] == 1).all()
    assert (lo[~only_target] == n_invalid.astype(np.int64)[~only_target]).all(), "a prompt's invalid-span count != its row_k"
    if patched.any():
        t_valid = result["label_valid"].astype(bool) & (result["field"] == target) & (target != "")
        assert (np.bincount(inv, weights=t_valid, minlength=n_groups)[patched] == 1).all(), "a patched row's target span is not one valid span"
        assert (result["parent_k"][first][patched] == lo[patched] + 1).all(), "patched row: parent_k != row_k + 1"
    assert (result["parent_k"][first][~patched] == lo[~patched]).all(), "an ordinary row's parent_k != row_k"

    ret, rot = result["row_error_type"], result["field_error_type"]
    assert ((ret[first] == "") == (lo == 0)).all(), "row_error_type empty iff row_k == 0"
    assert (ret == ret[first][inv]).all(), "row_error_type is not constant within a prompt"
    assert (rot[~label_valid] == ret[~label_valid]).all(), "invalid span's error type != its row's"
    assert (rot[label_valid] == "").all(), "valid span with a field_error_type"

    # prompt_ordinal: all 0 within a row (one prompt for the row) or 0..n-1 in field_position order (one prompt per entity);
    # every row of more than one span must agree on which.
    po = result["prompt_ordinal"]
    own = np.zeros(len(po), dtype=bool)   # spans of rows with an ordinal other than 0
    for g in range(n_groups):
        m = np.flatnonzero(inv == g)
        o = po[m][np.argsort(result["field_position"][m], kind="stable")]
        if len(m) > 1:
            own[m] = bool((o != 0).any())
            assert (o == np.arange(len(m))).all() or (o == 0).all(), f"prompt_ordinal of a row is neither all 0 nor 0..n-1: {o.tolist()}"
    multi = np.bincount(inv, minlength=n_groups)[inv] > 1
    assert len(set(own[multi].tolist())) <= 1, "some rows have one prompt per entity and some do not"

    pos = result["field_position"]
    order = np.argsort(inv, kind="stable")
    sp, si = pos[order], inv[order]
    same = si[1:] == si[:-1]
    assert (sp[1:][same] > sp[:-1][same]).all(), "field_position not increasing within a prompt"
    assert (sp[np.r_[True, ~same]][~only_target] == 1).all(), "field_position does not start at 1"


def compute_metrics(result: dict, spec: DatasetSpec) -> dict:
    """Summarise span counts and prompt lengths of a run.

    Args:
        result: aggregated arrays from ``RowDetectionLM.collect_rows``.
        spec: the dataset; one ``n_spans_<error_type>`` count is emitted per ``spec.error_types``.

    Returns:
        Flat scalar dict: span, prompt, valid/invalid and per-error-type counts,
        ``n_rows_with_mixed_entities``, ``read_token_id`` and min/max prompt length in tokens.

    Raises:
        AssertionError: the entities were not all read at one token id (``READ_TOKEN``).
    """
    label_valid = result["label_valid"].astype(bool)
    read_ids = np.unique(result["token_id"])
    assert len(read_ids) == 1, f"entities were read at {len(read_ids)} different tokens: {read_ids.tolist()}"
    read_token_id = int(read_ids[0])
    uniq, inv = _prompt_groups(result)
    n_invalid = np.bincount(inv, weights=(~label_valid).astype(np.float64), minlength=len(uniq))
    n_spans_per = np.bincount(inv, minlength=len(uniq))
    out = {
        "n_spans": int(len(label_valid)),
        "n_rows": int(len(uniq)),
        "n_prompts": _n_prompts(result),
        "n_valid_spans": int(label_valid.sum()),
        "n_invalid_spans": int((~label_valid).sum()),
        "n_rows_with_mixed_entities": int(((n_invalid > 0) & (n_invalid < n_spans_per)).sum()),
        "read_token_id": read_token_id,
        "min_prompt_n_tokens": int(result["prompt_n_tokens"].min()),
        "max_prompt_n_tokens": int(result["prompt_n_tokens"].max()),
    }
    for et in spec.error_types:
        out[f"n_spans_{et}"] = int((result["field_error_type"] == et).sum())
    assert sum(out[f"n_spans_{et}"] for et in spec.error_types) == out["n_invalid_spans"]
    return out



# ----------------------------------------------------------------------
# Run

ROW_PARAMS = (
    "data_root", "model", "dataset_config", "split", "layers", "dtype", "device",
    "context_token_limit", "verify_read_point", "error_types", "rows_per_stratum",
    "prefix_cache", "prefix_cache_check_n", "prefix_cache_rtol",
)


def write_span_representations(result: dict, path: Path) -> None:
    """Write a ``collect_rows`` result to a compressed ``.npz``.

    Args:
        result: ``collect_rows`` output; ``representations`` is stored as ``rep_<layer>``
            and every other entry under its own key.
        path: destination file.
    """
    payload = {f"rep_{L}": result["representations"][L] for L in result["layers"].tolist()}
    for k, v in result.items():
        if k in ("representations", "efficiency"):
            continue
        payload[k] = v
    np.savez_compressed(path, **payload)


def write_efficiency(run_dir: Path, rlm: "RowDetectionLM", result: dict, npz_path: Path, seconds: dict) -> dict:
    """Write ``artifacts/efficiency.json`` and ``artifacts/efficiency_rows.npz``; return the flat ``eff_*`` metrics.

    Per prompt (row): the four phase times of ``judge_row``, peak GPU memory, prompt tokens, span count.
    Per layer: bytes of the stored array (float32) and its compressed size in the final ``.npz``.
    See ``efficiency`` for what each quantity means. Phase times of resumed shards come from the
    run that wrote them; ``eff_n_shards_resumed`` says how many.

    Args:
        run_dir: run output directory.
        rlm: the model wrapper that ran the rows.
        result: ``collect_rows`` output (with ``efficiency``).
        npz_path: the written ``span_representations.npz``.
        seconds: ``model_load_seconds``, ``build_items_seconds``, ``collect_seconds``, ``final_write_seconds``.

    Returns:
        Flat scalar metrics, all prefixed ``eff_``.
    """
    rows = result["efficiency"]["rows"]
    # n_read: spans the model read (unique entities of a group run); n_spans: spans stored (one per entity occurrence
    # in a row; equal to n_read except in a group run, where a read is broadcast to every span of the same entity).
    n_prompts, n_read, n_spans = len(rows["n_spans"]), int(rows["n_spans"].sum()), len(next(iter(result["representations"].values())))
    assert n_read == n_spans or "group_ordinal" in result, "spans read != spans stored outside a group run"
    m: dict = {"eff_n_prompts": n_prompts, "eff_n_read_spans": n_read, "eff_n_shards_resumed": result["efficiency"]["n_shards_resumed"]}
    for k in ("seconds_prompt", "seconds_trace", "seconds_readout", "seconds_cleanup"):
        m.update(eff.column_stats(f"eff_{k}", rows[k]))
    per_prompt = rows["seconds_prompt"] + rows["seconds_trace"] + rows["seconds_readout"] + rows["seconds_cleanup"]
    m.update(eff.column_stats("eff_seconds_per_prompt", per_prompt))
    m["eff_seconds_per_span_mean"] = float(per_prompt.sum() / n_spans)
    m["eff_first_prompt_seconds"] = float(per_prompt[0])   # CUDA warmup is in here unless verify_read_point ran first
    m.update(eff.column_stats("eff_prompt_n_tokens", rows["prompt_n_tokens"]))
    m["eff_prompt_tokens_per_second_trace"] = float(rows["prompt_n_tokens"].sum() / rows["seconds_trace"].sum())
    # Tokens: logical prompt length vs what the model ran. With the prefix cache the first row of a document computes
    # its whole prompt (the prefix included) and later rows only their record; so computed = prompt - reused.
    assert (rows["reused_n_tokens"] + rows["computed_n_tokens"] == rows["prompt_n_tokens"]).all()
    assert rlm.prefix_cache or (rows["reused_n_tokens"] == 0).all()
    m["eff_reused_tokens_total"] = int(rows["reused_n_tokens"].sum())
    m["eff_computed_tokens_total"] = int(rows["computed_n_tokens"].sum())
    m["eff_reused_token_fraction"] = m["eff_reused_tokens_total"] / m["eff_prompt_n_tokens_total"]
    m["eff_computed_tokens_per_second_trace"] = float(rows["computed_n_tokens"].sum() / rows["seconds_trace"].sum())
    m["eff_prefix_cache"] = int(rlm.prefix_cache)
    m["eff_prefix_cache_n_checked"] = rlm.n_prefix_checked   # this process only; None diff below if 0
    m["eff_prefix_cache_max_rel_diff"] = rlm.prefix_cache_max_rel_diff   # max-abs metric, recorded only
    m["eff_prefix_cache_max_span_l2"] = rlm.prefix_cache_max_span_l2     # the gated metric (<= prefix_cache_rtol)
    m["eff_output_tokens_total"] = 0   # prefill only: nothing is decoded
    if result["efficiency"]["gpu_name"] == "cpu":
        peak_a = peak_r = [None] * n_prompts
    else:
        peak_a, peak_r = rows["peak_alloc_bytes"].tolist(), rows["peak_reserved_bytes"].tolist()
    m.update(eff.peak_stats("eff_gpu_peak_alloc_bytes", peak_a))
    m.update(eff.peak_stats("eff_gpu_peak_reserved_bytes", peak_r))
    m["eff_gpu_weights_bytes"] = rlm.weights_bytes
    m["eff_gpu_peak_activation_bytes_max"] = (
        None if m["eff_gpu_peak_alloc_bytes_max"] is None else m["eff_gpu_peak_alloc_bytes_max"] - rlm.weights_bytes
    )
    m["eff_host_peak_rss_bytes"] = eff.peak_rss_bytes()
    # None when verify_read_point is off: then the lazy weight load lands in the first measured prompt.
    m["eff_first_trace_verify_seconds"] = rlm.verify_seconds
    for k, v in seconds.items():
        m[f"eff_{k}"] = v
    # Shards written by this process only (a resumed shard was written, and timed, by an earlier run).
    m["eff_shard_write_seconds_total"] = float(sum(rlm.shard_write_seconds))
    m["eff_n_shards_written"] = len(rlm.shard_write_seconds)
    sizes = eff.npz_member_sizes(npz_path)
    for L in result["layers"].tolist():
        arr = result["representations"][L]
        assert arr.dtype == np.float32 and arr.shape == (n_spans, rlm.hidden_size), (L, arr.dtype, arr.shape)
        m[f"eff_rep_bytes_layer_{L}"] = int(arr.nbytes)
        m[f"eff_rep_compressed_bytes_layer_{L}"] = sizes[f"rep_{L}"][1]
    m["eff_rep_bytes_per_span_per_layer"] = rlm.hidden_size * 4
    m["eff_npz_file_bytes"] = npz_path.stat().st_size
    assert all(v is None or isinstance(v, (int, float)) for v in m.values())

    hw = eff.hardware(rlm.device)
    assert (hw["gpu_name"] or "cpu") == result["efficiency"]["gpu_name"], "shards were measured on another device than this process"
    (run_dir / "artifacts" / "efficiency.json").write_text(json.dumps({
        "hardware": hw, "shard_gpu_name": result["efficiency"]["gpu_name"], "model": rlm.model_name,
        "layers": result["layers"].tolist(), "metrics": m,
        "definitions": {
            "seconds_prompt": "tokenize + offsets + read-position resolution (CPU)",
            "seconds_trace": "forward pass and in-trace gather/cast/save of the read layers, CUDA-synchronized",
            "seconds_readout": "device-to-host copy + finiteness checks",
            "seconds_cleanup": "torch.cuda.empty_cache + gc.collect after every row",
            "peak_alloc_bytes": "max_memory_allocated over the trace and readout of one row, includes weights",
            "rep_bytes_layer": "float32 array as stored; the forward runs in the config dtype",
            "tokens": "input (prompt) tokens only; output tokens are 0 (no decoding)",
            "prompt_n_tokens": "length of the whole prompt, as if nothing were cached",
            "reused_n_tokens": "prefix (instructions + context) tokens whose KV came from the prefix cache; 0 for the first row of a document and when prefix_cache is off",
            "computed_n_tokens": "prompt_n_tokens - reused_n_tokens: tokens actually run through the model (the prefix is counted once, in the document's first row)",
        },
    }, indent=2))
    np.savez_compressed(run_dir / "artifacts" / "efficiency_rows.npz", **{k: v for k, v in rows.items()})
    return m


def run_rows(cfg: dict, spec: DatasetSpec, run_dir: Path, repo_root: Path, build_items_fn, lm_class) -> dict:
    """Collect span representations for a row task and write ``artifacts/span_representations.npz``.

    Args:
        cfg: the config (``id``, ``seed`` and ``params`` as ``ROW_PARAMS``).
        spec: the dataset named by ``params["dataset_config"]``.
        run_dir: run output directory; per-document shards go under ``artifacts/cache``.
        repo_root: directory that ``params["data_root"]`` is relative to.
        build_items_fn: the task's ``build_items``.
        lm_class: the task's ``RowDetectionLM`` subclass.

    Returns:
        ``compute_metrics`` output.
    """
    from transformers import AutoTokenizer

    p, seed = cfg["params"], int(cfg["seed"])
    meter = eff.Meter(p["device"])
    t0 = meter.now()
    rlm = lm_class(
        model_name=p["model"], layers=p["layers"], device=p["device"], dtype=p["dtype"], verbose=True,
        prefix_cache=p["prefix_cache"], prefix_cache_check_n=p["prefix_cache_check_n"], prefix_cache_rtol=p["prefix_cache_rtol"],
    )
    model_load_seconds = meter.now() - t0
    limit = p["context_token_limit"]
    tokenizer = AutoTokenizer.from_pretrained(p["model"]) if limit is not None else None
    t0 = meter.now()
    items = build_items_fn(spec, p, seed, repo_root, tokenizer)
    build_items_seconds = meter.now() - t0
    print(f"{cfg['id']}: {len(items)} row prompt(s), dataset={spec.name}, split={p['split']}")
    t0 = meter.now()
    result = rlm.collect_rows(
        items, cache_dir=run_dir / "artifacts" / "cache", verify_read_point=p["verify_read_point"],
    )
    collect_seconds = meter.now() - t0
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    npz_path = run_dir / "artifacts" / "span_representations.npz"
    t0 = meter.now()
    write_span_representations(result, npz_path)
    final_write_seconds = meter.now() - t0
    metrics = rlm.compute_metrics(result, spec)
    metrics.update(write_efficiency(
        run_dir, rlm, result, npz_path, dict(
            model_load_seconds=model_load_seconds, build_items_seconds=build_items_seconds,
            collect_seconds=collect_seconds, final_write_seconds=final_write_seconds,
        ),
    ))
    return metrics
