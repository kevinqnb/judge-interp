"""Relation detection: hidden states read at each entity's closing quote, one prompt per row.

Same pipeline as ``entity_detection``, with different instructions. ``build_instructions``
asks the judge to classify each entity of one row by the data record(s) of the document it belongs to (for VRDU,
the line items of the order), evaluating each entity independently of the others. The wording is dataset-independent
and defines a data record abstractly, since it is often implicit. The answer (one line per entity, keyed by entity number)
is never generated; representations are collected at every entity's closing quote and labelled per entity. Only datasets whose spec has ``supports_relation`` are
accepted.

With ``group_entities_by_field`` the prompt is one ``(document, field)`` group instead: all the document's unique
entities of that field, in a seeded order, so that an entity is read after the other values of its field. Each unique
entity is read once and the read is broadcast to every span with that value (columns ``group_ordinal``,
``entity_index``, ``group_size``).

Item building, rendering, the model-side read-out, label checks and metrics are shared with
``entity_detection`` and live in ``row_detection`` (re-exported here). Rendering and labels
are as there: each non-null value is a JSON string followed by one pad space before its
closing quote, the query ends with a newline, and labels are per entity.
Layers are whatever the config lists; no logits are materialised (``logits_to_keep=1``).
"""
from __future__ import annotations

from pathlib import Path

from judge_interp.dataset_spec import DatasetSpec
from judge_interp.row_detection import (  # noqa: F401  (re-exported: the task's public API)
    ENTITY_ORDERS,
    SPAN_META_KEYS,
    ROW_PARAMS,
    RowDetectionLM,
    check_row,
    check_row_invariants,
    compute_metrics,
    render_row,
    row_index,
    select_rows,
)
from judge_interp.row_detection import build_items as _build_items
from judge_interp.row_detection import group_items, run_rows


# Role, inputs and field list of ``relation_grouping`` (which appends its own task); not used by ``build_instructions`` here.
_PREAMBLE = """You are validating the relationships between entities extracted from a document by an information-extraction pipeline. The entities are the values of one record: {record_description}.

You are given:
1) In ## CONTEXT: the full {context_description}.
2) In ## EXTRACTED RECORD: the extracted record. It has one line per extracted field, in the form `(entity number) field: value`, each line ending with a newline. A value is a JSON string in double quotes. Fields that were not extracted are not listed. Each string value is followed by one space before its closing quote; that padding space is not part of the value. The closing quote and the newline after it end the entity.

The fields that may appear are:
{types}

"""

# Entity assignment: each entity is assigned independently to the parent record(s) it belongs to in the document.
# Standalone (not ``_PREAMBLE``): entities are not assumed to come from one record of the document.
_HEADER = """You are classifying entities extracted from a document by an information-extraction pipeline. Each entity is a value of a data record of this kind: {record_description}. The document may contain many such records. Your job is to assign each given entity to all of the data records it belongs to.

You are given:
1) In ## CONTEXT: the full {context_description}.
2) In ## EXTRACTED RECORD: the extracted entities. It has one line per extracted entity, in the form `(entity number) field: value`, each line ending with a newline. A value is a JSON string in double quotes. Fields that were not extracted are not listed. Each string value is followed by one space before its closing quote; that padding space is not part of the value. The closing quote and the newline after it end the entity.

The fields that may appear are:
{types}

A data record holds at most one value for each field. A data record is often implicit: the document may never name or number it, and it may exist only as a grouping of values, such as the cells of one table row, the lines of one form entry, or the details that a passage of free text gives about one thing. The values of a data record are held together by connections in the document: structural delimiters (as in a table), context-specific phrasing, or other semantic clues. Your task may therefore first involve detecting the distinct data records of the document through these connections, and then assigning the entities to them.

An entity belongs to a data record if the document uses the entity's value, as the field it is listed under, within that record. Judge only against the context; do not use outside knowledge about the entities involved. The same value may be used in several data records, so an entity can belong to several of them. An entity that belongs to no data record of the document belongs to none.

Evaluate each entity independently, from the document alone. The other entities in the list do not indicate the data records of the current entity: they may come from other data records, and you must not assume that entities listed together belong together.

Answer with exactly one line per entity, in the order listed, in the form `(entity number) <record>; <record>`. Identify a data record by where it appears in the document (such as its row or entry) or by its distinguishing values. Separate the records of an entity with semicolons, and write `none` for an entity that belongs to no data record. For example:

(1) <record>; <record>
(2) <record>
(3) none"""

# The same task with one entity per prompt (``one_entity_per_prompt``): the prompt holds a single entity, so there are no
# entity numbers and nothing else to evaluate it against. The heading stays ## EXTRACTED RECORD: (shared prompt template).
_HEADER_ENTITY = """You are classifying an entity extracted from a document by an information-extraction pipeline. The entity is a value of a data record of this kind: {record_description}. The document may contain many such records. Your job is to assign the given entity to all of the data records it belongs to.

You are given:
1) In ## CONTEXT: the full {context_description}.
2) In ## EXTRACTED RECORD: the extracted entity, a single line in the form `field: value`, ending with a newline. A value is a JSON string in double quotes. The value is followed by one space before its closing quote; that padding space is not part of the value. The closing quote and the newline after it end the entity.

The fields that may appear are:
{types}

A data record holds at most one value for each field. A data record is often implicit: the document may never name or number it, and it may exist only as a grouping of values, such as the cells of one table row, the lines of one form entry, or the details that a passage of free text gives about one thing. The values of a data record are held together by connections in the document: structural delimiters (as in a table), context-specific phrasing, or other semantic clues. Your task may therefore first involve detecting the distinct data records of the document through these connections, and then assigning the entity to them.

An entity belongs to a data record if the document uses the entity's value, as the field it is listed under, within that record. Judge only against the context; do not use outside knowledge about the entity involved. The same value may be used in several data records, so the entity can belong to several of them. An entity that belongs to no data record of the document belongs to none.

Answer with exactly one line, in the form `<record>; <record>`. Identify a data record by where it appears in the document (such as its row or entry) or by its distinguishing values. Separate the records with semicolons, and write `none` if the entity belongs to no data record. For example:

<record>; <record>
<record>
none"""

# The same task with all the unique entities of ONE field in a prompt (``group_entities_by_field``): the list holds
# every distinct value of that field, and the other entities may be used to tell the data records apart.
# The field varies per prompt, so the text does not name it (every line does: ``(n) field: value``).
_HEADER_GROUP = """You are classifying entities extracted from a document by an information-extraction pipeline. Each entity is a value of a data record of this kind: {record_description}. The document may contain many such records. Your job is to assign each given entity to all of the data records it belongs to.

You are given:
1) In ## CONTEXT: the full {context_description}.
2) In ## EXTRACTED RECORD: the extracted entities. It has one line per entity, in the form `(entity number) field: value`, each line ending with a newline. A value is a JSON string in double quotes. All entities of the list are values of the same field, and the list holds every distinct value of that field that was extracted from the document. Each string value is followed by one space before its closing quote; that padding space is not part of the value. The closing quote and the newline after it end the entity.

The fields that may appear are:
{types}

A data record holds at most one value for each field. A data record is often implicit: the document may never name or number it, and it may exist only as a grouping of values, such as the cells of one table row, the lines of one form entry, or the details that a passage of free text gives about one thing. The values of a data record are held together by connections in the document: structural delimiters (as in a table), context-specific phrasing, or other semantic clues. Your task may therefore first involve detecting the distinct data records of the document through these connections, and then assigning the entities to them.

An entity belongs to a data record if the document uses the entity's value, as the field it is listed under, within that record. Judge only against the context; do not use outside knowledge about the entities involved. The same value may be used in several data records, so an entity can belong to several of them. An entity that belongs to no data record of the document belongs to none.

The other entities in the list are the other values that this field takes in the document. Use them to tell the data records of the document apart, but assign each entity from the document itself.

Answer with exactly one line per entity, in the order listed, in the form `(entity number) <record>; <record>`. Identify a data record by where it appears in the document (such as its row or entry) or by its distinguishing values. Separate the records of an entity with semicolons, and write `none` for an entity that belongs to no data record. For example:

(1) <record>; <record>
(2) <record>
(3) none"""


def build_instructions(spec: DatasetSpec, one_entity_per_prompt: bool, group_entities_by_field: bool) -> str:
    """Build the instruction block, which is fixed for a run.

    Args:
        spec: the dataset; must have ``supports_relation``.
        one_entity_per_prompt: the single-entity wording (no entity numbers) instead of the whole-list wording.
        group_entities_by_field: the wording for a list of all the unique entities of one field; not with
            ``one_entity_per_prompt``.

    Returns:
        The instruction text, with one description line per field.

    Raises:
        ValueError: the dataset does not support the relation tasks.
    """
    spec.require_relation()
    assert isinstance(one_entity_per_prompt, bool) and isinstance(group_entities_by_field, bool)
    assert not (one_entity_per_prompt and group_entities_by_field), "one_entity_per_prompt and group_entities_by_field are exclusive"
    header = _HEADER_GROUP if group_entities_by_field else _HEADER_ENTITY if one_entity_per_prompt else _HEADER
    types = "\n".join(f"- {f}: {spec.field_descriptions[f]}" for f in spec.fields)
    return header.format(
        record_description=spec.record_description, context_description=spec.context_description, types=types,
    )


def build_items(spec: DatasetSpec, params: dict, seed: int, repo_root: Path, tokenizer=None) -> list[dict]:
    """Build one ``RelationDetectionLM.collect_rows`` item per selected row (or per entity, or per field group).

    See ``row_detection.build_items``; ``tokenizer`` must be given if and only if
    ``params["context_token_limit"]`` is not ``None``.

    ``params["one_entity_per_prompt"]`` (bool, required) gives each entity its own prompt, with the single-entity
    instructions and no entity numbers; the rows, labels and spans are the same.

    ``params["group_entities_by_field"]`` (bool, required; not together with ``one_entity_per_prompt``) gives each
    ``(document, field)`` one prompt listing all its unique entities (``row_detection.group_items``); the spans are
    still the rows' (each carries its row, field position and labels), and every span of the same entity shares one read.
    ``params["entity_order"]`` (required) is ``None`` exactly when the flag is off, else one of ``ENTITY_ORDERS``.

    Raises:
        ValueError: ``spec`` does not support the relation tasks, or as in
            ``row_detection.build_items``.
    """
    one, group, order = params["one_entity_per_prompt"], params["group_entities_by_field"], params["entity_order"]
    assert isinstance(one, bool) and isinstance(group, bool), "one_entity_per_prompt and group_entities_by_field must be a bool"
    assert not (one and group), "one_entity_per_prompt and group_entities_by_field are exclusive"
    assert (order is None) == (not group), f"entity_order must be null iff group_entities_by_field is false, got {order!r} with {group}"
    instructions = build_instructions(spec, one, group)
    if not group:
        return _build_items(spec, params, seed, repo_root, tokenizer, instructions, numbered=not one, one_entity_per_prompt=one)
    assert order in ENTITY_ORDERS, f"entity_order must be one of {ENTITY_ORDERS}, got {order!r}"
    rows = _build_items(spec, params, seed, repo_root, tokenizer, instructions, numbered=False, one_entity_per_prompt=False)
    return group_items(rows, spec, params["split"], seed, order, instructions)


class RelationDetectionLM(RowDetectionLM):
    """``RowDetectionLM`` for the relation-detection instructions."""


TASK_PARAMS = {"relation_detection": (*ROW_PARAMS, "one_entity_per_prompt", "group_entities_by_field", "entity_order")}


def run(cfg: dict, spec: DatasetSpec, run_dir: Path, repo_root: Path, model_cfg: None) -> dict:
    """Run the task: see ``row_detection.run_rows``. ``model_cfg`` must be ``None`` (no model config)."""
    assert model_cfg is None
    return run_rows(cfg, spec, run_dir, repo_root, build_items, RelationDetectionLM)
