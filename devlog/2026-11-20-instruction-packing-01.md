<!-- Public devlog entry: judge-interp/devlog/2026-11-20-instruction-packing-01.md.
     Written by /devlog as a trimmed version of the private build note. -->

---
id: 2026-11-20-instruction-packing-01
kind: build
---

## Session 2026-11-20

### Prompts

- Look at how Clef and Jev are prompted in entity and relation detection: could the instructions go once in the global context, with short per-query questions? How does that affect performance and token usage?
- What is the primary cause of high token usage for Clef/Jev on the relation task?
- Two changes, one at a time: (1) instructions in the main context as a configurable option for entity and relation detection; (2) pack several subset questions into one record, configurable, default 10 per document. Then a full comparison.
- Add a seeded shuffle of the subsets before packing for both Clef and Jev, and use it in the full runs; also run a second shuffle seed.
- Commit and write the devlog.

### Implemented

Clef and Jev (`src/judge_interp/clef.py`, `jev.py`) gain required config params `instruction_placement` (`per_question` keeps the original prompt byte-for-byte, checked against a golden file; `state` puts the instructions once in the state), `values_in_question`, and packing params (`max_questions_per_record`, `pack_distinct_key`, `pack_shuffle`). Packing lives in the new `src/judge_interp/packing.py` (first-fit per document, one sample per pair per record, seeded shuffle). `experiments/clef_samples_docs.py` builds the tiny per-document inputs. Existing configs under `experiments/experiment-configs/` got the new params; new `2026-11-19-*` configs cover the tiny ladder and the full state / pack10 runs.

### Commits

760d43b clef/jev relation+entity: instruction_placement (state), values_in_question, packed multi-question records with seeded shuffle
baeeecf configs: new required placement/packing params on existing configs; 2026-11-19 state / pack10 ladder, tiny and full runs
