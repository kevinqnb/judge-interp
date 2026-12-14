# judge-interp

[![attested by humans](https://github.com/kevinqnb/judge-interp/actions/workflows/git-signoff.yml/badge.svg)](https://github.com/kevinqnb/judge-interp/actions/workflows/git-signoff.yml)
Interpretability for LLM judges in information extraction validation tasks.

## Layout

- `src/judge_interp/`: tasks (entity, relation and relation-pair detection; Clef and Jev judges).
- `experiments/`: `run_experiment.py`, `submit.sh` and run configs.
- `analysis/`: scoring of finished runs ([EVALUATION.md](analysis/EVALUATION.md)); committed metrics in `analysis/results/`.

Relation analyses removed in the 2026-12 cleanup are at tag `pre-relation-cleanup`.
