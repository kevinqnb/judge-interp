<!-- Public devlog entry: judge-interp/devlog/2026-12-07-relset-set-models-01.md.
     Written by /devlog as a trimmed version of the private build note. -->

---
id: 2026-12-07-relset-set-models-01
kind: build
config: analysis/configs/relation_set_detection/2026-12-07-relset-set-models-01.yaml
---

## Session 2026-12-07

### Prompts

- In `analysis/relation_set_detection.py` we predicted the validity for subsets of entities by summing their collected model activations and using that to train a logistic regression model. Update that analysis with two additional models: a simple deep sets neural net, and a simple set transformer, each predicting validity from a variable-length sequence of activation vectors. Design and implement them, run smoke tests, and set up a full test comparing against logistic regression and the other baselines.
- Where is bilinear CV used?
- I don't want the bilinear probe. Don't rerun the smoke, just the full analysis.
- Why 40 neural fits?
- Check on it.

### Implemented

New `analysis/set_models.py` adds a deep sets model (masked sum pooling) and a set transformer (SAB blocks + PMA) over PCA-projected member activations. Both are trained on the same train rows as the sum probe, early-stopped and grid-selected on a held-out fold of train documents, CPU-only and deterministic. `analysis/relation_set_detection.py` gains the required `params.set_models` (null = off), adding the methods `<label>_deepsets` / `<label>_settf` scored by the unchanged metric code. Asserted controls cover member-order and padding invariance, seed determinism and the train-label shuffle, plus a linear deep sets ablation. Configs: `set_models: null` on all existing `analysis/configs/relation_set_detection/*.yaml`, and the new `2026-12-07-relset-set-models-01.yaml` and `-smoke-01.yaml`. torch is added to the `analysis` extra.

### Commits

ba31368 relset: deep sets and set transformer probes on member activation sequences (params.set_models)
f5501c2 configs: set_models: null on existing relset configs; 2026-12-07 relset set-models full and smoke
