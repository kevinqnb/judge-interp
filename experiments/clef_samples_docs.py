"""Cut a samples file down to ALL samples of a few documents (a tiny file in which packing has something to pack).

Usage (repo root)::

    uv run --python 3.12 python experiments/clef_samples_docs.py --src experiments/clef-samples/conditional-test-subsets.json \\
        --n-docs 3 --min-samples 100 --max-samples 400 --seed 0 --out experiments/clef-samples/conditional-test-subsets-docs-tiny.json

Documents are drawn with ``random.Random(seed)`` from those with ``min_samples <= n <= max_samples`` samples (the bound
keeps out the one document too long for Clef, which would be excluded). The kept samples stay in the source file's order.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--n-docs", required=True, type=int)
    ap.add_argument("--min-samples", required=True, type=int)
    ap.add_argument("--max-samples", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    samples = json.loads(a.src.read_text())
    counts = Counter(s["document_id"] for s in samples)
    eligible = sorted(d for d, n in counts.items() if a.min_samples <= n <= a.max_samples)
    assert len(eligible) >= a.n_docs, f"only {len(eligible)} documents have {a.min_samples}..{a.max_samples} samples"
    docs = set(random.Random(a.seed).sample(eligible, a.n_docs))
    kept = [s for s in samples if s["document_id"] in docs]
    assert {s["document_id"] for s in kept} == docs and len(kept) == sum(counts[d] for d in docs)
    a.out.write_text(json.dumps(kept))
    print(f"{len(kept)} samples ({sum(s['label_valid'] for s in kept)} valid) of {len(docs)} documents: {sorted(docs)}")


if __name__ == "__main__":
    main()
