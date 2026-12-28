# Quarantined Exploratory Starshot Artifacts (28 Dec 2026)

These files preserve the earlier exploratory Starshot runs for audit and comparison.
**They are excluded from the Track 3 submission, default `evaluate.sh`, README headlines, and 2-page write-up.**

## Why they were quarantined

An independent provenance audit joining original HuggingFace dataset parquet filenames to the earlier Starshot corpus manifests (`sakshya/starshot/datasets.py`) found three methodological defects:

1. **Benchmark source-split contamination:**
   - `fatura2`: `test-00000-of-00001.parquet` and `train-00000-of-00001.parquet` were pooled before group-hashing, placing **86 original FATURA2 test documents** in `dev` and **98** in `cal`.
   - `synth-receipts-photo`: `eval-00000..00001.parquet` was loaded first and hashed across `dev`/`cal`/`test`, placing **399 original eval documents** in `dev` and **394** in `cal`.
   - `cord-v2` and `katanaml-invoices`: `train`, `validation`, and `test` parquets were pooled (`15` CORD test and `5` Katanaml test documents entered `dev`; `26` and `4` entered `cal`).
   - `docvqa`: `validation` (`92` docs) entered `dev` alongside `train`.
2. **Gold-derived inference input (`DocVQA`):** `datasets.py` previously inferred `field["kind"]` from `clean_ans[0]` (the ground-truth answer) instead of the question or explicit schema.
3. **Oracle conflict routing in evaluation:** `arb_eval.py` filtered `conflict=True` questions before scoring, and `gpu_arbiter.py` skipped whole documents containing `conflict` flags. The 540 Track C conflict questions were evaluated under rules (`528 person`, `12 faulty`), not through a single blind mixed-stream policy.

## What was preserved vs. rebuilt

- **Preserved (read-only exploratory archive):** `docs/exploratory/starshot-*` score logs and SVGs, plus the earlier private snapshot.
- **Reused ONLY where clean:** Raw frozen `bharatgenai/Patram1.5-7B` Stage-1 reads (`agree.look` + `agree.look_again` + multi-view probes) were generated with zero trained models and zero contaminated triggers; they are re-indexed strictly by original dataset partition (`original_train` ONLY for any fitting/calibration; official `test`/`eval` strictly for evaluation).
- **Discarded from submission:** All earlier `starshot-*.json` weights, `starshot-arb-s1.json`, Stage-2 `41040` selections made by the contaminated trigger, and all previously published Starshot headlines.
