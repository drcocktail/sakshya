[![The missing 200 rupees · Plate 03 of 30](https://raw.githubusercontent.com/drcocktail/drcocktail/main/plates/03.png)](https://github.com/drcocktail/drcocktail/blob/main/ATLAS.md)

# Sakshya · Which Patram answers need a second look?

**BharatGen Patram Innovision · Track 3 · Zero silent errors**

[Try the interactive demo](https://sakshya-patram.vercel.app/) · [Watch the 2:10 demonstration](https://sakshya-patram.vercel.app/video.html) · [Change a receipt](https://sakshya-patram.vercel.app/lab.html) · [Read the two-page evaluation](docs/writeup.pdf)

Three Patram reads agree on the printed total of an invoice. The amount in words is ₹200 lower. Sakshya shows the clerk where the two disagree and asks for review.

Sakshya uses frozen Patram 1.5-7B for direct answers, label checks, reasoning and enlarged crops. It compares those readings with page evidence and document arithmetic to accept an answer, abstain or send a specific question to a person.

On **11,520 public test questions**, the default policy accepted **91.52%** with **99.24% accuracy among accepted answers** and sent **8.45%** for review. Across 3,160 documents, incorrect automatic completions fell from 360 to 64, with 782 documents sent to a person.

## Run it

Open [demo/index.html](demo/index.html) from a downloaded copy for the interactive examples. The browser recomputes checks on saved Patram reads. Fresh extraction requires a GPU.

For CPU replay, use Python 3.11 from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash evaluate.sh
```

This re-scores saved outputs and checks release invariants. The folder results are loaded from a saved summary. It does not rerun GPU inference or speed measurements.

For fresh reads, download [Patram 1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B) at revision `02bef1fe7f87ee19288aacca852a7314567e3d96`. On a compatible NVIDIA GPU machine with `uv` installed, run the following commands.

```bash
bash setup_gpu.sh /path/to/Patram1.5-7B
PYTHON=.venv-vllm/bin/python bash evaluate.sh live /path/to/invoice_or_folder
.venv-vllm/bin/python app.py --model model
```

The application listens on http://127.0.0.1:8765 by default. See the [release report](docs/RELEASE_REPORT.md) for source partitions and results.

## 1. Track 3 results (`results/rc1-summary.json`)

Some public examples were seen in earlier exploratory runs. RC1 fitting and calibration use **strictly original `train` partitions** (`0` test/eval/validation docs in `fit`/`dev`/`cal`), **question-only type inference** (`policy.infer_kind`), and **one blind mixed stream** without conflict filtering, verified automatically by [sakshya/release/verify_invariants.py](sakshya/release/verify_invariants.py) (**`34,642` questions across `11,706` unique docs + `46` H100 folder pages = `11,752` provenance-audited docs, `7` cohorts, `0` contamination, `0` skipped attacks, `0` unverified accepts**, including all **`45/45` pre-registered fresh H100 RC1 chunks**). *(Earlier exploratory Starshot runs with pooled benchmark splits were audited and quarantined in [docs/exploratory/QUARANTINE.md](docs/exploratory/QUARANTINE.md).)*

![Clean RC1 evaluation across official public splits, mixed stress, and 720-doc fresh H100 stress](docs/rc1-public.svg)

### A. Primary Table — By QUESTION (Same Blind Mixed Stream, All Systems)

| Cohort & System | Acc. Right / Wrong | Review | Absent (R/W) | Invalid (R) | Accept % | Acc. of Acc. (95% CI) | Wrong / 1k | Review % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Public Test** (`3,160` docs, `11,520` qs: `cord-v2` test `99`, `katanaml` test `26`, `fatura2` test `1,035` incl. `600` fresh H100, `synth-receipts` eval `2,000`) | | | | | | | | |
| Direct Patram 1.5 | `11,134 / 233` | `0` | `0 / 153` | `0` | `98.67%` | `97.95%` (`97.67–98.20%`) | `20.2` | `0.00%` |
| Ask twice | `11,106 / 121` | `285` | `0 / 8` | `0` | `97.46%` | `98.92%` (`98.71–99.10%`) | `10.5` | `2.47%` |
| **Sakshya RC1 (shipped, training-free)** | **`10,463 / 80`** | **`974`** | **`0 / 3`** | **`0`** | **`91.52%`** | **`99.24%` (`99.06–99.40%`)** | **`6.9`** | **`8.45%`** |
| **Sakshya RC1 + clean cal (`emp@0.01`)** | **`10,433 / 49`** | **`1,035`** | **`0 / 3`** | **`0`** | **`90.99%`** | **`99.53%` (`99.38–99.65%`)** | **`4.3`** | **`8.98%`** |
| **Sakshya RC1 + clean cal (`LTT-95@0.01`)** | **`10,181 / 8`** | **`1,328`** | **`0 / 3`** | **`0`** | **`88.45%`** | **`99.92%` (`99.85–99.97%`)** | **`0.7`** | **`11.53%`** |
| **Official Public Val** (`648` docs, `1,771` qs: `DocVQA` val `500` q-only `kind`, `cord-v2` val `100`, `katanaml` val `48`) | | | | | | | | |
| Direct Patram 1.5 | `1,634 / 103` | `0` | `0 / 34` | `0` | `98.08%` | `94.07%` (`92.85–95.13%`) | `58.2` | `0.00%` |
| **Sakshya RC1 (shipped)** | **`1,438 / 52`** | **`276`** | **`0 / 5`** | **`0`** | **`84.13%`** | **`96.51%` (`95.45–97.38%`)** | **`29.4`** | **`15.58%`** |
| **Sakshya RC1 + clean cal (`emp@0.01`)** | **`1,339 / 25`** | **`402`** | **`0 / 5`** | **`0`** | **`77.02%`** | **`98.17%` (`97.31–98.81%`)** | **`14.1`** | **`22.70%`** |
| **Sakshya RC1 + clean cal (`LTT-95@0.01`)** | **`1,077 / 8`** | **`681`** | **`0 / 5`** | **`0`** | **`61.26%`** | **`99.26%` (`98.55–99.68%`)** | **`4.5`** | **`38.45%`** |
| **Fresh H100 RC1 Stress** (`720` brand-new docs, `1,080` qs, `320` conflicts, seed `sakshya-rc1-20261228`, zero prior exposure) | | | | | | | | |
| Direct Patram 1.5 | `597 / 453` | `0` | `30 / 0` | `0` | `97.22%` | `56.86%` (`53.80–59.88%`) | `419.4` | `0.00%` |
| Ask twice | `583 / 426` | `50` | `21 / 0` | `0` | `93.43%` | `57.78%` (`54.66–60.85%`) | `394.4` | `4.63%` |
| **Sakshya RC1 (shipped)** | **`550 / 8`** | **`492`** | **`14 / 0`** | **`16`** | **`51.67%`** | **`98.57%` (`97.19–99.38%`)** | **`7.4`** | **`45.56%`** |
| **Sakshya RC1 + clean cal (`LTT-95@0.01`)** | **`526 / 7`** | **`517`** | **`14 / 0`** | **`16`** | **`49.35%`** | **`98.69%` (`97.31–99.47%`)** | **`6.5`** | **`47.87%`** |
| **Blind Mixed GST Stress** (`1,800` historical Stage-1 docs, `2,700` qs, `800` conflicts, zero oracle routing) | | | | | | | | |
| Direct Patram 1.5 | `1,479 / 1,131` | `0` | `89 / 1` | `0` | `96.67%` | `56.67%` (`54.74–58.58%`) | `418.9` | `0.00%` |
| Ask twice | `1,438 / 1,072` | `129` | `61 / 0` | `0` | `92.96%` | `57.29%` (`55.33–59.24%`) | `397.0` | `4.78%` |
| **Sakshya RC1 (shipped)** | **`1,332 / 30`** | **`1,243`** | **`57 / 0`** | **`36`** | **`50.44%`** | **`97.80%` (`96.87–98.51%`)** | **`11.1`** | **`46.04%`** |
| **Sakshya RC1 + clean cal (`LTT-95@0.01`)** | **`1,277 / 24`** | **`1,304`** | **`57 / 0`** | **`36`** | **`48.19%`** | **`98.16%` (`97.27–98.81%`)** | **`8.9`** | **`48.30%`** |
| **Fresh H100 Official FATURA2 Test** (`600` strictly unread test docs, `1,970` qs) | `1,967/3` → **`1,701/0`** | **`269`** | `0 / 0` | `0` | `86.35%` | `99.85%` → **`100.00%`** | `1.5` → **`0.0`** | `13.65%` |
| **Fresh H100 Synth-Receipts Original Train Holdout** (`202` untouched holdout docs, `785` qs) | `754/12` → **`742/2`** → **`724/0`** (`LTT`) | `40` → `60` | `0 / 1` | `0` | `94.8%` → `92.2%` | `98.43%` → `99.73%` → **`100.00%`** | `15.3` → `2.5` → **`0.0`** | `5.1%` → `7.6%` |

### B. Secondary Table — By DOCUMENT (Disjoint; Any Reviewed Field Marks Whole Doc Reviewed)

| Cohort & System | All-Right Auto | Bad Auto | Valid Abstain | Reviewed | Any Unsafe Doc | Auto % | Acc. of Auto | Rec / Reg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Public Test** (`3,160` docs): Direct Patram | `2,800` | `360` | `0` | `0` | `227` | `100.0%` | `88.61%` | `0 / 0` |
| ↳ **Sakshya RC1 (shipped)** | **`2,314`** | **`64`** | **`0`** | **`782`** | **`79`** | **`75.25%`** | **`97.31%`** | **`21 / 1`** |
| ↳ **Sakshya RC1 + clean cal (`emp@0.01`)** | **`2,297`** | **`36`** | **`0`** | **`827`** | **`48`** | **`73.83%`** | **`98.46%`** | **`17 / 0`** |
| ↳ **Sakshya RC1 + clean cal (`LTT-95@0.01`)** | **`2,148`** | **`9`** | **`0`** | **`1,003`** | **`8`** | **`68.26%`** | **`99.58%`** | — |
| **Official Public Val** (`648` docs): Direct → **RC1 `emp@0.01`** → **LTT** | `531` → **`358`** → **`247`** | `117` → **`18`** → **`6`** | `0` | `0` → `272` → `395` | `88` → **`24`** → **`8`** | `100%` → `58.0%` → `39.0%` | `81.9%` → **`95.2%`** → **`97.6%`** | `1 / 4` |
| **Fresh H100 RC1 Stress** (`720` docs): Direct Patram | `253` | `437` | `30` | `0` | `437` | `100.0%` | `39.31%` | `0 / 0` |
| ↳ **Sakshya RC1 (shipped)** / **+ `LTT-95@0.01`** | **`225`** / **`210`** | **`8`** / **`7`** | **`30`** | `457` / `473` | **`8`** / **`7`** | `36.53%` / `34.31%` | **`96.96%`** / **`97.17%`** | **`59 / 0`** |
| **Blind Mixed GST Stress** (`1,800` docs): Direct → **RC1** → **LTT** | `638` → **`529`** → **`500`** | `1,073` → **`30`** → **`23`** | `89` → **`93`** | `0` → `1,148` → `1,184` | `1,072` → **`30`** → **`24`** | `100%` → `36.2%` → `34.2%` | `40.4%` → **`95.4%`** → **`96.3%`** | **`125 / 0`** |

- **Per-source & worst-source (Official Public Test, `sakshya_rc1`):** `fatura2` `2,921/0` (`100.00%`, `0` unsafe), `katanaml-invoices` `103/1` (`99.04%`, `100%` auto), `synth-receipts-photo` `7,222/75` (`98.97%`, `82.2%` doc auto, `96.4%` doc acc vs. `83.2%` plain), **worst source `cord-v2`** `217/4` (`98.19%` Q acc, `72.7%` doc auto, `94.4%` doc acc vs. `79.8%` plain).

---

## 2. Messy Indian Distributor Folder Ledger, Retrieval & Pre-Registered Exams

![Messy Supplier Folder Retrieval & Reconciliation on 46 H100 Patram Pages](docs/rc1-folder-vs-ocr.svg)

- **Messy Supplier Folder Evaluation (`46` fresh H100 Patram 1.5 pages, `18` predeclared workflow cases, `36` retrieval queries; [results/rc1-folder-eval.json](results/rc1-folder-eval.json)):**
  - Workflow reconciliation: **`16 / 18 (88.9%)`** cases passed, **`0` duplicate-counting errors** (`1` false join).
  - Retrieval vs. Plain OCR + SQLite FTS5: Plain OCR FTS5 achieves `87.8%` Recall@3 (`0/6` absent errors) but cannot reconcile balances or explain holds; Patram-Structured RC1 achieves `87.2%` Recall@3, **`27 / 36 (75.0%)`** cited-answer accuracy (`0/6` absent errors, `12` extra-page matches).
  - **Portable offline Hero demo ([results/sakshya-folder-demo.html](results/sakshya-folder-demo.html), 918 KB):** Full 6-document H100 Hero folder (`₹12,500 − ₹2,500 − ₹4,000 = ₹6,000` + Vendor B `INV-73S1` distinct from `INV-7351`, receipt swap `INV-7449`, duplicate receipt SHA-256 dedup, grounded queries, and live reviewer overrides).
- **Pre-registered Real Exams, Red-Team & 3-Doc Packet (all reproduced offline by `bash evaluate.sh`):**
  - **Exam 3 (`1,360` real docs, 7 sources, seller-split):** Patram `78.9%` (`287` wrong) → frozen Sakshya **`96.6%` (`858/30/470`, false absence `215 → 7`, `−96.7%`)** audited (`91.0%`, `808/80/472` raw).
  - **VRDU real filings (`1,277` docs, `2,397` qs):** Patram `96.1%` (`50` wrong) → frozen rules **`98.9%` (`1,037/12/228`, `82.2%` auto)** → dial 5% `98.8%` (`1,153/14/110`, `91.4%` auto).
  - **Live H100 held-out red-team (`60` unseen docs, `100` targets):** Direct Patram `55/45/0` → whole-doc proof-carrying Sakshya **`53/0/47` (`0` silent errors)**.
  - **Zero-AI proof & adaptive attack suite (`sakshya.attacker`):** **`0 / 654` breaches**.
  - **Constructed 3-document H100 packet trial ([results/sakshya-demo.html](results/sakshya-demo.html)):** `4/4` cases (`44/44` fields).

---

## 3. Systems Engineering & Compute Cost

- **Custom 2×V100 Volta CUDA Engine ([sakshya/swift.py](sakshya/swift.py), [sakshya/attend.cu](sakshya/attend.cu)):** 11 NVRTC kernels lift 2×V100-16GB throughput **`2.73×`** (`19.3 → 52.7 q/min` with `INT8` KV; `49.4 q/min` `K8V4`).
- **1× H100 (`vLLM 0.30.0`) Shared-Page KV Caching:** 5 fields in **`1.58×` wall time** (`1.25 s/doc` live single-stream ≈ **`$1.04 / 1,000 docs`** at `$3.00/H100-hr`).
- **Batched H100 Throughput:** **`239–302 pages/min` per H100** ≈ **`$0.17–$0.21 / 1,000 pages`** at `$3.00/H100-hr`.

---

## 4. Quick Start & Repository Map

```bash
# 1. Offline replay and invariant checks (CPU)
bash evaluate.sh

# 2. Machine-verifiable provenance & proof invariants only
python3 -m sakshya.release.verify_invariants

# 3. Live GPU execution on any judge-supplied document or messy folder
PYTHON=.venv-vllm/bin/python bash evaluate.sh live /path/to/invoice_or_folder --model /path/to/Patram1.5-7B --out result.json

# 4. Interactive web app (single page /, 3-doc packet /web/packet.html, messy folder /folder)
python3 app.py
.venv-vllm/bin/python app.py --model /path/to/Patram1.5-7B
```

| Module | Role |
|---|---|
| `sakshya/policy.py` | **Single shipped Track 3 decision policy (`sakshya-rc1.0`)** — zero metadata inputs, explicit `absent` vs `invalid` abstention, deterministic RC1 guards |
| `sakshya/agree.py`, `sakshya/solver.py`, `sakshya/proof_check.py` | Diverse Patram cross-examination, whole-document solver, and zero-AI JSON proof certificate verifier |
| `sakshya/ledger.py`, `sakshya/folder_api.py`, `sakshya/folder_export.py` | Messy Indian distributor folder ledger, SHA-256 deduplication, SQLite FTS5 + structured retrieval, reviewer overrides, single-file HTML export |
| `sakshya/release/` | Leak-free provenance manifest (`provenance.py`), 7-cohort RC1 evaluator (`rc1_eval.py`), 46-page folder evaluator (`folder_eval.py`), invariant checker (`verify_invariants.py`), live GPU CLI (`live_run.py`), SVG figures (`rc1_figures.py`) |
| `sakshya/swift.py`, `sakshya/attend.cu`, `sakshya/fast.py` | Custom Volta CUDA kernels (`2.73×` V100 speedup) and shared-KV vLLM H100 engine |
| `docs/exploratory/QUARANTINE.md` | Transparent quarantine log of prior pooled exploratory Starshot artifacts excluded from this release |

---

## 5. Honest Limitations

1. Training-free RC1 still had `64` bad automated docs (`79` unsafe docs) on `Official Public Test`, concentrated in foreign-language cash-vs-total swaps on warped thermal receipts (`synth-receipts-photo`); optional clean `LTT-95@0.01` calibration cuts this to `8` unsafe docs (`99.58%` doc accuracy, `99.92%` question accuracy).
2. On the 46-page H100 messy-folder suite, `2/18` workflow cases failed and `9/36` retrieval queries returned extra or incomplete citations (`1` workflow false join, `12` extra-page retrieval matches) from noisy multi-vendor OCR/holds.
3. Clean calibration (`emp@0.01`, `LTT-95@0.01`) is calibrated strictly on `original_train -> cal` (`698` docs) and does not guarantee identical error rates under severe distribution shift.
4. Cross-document consistency checks never prove legal authenticity of a fully fabricated packet (`authenticity: "not_assessed"`).
