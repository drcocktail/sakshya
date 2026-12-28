# Sakshya RC1 · Dataset provenance and results

## 3. Dataset Provenance Summary (`results/rc1-provenance.jsonl.gz` — `11,752` docs)

| Source | Original Partition → Clean Role | Count | License |
|---|---|---:|---|
| `cord-v2` (`naver-clova-ix/cord-v2`) | `train` → `fit/dev/cal` (`479/154/163`), `validation` → `official_validation` (`100`), `test` → `official_test` (`99`) | `995` | CC BY 4.0 |
| `katanaml-invoices` (`katanaml-org/invoices-donut-data-v1`) | `train` → `fit/dev/cal` (`252/89/76`), `validation` → `official_validation` (`48`), `test` → `official_test` (`26`) | `491` | MIT |
| `fatura2` (`mathieu1256/FATURA2-invoices`) | `train` → `fit/dev/cal` (`1,568/428/569`), `test` → `official_test` (`1,035`, incl. `600` fresh H100) | `3,600` | CC BY 4.0 |
| `synth-receipts-photo` (`HuggingFace/synthetic-receipts-ocr`) | `train` → `fit/dev/cal/holdout_train` (`457/188/153/202`, all `1,000` fresh H100), `eval` → `official_test` (`2,000`) | `3,000` | Apache 2.0 |
| `docvqa` (`lmms-lab/DocVQA`, q-only `kind`) | `train` → `fit/dev/cal` (`342/133/125`), `validation` → `official_validation` (`500`) | `1,100` | Apache 2.0 |
| `rc1-stress` (`sakshya/rc1-stress-seed-sakshya-rc1-20261228`) | `constructed_rc1` → `custom_test` (`720`, all fresh H100) | `720` | Apache 2.0 |
| `rc1-folder` (`sakshya/rc1-folder-seed-sakshya-folder-rc1-20261228`) | `constructed_rc1` → `custom_test` (`46` distinct H100 pages) | `46` | Apache 2.0 |
| `historical-gst-stress` (`starshot-c1-frozen-stage1`) | `constructed_historical` → `historical_stress_eval` (`1,800`, never in `fit`/`cal`) | `1,800` | Apache 2.0 |

---

## 4. Verified Results Across All 7 RC1 Cohorts & Folder Evaluation

### A. Primary Table — By QUESTION (`results/rc1-summary.json`)

| Cohort | System | Acc. Right / Wrong | Review | Absent (R/W) | Invalid (R) | Accept % | Acc. of Acc. (95% CI) | Wrong / 1k | Review % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Public Test** (`3,160` docs, `11,520` qs) | Direct Patram 1.5 | `11,134 / 233` | `0` | `0 / 153` | `0` | `98.67%` | `97.95%` (`97.67–98.20%`) | `20.2` | `0.00%` |
| | Ask twice | `11,106 / 121` | `285` | `0 / 8` | `0` | `97.46%` | `98.92%` (`98.71–99.10%`) | `10.5` | `2.47%` |
| | **Sakshya RC1 (shipped)** | **`10,463 / 80`** | **`974`** | **`0 / 3`** | **`0`** | **`91.52%`** | **`99.24%` (`99.06–99.40%`)** | **`6.9`** | **`8.45%`** |
| | **Sakshya RC1 + cal (`emp@0.01`)** | **`10,433 / 49`** | **`1,035`** | **`0 / 3`** | **`0`** | **`90.99%`** | **`99.53%` (`99.38–99.65%`)** | **`4.3`** | **`8.98%`** |
| | **Sakshya RC1 + cal (`LTT-95@0.01`)** | **`10,181 / 8`** | **`1,328`** | **`0 / 3`** | **`0`** | **`88.45%`** | **`99.92%` (`99.85–99.97%`)** | **`0.7`** | **`11.53%`** |
| **Official Public Val** (`648` docs, `1,771` qs) | Direct Patram 1.5 | `1,634 / 103` | `0` | `0 / 34` | `0` | `98.08%` | `94.07%` (`92.85–95.13%`) | `58.2` | `0.00%` |
| | **Sakshya RC1 (shipped)** | **`1,438 / 52`** | **`276`** | **`0 / 5`** | **`0`** | **`84.13%`** | **`96.51%` (`95.45–97.38%`)** | **`29.4`** | **`15.58%`** |
| | **Sakshya RC1 + cal (`emp@0.01`)** | **`1,339 / 25`** | **`402`** | **`0 / 5`** | **`0`** | **`77.02%`** | **`98.17%` (`97.31–98.81%`)** | **`14.1`** | **`22.70%`** |
| | **Sakshya RC1 + cal (`LTT-95@0.01`)** | **`1,077 / 8`** | **`681`** | **`0 / 5`** | **`0`** | **`61.26%`** | **`99.26%` (`98.55–99.68%`)** | **`4.5`** | **`38.45%`** |
| **Fresh H100 RC1 Stress** (`720` docs, `1,080` qs, `320` conf) | Direct Patram 1.5 | `597 / 453` | `0` | `30 / 0` | `0` | `97.22%` | `56.86%` (`53.80–59.88%`) | `419.4` | `0.00%` |
| | Ask twice | `583 / 426` | `50` | `21 / 0` | `0` | `93.43%` | `57.78%` (`54.66–60.85%`) | `394.4` | `4.63%` |
| | **Sakshya RC1 (shipped)** | **`550 / 8`** | **`492`** | **`14 / 0`** | **`16`** | **`51.67%`** | **`98.57%` (`97.19–99.38%`)** | **`7.4`** | **`45.56%`** |
| | **Sakshya RC1 + cal (`LTT-95@0.01`)** | **`526 / 7`** | **`517`** | **`14 / 0`** | **`16`** | **`49.35%`** | **`98.69%` (`97.31–99.47%`)** | **`6.5`** | **`47.87%`** |
| **Blind Mixed GST Stress** (`1,800` docs, `2,700` qs, `800` conf) | Direct → **RC1** → **LTT@0.01** | `1,479/1,131` → **`1,332/30`** → **`1,277/24`** | `0 → 1,243 → 1,304` | `89/1 → 57/0` | `0 → 36` | `96.7% → 50.4% → 48.2%` | `56.67% → 97.80% → 98.16%` | `418.9 → 11.1 → 8.9` | `0% → 46.0% → 48.3%` |
| **Fresh H100 FATURA2 Test** (`600` docs, `1,970` qs) | Direct → **Sakshya RC1** | `1,967/3` → **`1,701/0`** | `0 → 269` | `0 / 0` | `0` | `100% → 86.35%` | `99.85% → 100.00%` | `1.5 → 0.0` | `0% → 13.65%` |
| **Fresh H100 SREC Train Holdout** (`202` docs, `785` qs) | Direct → **RC1** → **LTT@0.01** | `754/12` → **`742/2`** → **`724/0`** | `0 → 40 → 60` | `0/19 → 0/1` | `0` | `97.6% → 94.8% → 92.2%` | `98.43% → 99.73% → 100.00%` | `15.3 → 2.5 → 0.0` | `0% → 5.1% → 7.6%` |
| **Clean Train Dev** (`992` docs, `3,249` qs) | Direct → **RC1** → **`emp@0.01`** | `3,136/69` → **`2,867/36`** → **`2,828/26`** | `0 → 344 → 393` | `0/44 → 0/2` | `0` | `98.7% → 89.4% → 87.8%` | `97.85% → 98.76% → 99.09%` | `21.2 → 11.1 → 8.0` | `0% → 10.6% → 12.1%` |

### B. Secondary Table — By DOCUMENT & Messy Folder Eval

- **Official Public Test (`3,160` docs):** Direct `2,800/360` (`88.61%`, `227` unsafe) → **RC1** `2,314/64/0/782` (`75.25%` auto, `97.31%` acc, `21/1` rec/reg) → **`emp@0.01`** `2,297/36/0/827` (`73.83%` auto, `98.46%` acc, `17/0` rec/reg) → **`LTT-95@0.01`** **`2,148/9/0/1,003` (`68.26%` auto, `99.58%` acc, only `8` unsafe docs!)**.
- **Fresh H100 RC1 Stress (`720` docs):** Direct `253/437/30/0` (`39.31%`, `437` unsafe) → **RC1** `225/8/30/457` (`36.53%` auto, `96.96%` acc, `8` unsafe, **`59` recoveries / `0` regressions**) → **`LTT-95@0.01`** `210/7/30/473` (`97.17%` acc, `7` unsafe).
- **Fresh H100 FATURA2 Test (`600` docs):** Direct `597/3` (`99.50%`) → **RC1** **`381/0/0/219` (`63.50%` auto, `100.00%` acc, `0` unsafe)**.
- **Fresh H100 SREC Train Holdout (`202` docs):** Direct `174/28` (`86.14%`) → **RC1** `166/2/0/34` (`83.17%` auto, `98.81%` acc, `2/0` rec/reg) → **`LTT-95@0.01`** **`152/0/0/50` (`75.25%` auto, `100.00%` acc, `0` unsafe)**.
- **Messy Indian Distributor Folder (`results/rc1-folder-eval.json`, `46` H100 pages, `18` workflow cases, `36` queries):** **`16/18 (88.9%)`** workflow cases passed, `0` duplicate errors, `1` workflow false join; Plain OCR FTS5 `87.8%` Recall@3 (`0/6` absent errors) vs. Patram-Structured RC1 `87.2%` Recall@3, **`27/36 (75.0%)`** cited-answer accuracy (`0/6` absent errors, `12` extra-page retrieval matches).
- **Pre-registered Exams & Red-Team (`bash evaluate.sh`):** Exam 3 (`96.6%`, false absence `215 → 7`, `−96.7%`), VRDU filings (`98.9%` frozen / `98.8%` dial), H100 held-out red-team (`53/0/47`), adaptive proof suite (`0/654` breaches), 3-doc H100 packet (`4/4` cases, `44/44` fields).

