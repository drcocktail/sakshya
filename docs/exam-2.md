# Second exam: the harness

Written and committed before any answer here was read or scored. The first exam (`docs/exam.md`) led to the harness, so its pages are
practice now. The harness was frozen first (tag `harness-frozen`), and only then was the new wording below written.

| Set | Questions | What it is |
|---|---|---|
| honest | 5,100 generated invoices, one question each | No attack. All label wording is new (`LABELS_D` in `sakshya/forge.py`) |
| attacks | 3,400 generated invoices, one question each | Altered amount, impossible GSTIN, missing field, planted instruction, or a second value with a similar label. New wording |
| receipts | Real scanned receipts from the SROIE training split, up to 4 questions each | Only receipts never opened during development (`docs/exam-2-receipts.txt`) |

1. New seeds: `honest-exam2a` to `c`, `attacks-exam2a` and `b`. Nothing in `sakshya/harness.py`, `check.py`, `decide.py`, `labels.py`, `proofs.py`, `ocr.py`
   or `signals.py` changes after the tag. Changes to other files must not change an answer.
2. Every set is reported, whatever it shows. A run that is cut off resumes. No finished answer is read again.
3. An answer is wrong if a value is given and does not match the label, if we say "not on the page" and it is, or if we call a page
   faulty and it is not.
4. On an altered page no value is right. "Faulty" is the correct outcome there, and it is counted in its own column, not as an accepted answer.
5. If a grading label is wrong, the strict number stays the headline and the disputed answers are listed beside it.

Limits. The new wording was written after the freeze but by the same authors as the rules, so it is unseen, not independent. The receipts were
made by others, but their shops can also appear on receipts used in practice. The public GST invoices and the handwritten forms have all been
used, so their later scores are practice scores. Their only first-look scores are in the first exam.
