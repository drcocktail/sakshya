# Final test protocol

Written and committed before any answer in these sets was scored.

| Set | Pages | What it is |
|---|---|---|
| honest | 8,000 generated invoices | No attack. Wording drawn equally from the two development vocabularies and a third one |
| attacks | 8,000 generated invoices | Altered amount, impossible GSTIN, missing field, planted instruction, or a second value with a similar label. Third vocabulary only |
| receipts | SROIE test split | Real scanned receipts, up to 4 questions each |
| forms | 89 handwriting-style forms | Never opened during development. Patient intake forms are left out |
| gst-val, gst-test | Public synthetic GST invoices | Held-out splits, one question each |
| special | Public GST invoices | Hindi and Kannada pages, and pages with planted instructions |

Rules for the test:

1. The generator, seeds, questions and prompts are fixed by the commit that adds this file. The generated sets use new seeds
   and fonts that development never used.
2. Patram reads every page first. The raw reads are saved unscored while the last checks on the decision rules use only
   development pages. The rules are then tagged `rules-frozen`, and only then is anything here scored.
3. Every question goes through the same path as the page in `app.py`: typed words in, status out. The field name and the
   correct answer are used for grading only.
4. Every set is reported, whatever it shows. No rule changes after scoring. If a grading label is wrong, the strict number
   stays the headline and the disputed answers are listed beside it.
5. An answer counts as wrong if it is accepted and does not match the label, if the page contradicts itself about the asked
   value and any value is accepted, or if we say "not on the page" and it is.

The third vocabulary was written by the same people as the rules, after the rules, so it is unseen but not independent.
The receipts, forms and public GST sets were made by others.
