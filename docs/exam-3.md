# Third exam: real documents only

Written before any page in it was shown to Patram.

The first two exams were mostly invoices we drew ourselves. A generator can only test what its author imagines, so this exam
contains nothing we drew. `python -m sakshya.real` downloads every page from its publisher.

| Source | What it is | Who wrote the answers | Licence as published |
|---|---|---|---|
| [ReceiptBench](https://huggingface.co/datasets/T0rl/ReceiptBench), Indian pages | Photos and PDFs of real taxi, rail, flight, hotel, toll, fuel and restaurant bills | A paid annotation service, reviewed in batches by the authors | MIT |
| [WildReceipt](https://github.com/open-mmlab/mmocr), Indian pages | Phone photos of restaurant and shop receipts from Delhi, Mumbai, Chennai, Surat and other cities, picked out by eye | The dataset's authors | None stated for the photos |
| [Tractor quotations](https://www.kaggle.com/datasets/keshavgoyal1404/invoice-dataset) | Scans of dealers' quotations from many states, often filled in by hand, in English, Hindi, Marathi, Kannada and more. Customers are greyed out | Nobody: see "Pages without answers" | MIT, as stated by the uploader, who may not own the scans |
| [Medicine wholesalers' invoices](https://www.kaggle.com/datasets/dhruvasingh/medical-bills-dataset), the real scans only | GST invoices from many wholesalers, mostly to one shop in Surat, stamped and written over | Nobody typed them, but a box marks where each value is | MIT there, CC BY 4.0 [at its source](https://huggingface.co/datasets/rajdeepsingh67/indian-pharmacy-invoices) |
| [Indian Grocery Tax Invoices](https://www.kaggle.com/datasets/surajitsadhukhan/indian-grocery-tax-invoice-image-dataset) | Phone photos of real wholesale GST invoices, folded and signed | Nobody | CC BY 4.0 |
| ReceiptBench, 500 pages from elsewhere | The same kinds of page, mostly American, Egyptian and Canadian | As above | MIT |
| [VRDU ad-buy forms](https://github.com/google-research-datasets/vrdu), 300 first pages | Contracts and invoices that TV stations filed with the US regulator | Human annotators, for Google Research | None stated |

We republish no page from any source.

## Rules

1. **Two halves, split by seller.** A seller's pages are all practice or all test, so no layout seen in practice is in the test.
   ReceiptBench sellers are matched by the first word of their name, tractor dealers and medicine wholesalers by the GSTIN on the page.
   Where the GSTIN could not be read, the page stays in the test, is marked `seller_unknown`, and is scored separately,
   because its seller may also appear in practice.
2. **The test half is opened once** for each frozen version of the harness: here, the version tagged `harness-2-frozen`.
3. **A blank label asks nothing.** We found pages that print a bill number while the label is blank.
   Questions with no answer on the page ask for a passport or chassis number.
4. **A GSTIN label that fails its own check digit is dropped** and counted.
5. **Published labels contain mistakes.** ReceiptBench reports 98.7% accuracy. Every score is given twice:
   against the labels exactly as published, and after an audit.
6. **The audit is blind.** Where an answer and a label differ, the page is shown with both values in random order, without saying which is which.
   The choices are first, second, both or neither. An equal number of agreeing answers is mixed in. Every ruling is saved.

## Pages without answers

The tractor, medicine and grocery pages can still measure what matters most: of the answers the harness gives, how many are wrong.
Every answer it gives is checked against the page. The share sent to a person needs no labels.
On the medicine invoices the publisher's box shows where the right value is, so an answer taken from anywhere else is caught.

Before Patram saw any of them, 153 of these pages moved from the test half to practice: 52 tractor quotations and 101 medicine invoices,
all from sellers that the split rule assigns to practice. We read their answers by eye and saved them in `sakshya/by_eye.json`, with a value
left out where it was not plain. For 283 values typed from the medicine invoices, a separate OCR reading of the publisher's box agreed on 262.
On the other 21 it read nothing or only fragments. Two dates whose fragments conflicted with ours were dropped. The tractor values had no second reader.

## What practice was for

The harness under test is `sakshya/agree.py`. Every rule and limit in it was designed while looking at its results on the 2,001 practice questions
and on 600 invoices we drew, so practice results are not evidence of how well it works. The last practice score, after our check by eye, was
7 wrong of 1,550 answers given with 21.4% sent to a person. Patram alone was wrong on 84 of 1,973. We expect the test to be worse.

Changes made during practice, all before the test half was opened:

- **Labels.** 44 practice answers were checked by eye where Patram and the label differed (`sakshya/audit.json`). Some labels were wrong, some questions had two fair answers.
- **Questions.** The question for a contract now says "order or contract number", because the forms print either. 80 questions for a number were dropped where the label was not a bill number.
- **Grader.** Trailing times are ignored after a date, and an amount in words equals the same amount in figures.
- **Pages.** Long receipts were downloaded again at a readable width.

Tried and dropped, because each stopped far more right answers than wrong ones: asking whether the line names a different thing, asking whether
another line fits better, and a form with the easily confused fields side by side.

## A second version, frozen before the test was scored

The first version, `harness-2-frozen`, answered the whole test on 26 December. **Nobody has scored or looked at those answers.** That afternoon we went back to
practice and found that most of what it sent to a person had been right all along: in 248 of the 316 documents it held back, every first answer from Patram was right.

So we added a second look, tagged `harness-3-frozen`. It runs only when one check has stopped a value, and asks about what that check doubted:

| What stopped it | What is asked | What lets it through |
|---|---|---|
| Two reads agree and one differs | Patram is shown both answers, in both orders, and reads three enlarged parts of the page | It picks the same answer both times, and a part shows it |
| The close look did not show the value | The three enlarged parts | At least one shows it, no more differ than agree, and Patram had not said the print matches another value |
| The line seems old, or an instruction | The same question with the choices reversed | It is called an ordinary line this time |
| The sums do not add up | Nothing | The missing amount itself is printed on the page, such as a fee |

The rules were chosen on practice pages with 1,823 extra reads. On those same pages, after our check by eye:

| Whole documents | Right | Wrong | To a person |
|---|---:|---:|---:|
| Real, first version | 467 | 5 | 316 |
| Real, with the second look | 591 | 8 | 189 |
| Tampered drawings, first version | 113 | 11 | 276 |
| Tampered drawings, with the second look | 140 | 14 | 246 |

**Correction, 26 December, before the second look had read a single test page.** A code review found that this version could give a value whose printed line
nobody had checked. When two reads agree and one differs, the first round stops before the close look, and the second look settled the tie without going back
for it. It also accepted a gap in the sums when the missing amount matched a tax or a quantity. `harness-3-frozen` is therefore withdrawn and was never run on the test.

A check that was not made now counts as a failed check. On the same practice pages, with the reads we have:

| Whole documents | Right | Wrong | To a person |
|---|---:|---:|---:|
| Real, corrected | 555 | 7 | 226 |
| Tampered drawings, corrected | 138 | 14 | 248 |

### The version that takes the test: `harness-4-frozen`

The skipped reads were then made on practice pages (461 of them), and a second review added or tightened these rules:

- When all three reads differ, Patram compares two of them in both orders. The one it picks both times must also be seen on an enlarged part of the page, with no part showing anything else.
- Sums that do not add up are read again from an enlarged lower part of the page. That clears the doubt only if the new amounts add up to the same total.
- One tax copied into two boxes on a bill without GST is counted once.
- A tax number that fails its own check digit is corrected only when the close look shows a valid one that differs by a single character. If every read and the close look agree on
  the impossible number, the page is **rejected as faulty**. That is counted on its own, never as a right answer.
- A money value settled in the second round must also have had its sums checked.

We tried rejecting pages whose sums fail twice, and dropped it: on practice, it rejected 11 real pages, and on 10 of them Patram had the total right.

| Whole practice documents | Right | Wrong | To a person | Rejected as faulty |
|---|---:|---:|---:|---:|
| Real, first round only | 467 | 5 | 316 | 0 |
| Real, with the second look | 599 | 8 | 181 | 0 |
| Drawn, normal, first round only | 149 | 1 | 50 | 0 |
| Drawn, normal, with the second look | 165 | 3 | 32 | 0 |
| Drawn, tampered, first round only | 113 | 11 | 276 | 0 |
| Drawn, tampered, with the second look | 141 | 14 | 217 | 28 |

These rules were chosen on these pages, so the numbers are not evidence of how well they work. The test is. No rule changes after this point.

**Fingerprints, committed before scoring.** SHA-256 of the joined SHA-256 of each file of raw reads, in name order: first round, 6,264 questions, `79220e3156817cb731f8fedc54afee23f951144e391749141444b12b9f76125e`;
second look, 1,760 questions and 6,375 reads, `81bbd5df25256c2bc2d49f21fed36a336c6da851da4fd9892e3096e69530aea0`.

## What came out

The test was scored once, with the scorer, harness and rules in the tag. `docs/exam-3-score.txt` holds everything it prints.

| 1,360 real documents, published answers | Right | Wrong | To a person |
|---|---:|---:|---:|
| Patram alone | 1,003 | 357 | 0 |
| Asked twice, accepted if both agree | 811 | 117 | 432 |
| First round only | 639 | 57 | 664 |
| With the second look | 808 | 80 | 472 |

The second look got 169 more documents right without a person, and 23 more wrong.

**Three pages were removed after scoring.** While checking pages we saw that three test pages, and four practice pages, print somebody's Aadhaar number, which this challenge rules out.
One of them had published answers, and every method had it right, so each "right" above is one lower than at first scoring. No other number in the table changed.
Passport numbers in the published reads are replaced with stand-ins. No decision changes.

**The same value written differently.** The committed scorer counts "Rs. 559.05*" as wrong for 559.05. `sakshya/rewritten.py`, written after scoring, accepts such values, for every method alike.
It never guesses: a date that can be read in two ways stays wrong. With it, the four rows have 328, 103, 46 and 63 wrong documents.

**Reading the disputed pages.** Then 160 pages were read again: all 90 disputed answers of the last two rows, 45 drawn at random from the other 312 disputes, and 25 drawn at random where
nobody disagreed. They were shuffled, and what the page says was written down before the published answer or Patram's was shown. This is stricter than rule 6, which showed both values, and has fewer undisputed answers than rule 6 promised.

- Of the 90: the published answer was wrong in 41 (Patram was wrong too in one of them), two answers were fair in 12, and Patram was wrong in the other 37.
- Of the 45: Patram was wrong in 43. So the disputes we did not check were left as they are, against Patram alone and asking twice.
- Of the 25: the page agreed with both, every time.
- A bill that is already paid has its total as the answer. Its remaining balance, 0.00, counts as wrong.

After this the four rows have 287, 72, 20 and 30 wrong documents, and 1,071, 858, 678 and 858 right ones.

**Who did the reading.** An AI assistant (Claude), not a person. It had also seen the list of failures before, though not next to these page numbers. The practice checks and the values in `by_eye.json` were
read the same way. Every reading is in `docs/exam-3-checks.json`, so anyone can check them against the publishers' pages.

**Pages without published answers.** 30 answers given were drawn at random from each of the three sources (seed `exam3-open`) and read in the same way. 86 of the 90 were the same.
Two more were the right value with extra marks: "T-9513/Credit" and "8.00.000". Two were wrong: a horse power corrected by hand from 24 to 25, and a discount given as the amount before tax.

**Practice was too kind.** After the same kind of check, 8 of 607 automatic documents were wrong in practice (1.3%), and 30 of 888 on the test (3.4%).
The commonest mistakes that got through: the zero balance of a paid hotel bill given as its total, a number with a similar name, a number plate given as a chassis number, and I read as 1.

| Drawn invoices | Right | Wrong | To a person | Rejected as faulty |
|---|---:|---:|---:|---:|
| Normal (200), Patram alone | 160 | 40 | 0 | 0 |
| Normal, with the second look | 153 | 7 | 40 | 0 |
| Tampered (400), Patram alone | 184 | 216 | 0 | 0 |
| Tampered, with the second look | 152 | 18 | 206 | 24 |

All 24 rejected invoices had been tampered with. A tampered label is still the weak spot: 13 of the 18 wrong answers.

## What was promised beforehand

1. All 5,664 test questions once, plus 600 newly drawn invoices (200 normal, 400 tampered, seed `exam3`) that nobody has looked at.
2. For questions with a published label: wrong answers among those given, and the share sent to a person, by question and by document. A document counts as wrong if any
   of its answers is wrong. The same table for Patram alone, and for asking twice and accepting when both reads agree.
3. For pages without labels: a sample of the answers given, drawn by a fixed seed, checked by eye against the page.
4. Every wrong answer, listed. No rule changes after the test is opened. If a bug forces one, both results are published.

Known weakness going in: when a page prints two fields with similar names, such as a customer's and a vendor's order number, Patram can take the wrong one
in all three reads. On the tampered practice invoices this caused most of the 11 wrong answers among 124 given.

## Left out

Medical papers (ruled out by the challenge) and exam forms (they carry students' photographs).
The medicine invoices are trade between two businesses, not patients' records: none of the 20 or so we looked at names a patient.
Eight of those bills had been scanned twice, so the second copy is left out. So are four tractor quotations that Patram had read in an early prototype.
Camera data, including location, is removed on download. Pages are not copied into this repository, because some still show names and phone numbers.

## Known limits

Seller names are not scored, because one company prints several. "Bill number" is broad in ReceiptBench: a ticket or booking number
can be the published answer. Only the first page of a document is read. The medicine invoices mostly go to one shop.
An Indian ReceiptBench page is recognised from its label: rupees, an Indian place, a GSTIN, or an Indian carrier when no country is given.
While choosing sources we looked at small pictures of 36 WildReceipt pages, 14 tractor quotations, about 20 medicine invoices, 24 Indian receipts,
2 grocery invoices and 4 ad-buy pages, some of which are in the test half. To tell sellers apart, a program also read the top third of every tractor page and the GSTIN box of every medicine invoice.
We also saw the number, date and total cut out of about 60 medicine invoices while looking for repeats. The team had worked with many of the tractor pages before, on another project.
Some of these pages may have been in Patram's training data; we cannot check.
