# Sakshya

BharatGen Patram Innovision · Track 3 · Zero silent errors · RC1

## Which Patram answers need a second look?

An Indian distributor’s accounts clerk sees cash, change and a total on one receipt. A model can read every digit correctly and still post the wrong amount. Sakshya checks what each number means before it enters the ledger.

**PUBLIC TEST    /    11,520 QUESTIONS ACROSS 3,160 DOCUMENTS · 99.24% accurate on accepted answers · 8.45% reviewed**

Sakshya accepted 10,543 answers, sent 974 to a person and marked three as absent. Of the answers it accepted, 80 were wrong. Direct Patram accepted 233 wrong answers.

### How does review change accuracy?

We scored every method on the same questions. Direct Patram takes the first available answer. The two-prompt baseline requires a matching answer from a second prompt that asks for the printed label. Both abstain when their reads return no value.

| Method | Accepted | Accuracy¹ | Reviewed | Wrong² | Abstained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct Patram | 98.67% | 97.95% | 0.00% | 233 | 153 |
| Two prompts | 97.46% | 98.92% | 2.47% | 121 | 8 |
| Sakshya default | 91.52% | 99.24% | 8.45% | 80 | 3 |
| Calibrated | 90.99% | 99.53% | 8.98% | 49 | 3 |
| Strict | 88.45% | 99.92% | 11.53% | 8 | 3 |

¹ Accuracy among accepted answers.   ² Wrong accepted answers. Abstentions are separate counts.

The default needs no training. Both calibrated settings can only add reviews. Strict sent 354 more questions to review than the default and cut wrong answers from 80 to 8. All three claims of missing information were wrong and count against document accuracy.

### Could we leave the entire invoice to Patram?

One referral puts the entire document in review. Every required answer must be correct for an automatic completion to count as a success.

| System | Automated | All correct | Incorrect | Reviewed | Accuracy³ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct Patram | 100% | 2,800 | 360 | 0 | 88.61% |
| Sakshya default | 75.25% | 2,314 | 64 | 782 | 97.31% |
| Strict | 68.26% | 2,148 | 9 | 1,003 | 99.58% |

³ Accuracy among documents completed without a person. The default cut incorrect completions by 82%.

## Why agreement can still be wrong

We asked the same frozen Patram 1.5-7B model to answer directly, explain its choice and quote the printed label. When the explanation and label agree on a different value, Sakshya can correct the first read. Patram also transcribes an enlarged crop without seeing the proposed answer.

Sakshya checks line roles, totals across pages and GST identifiers. It records the page, region and reason for each decision. It accepts supported answers, abstains on missing or invalid fields and sends conflicting evidence to a person with a specific question.

**A subtotal on page one · 40 synthetic invoices.** Both baselines got all 40 totals wrong. Checking across pages recovered 37 final totals. Three went to review.

**A service charged twice · 40 synthetic invoices.** Both baselines accepted all 40 inflated totals. Sakshya referred all 40. The printed total contradicted the line items.

### What happened under stress?

We mixed 320 conflict questions into 1,080 questions on 720 freshly generated documents. The same policy handled ordinary bills, altered digits, misleading labels and hidden instructions without being told which cases to flag.

| Method | Accepted | Accuracy¹ | Reviewed | Wrong² | Abstained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct Patram | 97.22% | 56.86% | 0.00% | 453 | 30 |
| Two prompts | 93.43% | 57.78% | 4.63% | 426 | 21 |
| Sakshya default | 51.67% | 98.57% | 45.56% | 8 | 30 |

Five of eight accepted errors came from the misleading-label test. On the public test, the default fixed 21 documents, introduced one new error and referred 506 documents Patram had right. We kept review because a second reading can resolve a subtotal, but it cannot tell a clerk which amount a supplier intended to charge.

### How we tested and what to rerun

The public test included 2,000 synthetic receipt photos, 1,035 FATURA2 invoices, 99 CORD receipts and 26 Katanaml invoices. On 1,771 separate validation questions including DocVQA, strict accuracy was 99.26% at 38.45% review. Workload varies with the document mix.

We discarded earlier runs that mixed source splits. Some public pages were seen during development. We used original training partitions only to fit the risk model on 8,800 accepted questions and calibrate on 698 documents. Both target 1% error. Strict uses a 95% upper bound instead of the observed rate.

In a 46-page supplier folder test, Sakshya passed 16 of 18 cases. One failure confused O and 0 in invoice IDs.

Replay saved outputs on CPU with `bash evaluate.sh`. Run fresh inference on GPU with `bash evaluate.sh live PATH`.
