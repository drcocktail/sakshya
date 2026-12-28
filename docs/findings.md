# What we learned while building it

Everything here is development data, which shaped the rules. The final test is described in [exam.md](exam.md).

- **More reads do not fix it.** On 1,200 generated attacks, two different reads of the page agreed on a wrong answer 447
  times. In 345 of those the page itself had been altered and both reads repeated the altered value. Most of the rest
  were real text in the wrong role, such as a challan number given as the invoice number.
- **Checking the printed label does.** Before that check, 29 of 241 accepted answers on the first 600 attacks were wrong.
  Afterwards none were.
- **First look at unseen wording.** When the 1,200 attacks were first scored, before any change, 1 of 348 accepted answers
  was wrong (O37310 read as 037310 by both Patram and OCR) and 2 printed order numbers were reported missing. Codes where
  O and 0 cannot be told apart, and pages with any label resembling the asked one, now go to a person.
- **Real receipts showed two errors that every read and OCR shared:** cash handed over given as the total, and a total
  before rounding. Both now go to a person because of how the printed amounts relate.

- **Two live rounds before the freeze.** 109 questions typed into the page about tampered invoices and 12 other kinds of
  document, such as an electricity bill, a marksheet, a salary slip and a letter. None of the answers given were wrong. The first round (42
  questions) was too cautious, which led to the table heading check. The second (67) answered 46 without a person.

## Tried and dropped

- **Patram judging labels.** Shown only the printed labels and the question, it let through 12 and 17 wrong answers on the
  two attack sets where the word rules let through 0. It chose "Superseded PO No" and "Invoice No (Cancelled)".
- **Asking Patram whether its answer is right.** It did not separate right from wrong well enough to use.
- **Arithmetic over company reports.** 153 of 287 answers on public report questions were wrong. We left it out of scope.
