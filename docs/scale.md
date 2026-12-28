# The big run: 13,348 documents

`python -m sakshya.scale` prepares, reads and scores it. Real pages are US political ad filings and foreign agent registrations from the
public VRDU collection. The rest are drawn: honest bills, and bills that must be stopped.

## What was written down before the second half was opened

The read files were sorted by name. Every second one was opened and used to find and fix mistakes. The others were not used for that. The only
thing seen of them was one table of totals for the whole run, before any fix.

Fixed on the opened half, then frozen under the git tag `solver-frozen`:

1. A doubtful page no longer blocks a clear answer on another page when every read of it plainly says nothing is there.
2. When pages are numbered as one document and disagree, Patram reads them together (`sakshya/together.py`).
3. A printed service code explains CGST and SGST across states.

Two changes to the questions, also decided on the opened half:

- The ad filings were asked for "the start date of the flight", which is trade jargon, while the pages print "Contract Dates". They are now asked
  for "the contract start date (the first day of the ad flight)", and the same for the end date. **Patram alone gains far more from this than
  Sakshya does**, so the first wording made Sakshya look better than it is. Patram alone is scored on the same new wording.
- Date labels that are cut off in the collection, such as "10/24/", are left out, because no answer can match them. The rule looks only at the label.

The second half is scored once with the frozen code. Whatever it shows is the result, and no rule changes after it.

## Result on the second half, scored once

6,677 documents, 10,497 questions. Right / wrong / sent to a person.

| Questions | Patram alone | Sakshya | Wrong among answers given (95% bound) |
|---|---|---|---|
| Real filings (2,397) | 2,346 / 51 / 0 | 2,117 / 14 / 266 | 0.66% (at most 1.03%) |
| Honest drawn bills (4,500) | 3,857 / 643 / 0 | 3,688 / 14 / 798 | 0.38% (at most 0.59%) |
| Drawn and tampered with, still answerable (1,200) | 896 / 304 / 0 | 734 / 75 / 391 | 9.27% (at most 11.12%) |
| Drawn, must be stopped (2,400) | 0 / 2,400 / 0 | 0 / 38 / 2,362 | |

Swapped labels are the weakest suite: 47 of the 202 answers given were wrong. Of the 38 that should have been stopped, 32 had one digit changed.

## The dial

`sakshya/dial.py` was written after this result was known, so it is reported on its own. Its weights come from the opened half only. They were
committed before the dial was run on the second half, and it was run there once.

Second half, right / wrong / sent to a person. The 5% setting was picked on the opened half.

| Setting | Real filings (2,397) | Honest drawn (4,500) | Tampered, answerable (1,200) | Must be stopped (2,400) |
|---|---|---|---|---|
| Risk under 2% | 1,948 / 14 / 435 | 2,147 / 5 / 2,348 | 302 / 6 / 892 | 0 / 33 / 2,367 |
| **Risk under 5%** | **2,261 / 16 / 120** | 3,551 / 14 / 935 | 722 / 74 / 404 | 0 / 36 / 2,364 |
| Risk under 10% | 2,272 / 21 / 104 | 3,690 / 14 / 796 | 750 / 75 / 375 | 0 / 38 / 2,362 |
| Risk under 50% | 2,301 / 31 / 65 | 3,776 / 42 / 682 | 754 / 84 / 362 | 0 / 59 / 2,341 |
| The rules, without the dial | 2,117 / 14 / 266 | 3,688 / 14 / 798 | 734 / 75 / 391 | 0 / 38 / 2,362 |
| Patram alone | 2,346 / 51 / 0 | 3,857 / 643 / 0 | 896 / 304 / 0 | 0 / 2,400 / 0 |

The dial orders answers well, but its number is not an exact chance. On real filings, answers it called under 0.5% risky were wrong 0.43% of the
time where it said 0.09%, and answers it called 5% to 20% risky were wrong 27% of the time (8 of 30). Show it as a setting, not as a promise.
It does not help with tampered bills: the wrong answers there look certain to it.
