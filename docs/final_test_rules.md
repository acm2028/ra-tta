# Final test: locked rules

**Locked on 24 December 2026, before any result on the kept-apart patients.** The student decided to start; the
supervisor's agreement had not been confirmed when the rules were locked. The rules were rehearsed on development patients
with the same code (`scripts/21_final_test.py`). There is one run per test. Nothing changes after it starts, and every
result is reported, failures included.

| | Test A (main) | Test B |
|---|---|---|
| Models | ICU models, seeds 0, 1, 2 | surgery models, seeds 0, 1, 2 |
| Patients | 240 surgery test patients (split c6a9016f) | the 1,300 MIMIC training patients, never seen by the surgery models |
| Primary update | SSA on the adapter: lr 0.0003, 30 steps, variance share 0.99 | SSA on normalization layers: lr 0.0003, 1 step, variance share 0.95 |
| Primary network | residual network | residual network |

- *Scored:* windows after the patient's first scheduled update. Patients without an update, or without a reading before it, are
  counted and left out.
- *Harmed:* the patient's error change against the frozen model, averaged over the three seeds, is above 2 mmHg in SBP or DBP.
- *Cuff check:* one reading (mean of the last three scored windows before the first update). An update is used only if it is at least
  5 mmHg closer to the reading than the frozen model, for SBP and DBP separately.

| Question, primary update | Confirmed if |
|---|---|
| 1. Are patients harmed? | exact 95% lower limit of the harmed share above 10% |
| 2. Does the average hide it? | mean SBP and DBP errors rise by less than 1 mmHg, upper 95% limits included |
| 3. Is it the patients far from the training average? | AUROC of the distance of true mean SBP from the source mean for SBP harm, lower 95% limit above 0.5; at least 10 harmed |
| 4. Does one cuff reading as a check avoid it? | fewer harmed than without the check (paired 95% interval below 0), and SBP + DBP error not above the frozen model's (upper limit at most 0) |
| 5. Is it more than one network? (test A only) | question 1 also holds for the inception network |

Test B counts as confirmation only if question 1 holds in test A.

**Extra, not confirmation:** the other updates (statistics only with weight 0.3 in test A and 0.1 in test B, reconstruction, the other SSA
version), margin 0, repeated readings, a random cuff error of 5 mmHg, and the SBP error while true SBP is below 90 or at least 140 mmHg.
Always shown next to the cuff check: holding the reading (`hold`), and the reading plus the frozen model's change (`recal`).

## What the rehearsal decided

37 surgery and 192 ICU development patients, three seeds.

- Weight of the statistics-only update by the lowest error: 0.3 (test A), 0.1 (test B).
- Margin of the cuff check: 5 mmHg (harmed 2 instead of 3 in test A, 4 instead of 8 in test B; it also gives up part of the gain).
- The cuff check met its rule for the primary update of test A, so it became question 4.

## Record of the runs

- 24 December, 13:28 IST: both tests started (commit 1aa6954).
- Test A stopped after 20 minutes while the test patients' signals were being prepared (case 113 of 240). No model had been loaded and
  no result computed. Cause: a pulse whose start lies just before a 10-second window. Fixed by leaving that pulse out of the quality
  check. In 6,000 artificial windows only the 2 that crashed before give a different outcome; 110,000 more ran without a crash. No rule
  or setting changed. Test A was started again with the fix.
