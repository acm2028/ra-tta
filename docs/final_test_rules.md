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

## Test C: awake people (Auricle), locked before any model saw the data

**Locked on 24 December 2026, about 14:58 IST,** while tests A and B were running and before any of their results. Only the signals and the
reference BP had been prepared, without a model. This is an *external check, not part of the confirmation*: it is small, and it is the closest
available step towards wearables, not a wearable test (clip sensors on a lab recorder, about 30 minutes per session).

- *People:* everyone in Auricle 1.0.1 with at least one usable session: an update, a reading before it, and 30 scored windows after it. That is
  56 of 70 people with the ear PPG and 65 with the finger PPG. Sessions of one person are averaged; the person is the unit.
- *Primary:* ear PPG, surgery models (the only usable ones), residual network, three seeds, primary update and settings of test B.
- *Schedule:* first update after 64 clean windows, then one after every 30 more, each on the latest 64. No tuning of any kind on Auricle.
- *Reference BP:* beats of the continuous finger-cuff monitor, only while the monitor marks itself as calibrated (about half of the time).
- *Questions 1 to 4* with the same limits as above, read as "in line with tests A and B" or "not in line". With 56 people question 1 needs at least
  11 harmed.
- *Extra:* finger PPG, the inception network, the ICU models with the settings of test A, the other updates.

## Test D: people who wear the sensors for a day (Aurora-BP). LOCKED

**Locked on 25 December 2026, about 23:50 IST, before any model had seen Aurora-BP.** First written before the data was downloaded. Known at the time of locking: the signal yields and
the spread of the cuff readings (script 24, totals only), and the choice of the smaller update on hospital development patients (stages `wearable_prep`, `wearable_prep_ppg`).
Tests A, B and C are finished and are not changed by this test.

- *Data:* the oscillometric part of Aurora-BP: arm PPG (green light) and lead I ECG from a watch-like device, and a cuff reading every 30 minutes in
  the day and every 60 minutes at night for about 24 hours, plus the readings of two visits. About 20 seconds of signal per reading. The auscultatory part has only
  two short visits per person and is not used.
- *Recording:* up to two 10-second windows, one at the start and one at the end. Same quality rules as for the hospital data. The predictions of the
  usable windows are averaged and compared with the cuff reading of that recording.
- *Signals (changed on 25 December, about 21:30 IST, before any model had seen the data):* **PPG only** in the main analysis. The ECG is not usable in about two thirds of the
  recordings of daily life, so requiring both signals would leave 152 of 548 people at batch 32 (PPG only: 496). The ECG channel is set to zero for everybody, as in 15% of the training
  segments, quality is judged on the PPG, and the source statistics of the update are computed from training patients without their ECG. The student left this decision to
  the analyst on 25 December, 21:47 IST.
- *Two extra versions with the ECG, decided at the same time:* `mixed`, the student's suggestion: updates learn only from windows with a proper ECG and PPG, a bad ECG is
  ignored, and every window with a good PPG is read, with its ECG only if that is proper. `both`: only windows in which both are proper. Both use the settings chosen with ECG and
  PPG. They are not the main analysis because the input then changes between the visits and daily life, so an update could react to the missing ECG instead of the person.
- *Schedule:* the first update when the chosen number of clean windows (16 or 32) is complete, then one after half as many more. An update counts from
  the next recording on.
- *People:* everyone with an update, a cuff reading before it, and at least 10 scored recordings after it. The person is the unit.
- *Primary:* surgery models (the only usable ones), residual network, three seeds, SSA on normalization layers, as in tests B and C.
- *Questions 1 to 4* with the limits of tests A and B, read as "in line" or "not in line". The cuff check now uses a real cuff reading: the last one
  before the first update, margin 5 mmHg.
- *Extra:* the inception network, the ICU models, the other updates, a new reading at every update. The mean size of the change that an update makes
  to SBP is reported next to the harm, because an update that changes nothing cannot harm anyone.
- *No tuning on Aurora-BP.* One run. The result is reported whichever way it comes out.

- *People who can be scored* (signals only, script 24): PPG only 524 at batch 16 and 496 at batch 32, with 37 and 29 scored recordings each after the first update (median), 85 to 89% of
  them in daily life. Question 1 then needs at least 67 (batch 16) or 64 (batch 32) harmed people.
- *Locked settings:* values under `aurora.locked` in the config. PPG only: batch 16, a new update after 8 more clean windows; primary update one step at 0.0003. The versions with
  the ECG: batch 32, primary update three steps. For the ICU models the primary update is the adapter version, 30 steps.
- *Runs:* the main analysis with both networks (stage `final_d`), then the two extra versions (stage `final_d_extra`). One run each, separate only so that the main result is saved first.
- *Expected from the rehearsal* on 192 ICU development patients, PPG only: 26% harmed (20-33%), 3% with the check. Aurora-BP may differ: test C on awake people showed 2%.

**How the smaller update is chosen** (fixed before the run, values under `aurora` in the config). Development patients are cut down to 49 recordings of
two windows. Batch 16 or 32: the one with the lowest SBP + DBP error for the primary update with the surgery models on ICU patients. All other
settings: the lowest error at that batch. Every setting is scored on the same recordings.

**Data use agreement.** Only the supervisor (as principal investigator) and people she directly supervises may use the data, for research only. No passing on, no
joining with other data, approval by an ethics board where necessary. No data and no per-person values go to GitHub or into a log.
On 25 December 2026, 20:22 IST, the student reported the supervisor's answers: she accepts the agreement as principal investigator, a private Kaggle
account may hold the data, and no further ethics approval is needed for data of this kind.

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
- Test A, second start (commit fd0589c): complete, 171 minutes, no error. 231 of 240 patients scored. Results in [results.md](results.md).
- Test C: started at 17:41 IST (commit 3f4fabe or later, no change of code).
- Test B: complete, 328 minutes, no error, one start.
- Test C: complete, 53 minutes, no error, one start (code 2e371e8; only documents changed after 3f4fabe).
- Test D, main analysis: started on 25 December, 23:45 IST (code a6a4a67), one start, complete, no error, about 215 minutes of GPU time. 524 of 548 people scored. Results in [results.md](results.md).
- Test D, extra versions with the ECG: started on 26 December, about 04:20 IST, after the main result had been read. Same code and locked settings, one start, complete, no error, about 27 minutes of GPU time.
- All runs of tests A to D are over.
- None of these runs is to be repeated.
