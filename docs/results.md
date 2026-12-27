# Results so far

## FINAL TEST A (24 December 2026): all five locked questions are confirmed

ICU models on surgery patients never used before: 231 of 240 scored (9 had no update or no reading before it), 3,071 updates, three seeds, one run
(code fd0589c; [rules](final_test_rules.md) locked before any result). Primary: SSA on the adapter, residual network.

| Question | Result | Confirmed? |
|---|---|---|
| 1. Are patients harmed? | 56 of 231 = 24% (18.9 to 30.3%); limit 10% | yes |
| 2. Does the average hide it? | SBP error -2.52 (-3.23 to -1.77), DBP -1.51 (-1.96 to -1.06) mmHg: the average improves | yes |
| 3. Is it the patients far from the training average? | AUROC 0.86 (0.79 to 0.91) | yes |
| 4. Does one cuff reading as a check avoid it? | harmed 10 (4%) instead of 56; SBP + DBP error -3.19 (-3.84 to -2.57) against the frozen model | yes |
| 5. Is it more than one network? | inception network: 85 of 231 = 37% (30.6 to 43.4%) harmed | yes |

Everything else (extra, not confirmation):

| Method, residual network | harmed | SBP + DBP error against frozen | SBP / DBP MAE |
|---|---|---|---|
| Frozen model | - | - | 19.9 / 14.2 |
| SSA adapter (primary) | 24% | -4.03 | 17.3 / 12.7 |
| SSA normalization layers | 37% | -6.59 | 17.1 / 10.3 |
| Statistics only, 0.3 | 25% | -8.64 | 15.5 / 10.0 |
| Reconstruction | 19% | -1.65 | 18.4 / 14.0 |
| Primary + check, one reading | 4% | -3.19 | 17.9 / 13.0 |
| Statistics only + check, one reading | 3% | -7.57 | 15.7 / 10.8 |
| One reading + frozen model's changes | 32% | -8.70 | 16.2 / 9.1 |
| One reading, held | 36% | -7.44 | 17.4 / 9.3 |
| New reading at every update (about 12 per patient), held | 3% | -17.95 | 10.5 / 5.6 |
| Primary + check, new reading at every update | 0.4% | -5.15 | 16.4 / 12.5 |

- **All four update methods harm 19 to 37% of patients while their average improves.** With the inception network it is 24 to 40% for three of them;
  reconstruction, with settings from the other network, harms 93%.
- **The check is safe, not strong.** It leaves 10 patients harmed instead of 56 and gives up about a fifth of the gain. The same reading added to the frozen model lowers
  the error more and harms a third of the patients. Frequent readings, simply held, beat every model.
- **Low BP:** while true SBP is below 90 mmHg (109 patients) the frozen model reads 13.7 mmHg too high, the updated one 22.2, with the check 17.1.
- The models are not accurate enough for clinical use in any version.

## FINAL TEST B (24 December 2026): all four locked questions are confirmed

Surgery models on 1,300 ICU patients they had never seen; all scored, 10,400 updates, three seeds, one run (code 1aa6954). Primary: SSA on the
normalization layers, residual network. It counts, because question 1 held in test A.

| Question | Result | Confirmed? |
|---|---|---|
| 1. Are patients harmed? | 203 of 1,300 = 16% (13.7 to 17.7%); limit 10% | yes |
| 2. Does the average hide it? | SBP error -0.42 (-0.59 to -0.28), DBP -0.64 (-0.74 to -0.53) mmHg | yes |
| 3. Is it the patients far from the training average? | AUROC 0.88 (0.86 to 0.90) | yes |
| 4. Does one cuff reading as a check avoid it? | harmed 12 (0.9%) instead of 203; SBP + DBP error -0.79 (-0.93 to -0.65) against the frozen model | yes |

Extra: SSA adapter 19% harmed with no gain on average, statistics only 24%, reconstruction 7% (below the 10% limit). **Not everywhere:** with the inception
network the primary update harms 7% (5.7 to 8.6%) and statistics only 9%, both below the limit; the SSA adapter harms 26% and reconstruction 48%.
Holding one reading lowers the error far more (-9.74) but leaves 32% worse off; a new reading at every update, held, gives 8.7 / 4.4 mmHg and 4% harmed.
The gain from updating is small here: about 1 mmHg for SBP and DBP together.

## TEST C (24 December 2026), external check on awake people: NOT in line with tests A and B

Auricle, nothing tuned, one run (code 2e371e8, rules locked at 3f4fabe). Primary: ear PPG, surgery models, residual network, 56 people, 4 updates each.

| Question | Result | In line? |
|---|---|---|
| 1. Are people harmed? | 1 of 56 = 2% (0 to 9.6%) | **no** |
| 2. Does the average hide it? | SBP -0.62, DBP -0.40 mmHg: a small gain, but there is no harm to hide | yes, without meaning here |
| 3. Is it the people far from the training average? | cannot be tested, too few harmed | - |
| 4. Does the check avoid it? | 0 instead of 1; nothing to avoid | **no** |

Share harmed in the extra runs (surgery models with the settings of test B, ICU models with those of test A):

| Models, sensor, network | SSA adapter | SSA normalization layers | statistics only | reconstruction |
|---|---|---|---|---|
| Surgery, ear, residual | 4% | **2% (primary)** | 14% | 0% |
| Surgery, finger, residual | 31% | 6% | 20% | 0% |
| ICU, ear, residual | 12% | 54% | 43% | 45% |
| ICU, finger, residual | 43% | 58% | 54% | 52% |

- The surgery model with the gentle update of test B changes little in these short sessions (4 updates instead of 8 to 12) and harms almost nobody.
  Whether the short sessions, the gentle setting or the people explain it was not tested.
- With the ICU models harm is common on awake people too. The check brings it down to 0 to 4% in every row of the table that has harm.
- All models are poor on awake people: 20.6 / 14.1 mmHg (ear, surgery model), worse than holding one early reading (13.9 / 8.0).
- 56 people are few: the interval for the main result reaches 9.6%.


## TEST D (26 December 2026), people who wear the sensors for a day: three of four questions in line, question 2 not

Aurora-BP, PPG only, surgery models: 524 of 548 people scored, 4,415 updates, three seeds, one run (code a6a4a67; [rules](final_test_rules.md) locked before any model saw the data). Arm PPG
and real cuff readings over about 28 hours; a median of 37 scored recordings per person, most of them in daily life. Primary: SSA on normalization layers, residual network.

| Question | Result | In line with A and B? |
|---|---|---|
| 1. Are people harmed? | 200 of 524 = 38% (34.0 to 42.5%); limit 10% | yes |
| 2. Does the average hide it? | SBP error -0.02 (-0.17 to +0.13), DBP **+1.44** (+1.31 to +1.58) mmHg; limit +1 | **no**: the average gets worse for DBP |
| 3. Is it the people far from the training average? | AUROC 0.91 (0.88 to 0.94), SBP harm | yes |
| 4. Does one cuff reading as a check avoid it? | harmed 0 (0 to 0.7%) instead of 200; SBP + DBP error -0.10 (-0.14 to -0.07) against the frozen model | yes |

**What this means.** On people wearing the sensors, updating without labels has no average benefit at all: SBP stays the same, DBP gets worse, 38% are clearly worse off and 15% better. The hospital pattern
("better on average, worse for some") does not hold here; it is simply worse. The check removes the harm mostly by refusing updates: with it only 1% are clearly better and the average gain is 0.1 mmHg.

| Method (surgery models) | residual: harmed | with check | error against frozen | inception: harmed | with check | error against frozen |
|---|---|---|---|---|---|---|
| SSA normalization layers (primary) | 38% (34-42) | 0% | +1.42 | 18% (15-21) | 0% (1 person) | +1.20 |
| SSA adapter | 10% (7-13) | 0% | +0.73 | 20% (17-24) | 0% (1 person) | +1.23 |
| Statistics only, 0.1 | 49% (44-53) | 1% | +1.92 | 9% (7-12) | 0% | +0.69 |
| Reconstruction | 1% (0-2) | 0% | +0.38 | 78% (74-81) | 10% | +6.02 |

- **The size depends strongly on the training run:** for the primary update 80, 242 and 269 people in the three seeds. It also depends on the method and the network.
- *ICU models (extra):* primary adapter version harms 15% (12-18) with the residual network, which meets all four limits (SBP -1.84, DBP +0.80, 2% with the check), and 11% (8.7-14.3) with the inception network, which misses question 1.
- **Accuracy is poor.** Frozen surgery models 16.8 / 12.5 mmHg (residual) and 16.2 / 13.1 (inception). One cuff reading held for the day: 20.5 / 10.2. A new reading at every update, held: 12.3 / 8.6, the best of all, still far from clinical use.
- *High BP is missed:* while true SBP is at least 140 mmHg (173 people) the frozen model reads 27.7 mmHg too low, and 30.0 too low after the update.
- One early cuff reading ages quickly: added to the frozen model or held, it makes 52 to 56% worse than the frozen model.
- **With the ECG (two extra versions, residual network, surgery models; code a6a4a67, one run).** Both look like the hospital tests and are within all four limits, on far fewer people:

  | Version | people | harmed | with check | SBP error | DBP error | better | AUROC distance |
  |---|---|---|---|---|---|---|---|
  | `mixed`: learns only from a proper ECG, reads every good PPG | 178 | 28 = 16% (10.7-21.9) | 5 (3%) | -2.36 (-2.85 to -1.88) | +0.33 (+0.07 to +0.59) | 53% | 0.92 |
  | `both`: only recordings with a proper ECG and PPG | 152 | 27 = 18% (12.0-24.8) | 5 (3%) | -2.75 (-3.32 to -2.19) | +0.39 (+0.10 to +0.71) | 59% | 0.91 |

  This does **not** show that the ECG helps: these are other people, a larger batch, three updates instead of nine, and a frozen model that starts out worse on them (SBP 21.2 and 23.0 mmHg against 16.8), so
  there is more to gain. ICU models, adapter version: 6% and 7% harmed, question 1 not met.
- Limits: PPG from a watch-like study device on the forearm just above the wrist, not a commercial watch; PPG only; the reference is an automatic arm cuff; about 20 seconds of signal per reading; one study.

## Added for the paper (27 December 2026, post hoc, from the saved outputs; no test was run again)

`scripts/25_paper_statistics.py`, notebook ra-tta-phase-7 version 4, code 355d75b. SBP / DBP MAE on the scored values.

| | Test A | Test B | Test D |
|---|---|---|---|
| Always giving the training median | 15.8 / 9.5 | 18.6 / 10.2 | 19.0 / 18.6 |
| Frozen model | 19.9 / 14.2 | 18.8 / 11.9 | 16.8 / 12.5 |
| Primary update | 17.3 / 12.7 | 18.4 / 11.3 | 16.8 / 13.9 |

- **Between hospitals the models, updated or not, are not better than a constant.** On Aurora-BP the frozen model is.
- In test D 98% of the people have a mean DBP above the training mean; that distance separates the people harmed in DBP (AUROC 0.88, 0.85 to 0.90).
- The change of the SBP error follows the change of the level error (rank correlation 0.79, 0.90, 0.89), hardly the tracking error (0.17 to 0.21).
- Harmed in all three training runs: 43, 136 and 80 people.

## Development patients

Everything below comes from **development patients only**.
Brackets are 95% intervals over patients. Changes are error after updating minus error of the frozen
model, in mmHg; negative is better. *Harmed / improved*: a patient's error changes by more than 2 mmHg in
SBP or DBP.

## Data (phase 1, 4a, test extension)

- PulseDB's VitalDB ids are VitalDB patients (98.1% agreement on age, sex, height and weight).
- Training: 1,300 MIMIC (ICU) and 1,143 VitalDB (surgery) patients. Development: 192 MIMIC patients and
  40 usable raw VitalDB cases. Test: 240 usable raw VitalDB cases out of 300.

## Does PAT follow SBP? (phases 2, 3) Yes, moderately

Median correlation between minute-to-minute PAT and SBP changes 0.40 (0.32 to 0.54), 34 of 40 patients;
heart rate alone 0.31 (0.22 to 0.38). Checkpoint 3 passed. RT and PW50 added nothing.

## Frozen models (phase 4b; chosen settings; three training seeds)

| Model | Scored on | SBP error (always guessing the median) | DBP error (median) | Follows changes within a patient? |
|---|---|---|---|---|
| Surgery | 40 surgery patients | 14.7, 14.3, 14.7 (17.3) | 9.3, 9.2, 9.2 (10.2) | yes |
| Surgery | 192 ICU patients | 19.1, 19.3, 19.0 (19.3) | 12.4, 12.1, 11.9 (10.6) | no |
| ICU | 192 ICU patients, also used for early stopping | 16.0, 15.2, 15.7 (18.8) | 9.5, 9.3, 9.4 (10.4) | no |
| ICU | 40 surgery patients | 19.7, 20.6, 18.1 (18.3) | 14.7, 15.9, 15.8 (10.4) | hardly |

The ICU model fails the usability rule in every seed. At the other hospital, neither model clearly beats
the median for SBP, and both are worse for DBP.

## Who gets worse after an update? (phase 5, S1b, seeds)

Best setting of each seed; seeds 0, 1, 2.

| Case | Method | harmed | improved | SBP change |
|---|---|---|---|---|
| ICU model, 40 surgery patients (S1a) | SSA, adapter (stage B) | 22, 30, 28% | 50, 60, 45% | -1.89, -1.99, -0.34 |
| | SSA, normalization layers (stage A) | 28, 28, 28% | 62, 68, 68% | -1.04, -2.03, -0.06 |
| | reconstruction | 5, 20, 20% | 28, 45, 38% | -0.49, -1.70, -0.94 |
| Surgery model, 192 ICU patients (S1b) | SSA, adapter | 0, 0, 1% | 0, 1, 2% | +0.01, +0.03, -0.05 |
| | SSA, normalization layers | 14, 15, 15% | 28, 30, 24% | -0.33, -0.23, -0.12 |
| | reconstruction | 7, 12, 8% | 21, 17, 10% | -0.21, -0.12, -0.20 |
| Surgery model, 40 surgery patients | SSA, adapter | 0, 0, 0% | 0, 0, 0% | 0.00, +0.01, 0.00 |
| | SSA, normalization layers | 12, 20, 18% | 18, 20, 20% | -0.08, -0.10, -0.18 |
| | reconstruction | 8, 0, 0% | 5, 2, 2% | +0.03, -0.02, -0.10 |

- In S1a the average improves while about one patient in four is harmed. The same 9 (stage B) or 11
  (stage A) patients are harmed in all three seeds, mostly those with the lowest BP.
- In S1b stage A harms mostly patients with high BP.
- What the harmed patients share is distance from the training hospital's average BP (AUROC 0.82 to 0.90
  for stage A). This idea came from these patients, so only unused patients can confirm it.
- **Not as predicted:** at its best setting stage B changes nothing in S1b, so the main hypothesis could
  not be tested there. With S1a's setting it harms 17, 48 and 12% of ICU patients.

## Can PAT find harmful updates? (phase 6) No

ICU model on surgery patients, stage B, 384 updates, 42 harmful, seed 0.

| Score | AUROC for a harmful update |
|---|---|
| PAT (primary) | 0.42 (0.28 to 0.56) |
| Dropout disagreement | 0.64 (0.49 to 0.75) |
| Source disagreement | 0.71 (0.54 to 0.83) |
| Anchor shift | 0.81 (0.74 to 0.86) |

The model-internal checks find large updates, not bad ones: among large updates none separates harm from
help. The harm is in the BP level, and PAT carries no level information.

## Can the harm be avoided? (remedy round, 24 December) Not by what was tried

`scripts/20_remedy.py`; three seeds; only windows after the first scheduled update; rules fixed before the run. Error = SBP + DBP
error against the frozen model. Harmed against the frozen model, averaged over the seeds.

| Method | ICU model, 37 surgery patients: error, harmed | Surgery model, 192 ICU patients: error, harmed | Surgery model, 37 surgery patients: error, harmed |
|---|---|---|---|
| Update from one patient, stage B | -3.75, 24% | +0.21, 22% | 0.00, 0% |
| Update from one patient, stage A | -7.10, 30% | -1.06, 19% | -0.14, 24% |
| Update from many patients, stage B | -5.31, 27% | -0.70, 1% | 0.00, 0% |
| Update from many patients, stage A | -8.68, 32% | -2.47, 37% | -0.08, 5% |
| One cuff reading, kept as it is | -7.19, 27% | -11.35, 31% | +5.73, 68% |
| One cuff reading + frozen model's changes | -8.46, 32% | -9.54, 33% | -1.80, 43% |
| One cuff reading + stage B's changes | -4.93, 43% | -8.10, 41% | -1.80, 43% |

- **Updating from many patients of the new hospital** does not harm fewer patients in S1a (10 against 9 for stage B, 12 against 11 for
  stage A). In S1b stage B harms far fewer (1 against 43) but also gains little, and stage A harms more (71 against 37).
- **One cuff reading before the first update** lowers the average error a lot between hospitals, but about a third of the patients still get
  worse, above the 10% limit of the rule. One early reading does not stay valid while BP moves for hours.
- **After a reading, updating makes the average worse:** +3.5 (stage B) and +3.3 (stage A) in S1a, +1.4 and +0.4 in S1b, all intervals above 0.
- **The model adds to the reading** only where it was trained: -7.5 (-11.1 to -4.5) at the same hospital, -1.3 (-2.6 to -0.1) for the ICU
  model on surgery patients. For the surgery model on ICU patients, keeping the reading alone is better by 1.8 (0.8 to 2.9).

## Rehearsal of the final test (24 December): the cuff check works on development patients

`scripts/21_final_test.py --group dev`; three seeds; harmed is judged on the error averaged over the seeds. Error = SBP + DBP error against
the frozen model. *Check* = an update is used only if it is at least 5 mmHg closer to one early cuff reading than the frozen model.

| Network, patients | Update | harmed without check | harmed with check | error without | error with |
|---|---|---|---|---|---|
| Residual, 37 surgery (test A) | SSA adapter (primary) | 9 (24%) | 2 (5%) | -3.75 | -3.27 |
| | SSA normalization layers | 11 (30%) | 1 (3%) | -7.10 | -6.93 |
| | statistics only, 0.3 | 10 (27%) | 0 (0%) | -9.62 | -7.75 |
| | reconstruction | 6 (16%) | 1 (3%) | -1.50 | -1.73 |
| Inception, 37 surgery | SSA adapter (primary) | 11 (30%) | 0 (0%) | -1.37 | -2.12 |
| Residual, 192 ICU (test B) | SSA normalization layers (primary) | 37 (19%) | 4 (2%) | -1.06 | -0.65 |
| | SSA adapter | 43 (22%) | 3 (2%) | +0.21 | -0.26 |
| | statistics only, 0.1 | 55 (29%) | 4 (2%) | -1.84 | -1.84 |
| Inception, 192 ICU | SSA normalization layers (primary) | 16 (8%) | 0 (0%) | -0.08 | -0.14 |

- **The harm is not specific to one network or one method.** On surgery patients the inception network harms 30% with either SSA version, and the
  simplest update harms 27%. Not everywhere: the primary update of test B harms only 8% with the inception network, below the 10% rule.
- **Reconstruction with the other network's settings fails badly on the inception network:** 97% and 57% harmed. Settings do not carry over.
- **The check is safe, not strong.** Simply adding the same reading to the frozen model lowers the error more (-8.46 and -9.54) but harms about a third
  of the patients. A new reading at every update, held until the next one, beats everything (-18.8 and -18.4, 5% harmed).
- After updating, SBP is read even more too high while true SBP is below 90: +13.5 mmHg frozen, +21.9 after the primary update (21 patients, test A).
- These patients chose the settings, the margin and the idea. Only the final test can confirm it.

## Preparation of test D (25 December): a smaller update for short recordings

`scripts/23_wearable_test.py`; hospital development patients cut down to 49 recordings of two 10-second windows; three seeds; rules in the config before
the run (code bb78b64). No Aurora-BP data.

**ECG and PPG.** Batch 32 was chosen: the primary update has its lowest SBP + DBP error with 3 steps on 32 windows (29.33 against 29.44 for one step on 16; the frozen
model 30.67). Five updates per patient.

| Network, patients | Primary update | harmed without check | harmed with check | error without | error with |
|---|---|---|---|---|---|
| Residual, 192 ICU, surgery models | SSA normalization layers | 58 (30%) | 5 (3%) | -1.34 | -1.64 |
| Inception, 192 ICU, surgery models | same | 36 (19%) | 0 | -0.11 | -0.34 |
| Residual, 38 surgery, ICU models | SSA adapter | 1 (3%) | 1 (3%) | -1.71 | -0.88 |
| Inception, 38 surgery, ICU models | same | 9 (24%) | 1 (3%) | -1.18 | -1.29 |

- The pattern of tests A and B is there with short recordings too: harm in 30% for the main case, the average slightly better, distance from the training average separates the
  harmed (AUROC 0.82), and the check works.
- With so few updates the adapter version with the ICU models hardly moves the residual network (3 mmHg) and harms 1 of 38. A small update harms few.
- One reading held still has a far lower average error than any model, and leaves about 31% worse off.

**Aurora-BP, signals only (no model, no relation to BP looked at).** 548 people, 24,798 recordings with a cuff reading. The PPG is good in about 90% of the recordings. **The ECG is
not usable in about two thirds of the recordings of daily life** (sample of 700; in the visits it is fine in 95% or more): it holds a slow wave at the pace of the pulse but no heart beats, and this is not mains hum.
With both signals required, 152 of 548 people could be scored at batch 32. Test D is therefore prepared a second time with the PPG alone.

**PPG only** (code bae56dd, same patients and rules). Batch 16 was chosen; the primary update with one step on 16 windows and with three steps on 32 have practically the same error (28.62). About eleven updates per patient.

| Network, patients | Primary update | harmed without check | harmed with check | error without | error with |
|---|---|---|---|---|---|
| Residual, 192 ICU, surgery models | SSA normalization layers | 50 (26%) | 5 (3%) | -1.22 | -1.14 |
| Inception, 192 ICU, surgery models | same | 27 (14%) | 1 (1%) | +0.22 | -0.11 |
| Residual, 40 surgery, ICU models | SSA adapter | 8 (20%) | 3 (8%) | -2.31 | -1.35 |
| Inception, 40 surgery, ICU models | same | 8 (20%) | 2 (5%) | -0.87 | -0.78 |

- *Without the ECG the frozen models are not worse on patients of the other hospital:* SBP + DBP error 29.95 against 30.67 with ECG (surgery models on ICU patients) and 32.17 against 36.98 (ICU
  models on surgery patients), on the same recordings. This says nothing about a model's own hospital.
- The inception network's lower limit (9.5%) is just under the 10% limit of question 1. Reconstruction again fails on it (81% and 95% harmed).

## Limits

- 40 surgery development patients; the ICU model is weak.
- ICU patients are 300 separate 10-second segments, about 100 seconds apart, not a continuous recording.
- Settings were chosen with BP labels of development patients, which a label-free system would not have.
- Tests A and B use hospital monitors. Only test D has wearable signals (forearm PPG); nothing here was tested on a commercial smartwatch.
