# Experiment 2: diary

Newest entry last. Everything here is development: only people whose results were already known in experiment 1. Never-used people were
counted, nothing more.

## 2026-12-28: start, reading, count in VitalDB

- Read all documents of experiment 1, the survey and the code. New branch `experiment-2`, new folder `exp2/`. Nothing of experiment 1 changed.
- **Count, VitalDB** (`01_count_unused.py`, Kaggle `ra-tta-exp2-count` v1, 4 min): 6,388 cases, 6,090 people, split c6a9016f. Never used, ECG and
  PPG, at least 1 h: 1,523 people with an arterial line; 2,351 with real cuff readings and no arterial line (one reading every 2.5 min, median
  44 per operation); 3,845 in either group. Table: `results/never_used_vitaldb.csv`.
- **PulseDB test file:** 144 people, no model ever run on them; all 144 have a raw case of at least 1 h with an arterial line.

## 2026-12-28: pilot step A, minutes

- `02_pilot_minutes.py`, Kaggle `ra-tta-exp2-pilot-minutes` v1, 17 min: the three surgery models of experiment 1 read every clean window of the
  280 used surgery patients (40 development, 240 test A); one row per minute.
- Check: on the 40 development patients the errors are the same as in experiment 1 (SBP 14.7, 14.3, 14.7; DBP 9.3, 9.2, 9.2). Pass.

## 2026-12-28: pilot step B, when to ask

- **Rule fixed before the run:** the timing idea is worth confirming only if a rule that a real device could use beats evenly spread readings,
  at the same number of readings for every person, by at least 0.5 mmHg SBP, with the 95% interval below 0, at about one reading every 15 or 30 min.
- `03_pilot_policies.py`, Kaggle `ra-tta-exp2-pilot-policies` v1, 42 min, 266 people, 5 groups by person.
- **Result: not met, by any rule.** SBP error, rule minus evenly spread (readings with a random error, SD 8 mmHg):

| Rule | about 1.8 readings/h | about 3.7 readings/h |
|---|---|---|
| model changes | +0.17 (-0.15 to +0.49) | +0.42 (+0.15 to +0.70) |
| features move away | +0.46 (+0.09 to +0.84) | 0.00 (-0.21 to +0.23) |
| random times | +0.54 (+0.27 to +0.82) | +0.32 (+0.10 to +0.53) |
| largest expected error | +0.64 (+0.34 to +0.95) | +0.44 (+0.20 to +0.70) |
| largest expected benefit | +0.28 (-0.02 to +0.59) | +0.41 (+0.14 to +0.68) |
| knows the true error (not possible) | -0.96 (-1.26 to -0.67) | -0.93 (-1.13 to -0.73) |
| knows the true benefit (not possible) | -2.69 (-2.91 to -2.47) | -2.39 (-2.58 to -2.20) |

- With exact readings the picture is the same (step C prints that half of the report again, it was cut from the log of step B).
- Why: the device can hardly tell when it is wrong (AUROC 0.67 for an SBP error above 15 mmHg) or when a reading would help (rank correlation 0.04).
- Random times are 0.3 to 0.5 mmHg worse than evenly spread ones. Tae et al. compared their triggers with random times, Lee et al. with
  evenly spread ones. That can explain why their conclusions differ.

## 2026-12-28: pilot step C, how often and how much trust

- `04_pilot_trust.py`, Kaggle `ra-tta-exp2-pilot-trust` v1, 22 min. Readings at fixed gaps; 266 surgery patients (5 groups) and the 192 MIMIC
  development patients of experiment 1 (one 10-second segment about every 100 s), read by the surgery models.
- **Surgery, one reading every 30 min, SBP error (exact readings / readings with a random error of SD 8):** held 16.1 / 17.9; learned from the
  readings alone 13.4 / 13.8; learned from readings and signals 10.2 / 11.0. With signals, a reading every 30 min is as good as a held reading
  every 6.7 min (6.1 to 7.3) / 4.0 min (3.4 to 4.7).
- **Trust does not travel.** The same method learned on surgery patients and used on ICU patients, every 30 min: 8.9 against 8.3 for the held
  reading (exact), 23% of people more than 2 mmHg worse than holding. Learned on other ICU patients it is 7.4, and 2% are worse.
- Placing the same number of readings earlier or later in the recording instead of evenly changes little (0.0 to 0.4 mmHg).

## 2026-12-29: count in a second hospital

- The MIMIC-III Waveform Database Matched Subset (PhysioNet, doi 10.13026/c2294b) is open to everybody under the ODbL licence. It is the
  database behind the MIMIC part of PulseDB. It has ECG, PPG, arterial pressure and, once a second, the monitor's numbers with real cuff readings.
- `05a_look_at_mimic_format.py`, Kaggle `ra-tta-exp2-mimic-format` v1: format check on patients already used. The last lines failed, because
  24 connections at once are too many for the site. `05_count_mimic.py` uses 5 lasting connections and at most 15 requests a second.
- **Count** (`05_count_mimic.py`, Kaggle `ra-tta-exp2-count-mimic` v1, 24 min): 10,099 people with waveforms, 1,492 used in experiment 1, 8,607
  never used. A random 2,000 of them were checked by their headers (4,176 records, none unreadable). At least 1 h, 95% range:
  ECG + PPG + real cuff about 2,490 (+/- 170), of these without any arterial line about 2,220; ECG + PPG + arterial line about 800 (+/- 110).
  In 60 of them: median 33.5 cuff values in the first 24 h, median one every 30 min (10 to 90%: every 10 to 60 min).

## 2026-12-29: pilot step D, trust that learns from its own readings

- `06_pilot_adaptive_trust.py`, Kaggle `ra-tta-exp2-pilot-adaptive` v1, 32 min, same people as step C. Tested before on artificial people
  (`tests/fake_people.py`): it finds the numbers that made them, and learning in the new place helps where it should.
- **Method.** A Gaussian process with 14 numbers per blood pressure value, learned on surgery patients: how BP wanders (one lasting difference
  between people, one fast and one slow part) and how the frozen network follows it. 54 variants ("types of person"). Every new cuff reading
  shows how good each variant's estimate was just before it. The weights of the variants change for this person at once, and the hospital's
  shares, mean BP and mean network output change after every person. Only cuff readings are used for that.
- **ICU, every 30 min, SBP error in mmHg, in brackets the people more than 2 mmHg worse than with the held reading (SBP or DBP):**

| Method | random error SD 8 | exact readings |
|---|---|---|
| last reading held | 11.0 | 8.3 |
| trust copied from surgery | 10.2 (21%) | 9.3 (36%) |
| + learns the person | 9.6 (11%) | 8.4 (16%) |
| + learns person and hospital, 50 people | 9.4 (9%) | 8.1 (9%) |
| the same without ECG and PPG | 9.7 (10%) | 8.3 (11%) |
| best case: learned on ICU patients with an arterial line | 8.8 (3%) | 7.7 (2%) |

- In surgery, where it was learned, further learning changes nothing: 11.3 with and without (SD 8), 10.9 and 10.8 (exact).
- **Weak points:** against the held reading the gain in the ICU is small with exact readings (-0.28, -0.54 to -0.03). ECG and PPG bring 3.0 mmHg
  in surgery and 0.2 to 0.3 mmHg in the ICU. With only one reading per person there is nothing to learn from.
- These are patients whose results were known. They set expectations and prove nothing.

## 2026-12-29: decision and plan

- The question moves from "when to ask" to "how far to trust a reading as it ages, and how to learn that in a new place". "When" stays as one test.
- Plan for the guide: claude.ai document "Experiment 2: short plan for the guide". **Nothing is locked yet; the guide has not agreed yet.**
- Next, only after the guide agrees: the real cuff readings of ICU and surgery patients **already used** (go or stop), then the method, then the rules.
- Papers checked for this: Lee et al. 2026 (doi 10.3390/diagnostics16223713) and Tae et al. 2026 (arXiv 2608.18639), both through an automatic
  summary of the full text; He et al. 2021 (doi 10.1109/EMBC46164.2021.9629594), abstract only.

## 2026-12-29: pilot step E, real cuff readings, rule fixed before the run

- Brought forward because the plan needs it: `08_real_cuff_icu.py` (Kaggle `ra-tta-exp2-real-icu`). Still only patients **already used** in
  experiment 1, whose results are known. Shared code: `scripts/lib/exp2lib.py` (Kaggle `ra-tta-exp2-code`), same sums as in step D.
- **Rule, written before any result.** With one real cuff reading about every 60 minutes as input, the method that learns the person and the hospital
  (cuff readings of 50 others) must (1) have a mean SBP error at least 0.5 mmHg below the held reading, 95% interval below 0, (2) have a lower mean SBP
  error than the two simple averages (all readings, last three readings), and (3) leave fewer people more than 2 mmHg worse than holding (SBP or DBP)
  than the trust copied from surgery does. All three: **go**. Otherwise: **stop and rethink**.
- Tested before on an artificial archive (`tests/fake_archive.py`): 524 readings, none at a wrong time or with a wrong value; the network's value
  belongs to the right 30 seconds (largest difference 0.42 mmHg).

## 2026-12-29: search for datasets

- `07_find_datasets.py`, `07b`, `07c`, `07d`, `07e` (Kaggle `ra-tta-exp2-find-datasets`, `-dataset-details`, `-dataset-layout`, `-barcelona-layout`,
  `-count-barcelona`): PhysioNet's public list (479 titles), DataCite, Zenodo, Figshare, Hugging Face; public pages, file names, headers and column names only.
- **New and open: a third hospital.** "Continuous high-density physiological signals from a surgical intensive care unit at Hospital Clinic de Barcelona"
  (PhysioNet, CC BY 4.0, doi 10.13026/hgz9-s056, October 2026): 4,349 recordings, 20,479 hours, no patient identifiers, an estimated 200 to 300 patients.
  At least 1 h with ECG and PPG: 1,428 recordings with an arterial line (13,422 h), 1,112 with cuff numbers only (5,954 h); at least 4 h: 808 and 452.
  The numbers of signals agree with the table published with the set. In 60 random cuff-only recordings: median 4 readings, one per hour; 36 have 4 or more.
- **DOSE-I** (Zenodo, CC BY 4.0): 171 sedations with ECG, PPG and cuff; median 26 min and 8 cuff readings; 166 have 4 or more.
- **Worn sensors:** MAIBO (smart rings, 1,086 files in the open archive, about 4 readings per person, CC BY-NC; the files are pickles, which can run code when
  loaded, so they are not opened without the student's yes); Warwick 24 h (30 people, chest strap and ambulatory cuff, CC0, download needs a sign-in);
  CRHE (two 24-hour recordings, PPG and ambulatory cuff, CC BY in the registry, page closed on 29 December); on request: HEART-Watch, MISSION1BP,
  CardioWave-Portable, MC-MED. The full table is in the plan, tab "Datasets".

## 2026-12-29: pilot step G, how a real cuff reading ages in surgery

- `10_cuff_ages_in_surgery.py` (Kaggle `ra-tta-exp2-cuff-ages-surgery` v1, 3 min). Tested before on an artificial server (`tests/fake_vitaldb.py`): known
  errors come back (between people 4.1 for 4, within a person 6.1 for 6).
- 900 random surgery patients **already used**, with arterial line and arm cuff: 725 had cuff readings while the line worked, 3,915 readings.
- **A real cuff is far noisier than the SD of 8 assumed in steps C and D.** Cuff minus arterial line, SBP: mean -6.9 mmHg, SD between people 10.5, within a
  person 12.3; DBP: +2.5, 7.2, 8.1. Limit: with a line in place a cuff is often taken at the start of anaesthesia or when the line looks wrong.
- **A reading gets old within minutes in surgery.** SBP error of a cuff reading that is kept: 13.9 (0 min), 16.1 (2 min), 18.1 (5 min), 19.8 (10 min), 21.8 (30 min).
  The average of the readings so far gives 17.2 to 18.7 at every age. So the reading itself is the better guess for about 4 minutes only. Even a perfect
  reading (the line's own value, kept) is no better than the person's average after 5 minutes (14.4 against 14.3).

## 2026-12-29: result of step E: STOP

- `08_real_cuff_icu.py` (Kaggle `ra-tta-exp2-real-icu` v1, 86 min), full log in `results/pilot_e_real_cuff_icu.txt`. 700 of the 1,492 used ICU patients asked
  for, 376 with at least four real cuff readings, 8,061 readings (median 18 per person, 17 minutes apart).
- With one real reading about every 60 minutes, judged by the next real cuff reading, SBP error in mmHg: last reading held 11.6, mean of all 11.8, mean of the
  last three 11.5, trust copied from surgery 13.7, + person 12.5, **+ person and hospital (50 people) 11.4**, learned on ICU cuff readings 10.4.
- **The rule says stop.** (1) The gain over holding is 0.20 mmHg (95% interval -0.67 to +0.26), not 0.5: **failed**. (2) Below both averages: passed, but only by
  0.1. (3) 30% of people more than 2 mmHg worse than holding, against 55% with the copied trust: passed.
- What we learn: (a) trust copied from another hospital does harm with real cuffs (+2.11 mmHg against holding); (b) learning repairs that harm but gains
  almost nothing; (c) the information is there: the same model with its 14 numbers learned on ICU cuff readings is 1.16 mmHg better than holding (-1.40 to -0.91)
  and leaves 10% of people worse. Reason: our 108 experts may change how restless a person is, but not how much people differ (surgery 10.7, ICU 17.0 mmHg)
  and hardly how slowly pressure moves (52 minutes against 260). So people were pulled to an average that does not fit them.
- Cuff minus arterial line in the ICU: 200 people, 2,852 pairs, SBP mean -1.2, SD 14.6 between people and 11.9 within a person; DBP -2.1, 8.6, 9.1.

## 2026-12-29: steps I and J, the repair, rules fixed before the run

- `12_rethink.py` compares two repairs on the same 376 people: **A** more experts, **B** the place learns its own 14 numbers from the cuff readings of its first
  people, starting from the surgery numbers. The place sees only the readings that are allowed at each distance. Boosting is given more (all readings).
- **Rule of step I (choice, proves nothing):** of A and B with 50 people, the one with the lower mean SBP error with readings 60 min apart, if it is at least 0.5 mmHg
  below holding (95% interval below 0) and below the mean of all, the mean of the last three and the boosting. If neither is: no new method; the paper then only
  measures how cuff readings age.
- **Rule of step J (check, once):** the other 792 used ICU patients. Their cuff readings were never looked at. `13_fresh_people.py` collects them and prints
  counts only; then the same `12_rethink.py` runs on them, unchanged. **Go** if the chosen repair (1) is at least 0.5 mmHg below holding (95% interval below 0),
  (2) is below the two simple averages, and (3) leaves fewer people more than 2 mmHg worse than holding than the method of step E. Otherwise **stop**.
- Step F (`09_age_and_guard.py`) is not run: step I answers the same questions with the repaired method.

## 2026-12-29: pilot step H, does the method work with PPG alone?

- `11_ppg_alone.py` (Kaggle `ra-tta-exp2-ppg-alone` v1, 41 min), full table in `results/pilot_h_ppg_alone.txt`. 266 surgery and 192 ICU patients **already used**,
  simulated readings (random error SD 8 or 12). The network gets zeros instead of the ECG; it was trained with a missing ECG in part of the windows.
- **PPG alone is enough.** Surgery: no difference to ECG and PPG (-0.12 to -0.17 mmHg with SD 8, intervals include 0). ICU: PPG alone is **better** by 0.41 (30 min) and
  0.53 mmHg (60 min), intervals below 0; with SD 12 by 0.22 and 0.52. Inside a person the network follows SBP better in the ICU without the ECG (median correlation
  0.35 against 0.26). Not explained yet; one candidate is that ECG and PPG are not exactly in step in this archive. To be checked.
- PPG alone against no signals at all: surgery -3.15 and -3.14 mmHg, ICU -0.72 and -0.91 (SD 8).
- So the method fits a wrist device or ring with one light sensor and an occasional cuff. Step J therefore also saves the network's values with PPG alone.
  **Added before any data of step J was collected:** the decision of step J stays with ECG and PPG (as in step I); PPG alone is a second analysis with the same script.

## 2026-12-29: result of step I, repair B is chosen

- `12_rethink.py` (Kaggle `ra-tta-exp2-rethink` v1, 20 min), full log in `results/pilot_i_repair_choice.txt`. The 376 people of step E; written down while the data
  of step J were still being collected.
- One real reading about every 60 minutes, SBP / DBP error: last reading held 11.6 / 8.4, mean of the last three 11.5 / 8.1, boosting 11.1 / 7.8, method of step E
  11.4 / 7.7, A 10.6 / 7.5, **B 10.6 / 7.5**, best case 10.5 / 7.4. SBP against holding: A -0.99 (-1.32 to -0.69), **B -1.02 (-1.28 to -0.76)**.
- **By the rule B is chosen** (lower error, at least 0.5 mmHg below holding, below both averages and the boosting). It needs few people: -0.90 with 25, -1.02 with
  50, -1.07 with 100. People more than 2 mmHg worse than holding: 11%, chance alone would give 13%. The 90% range holds 90% of the readings.
- What the place learned (SBP, surgery -> ICU): people differ more (SD 10.7 -> 16.5), pressure moves more slowly (52 -> 174 minutes).
- Age of the reading in the ICU: up to about 75 minutes the reading itself is a better guess than the person's average, after that it is worse (13.4 against 13.0 at
  75 to 150 minutes). In surgery this point came after about 4 minutes.
- Learning the person's own speed: without it -0.80 instead of -1.02, and 20% of people worse instead of 11%.
- **Weak points.** (1) ECG and PPG add almost nothing in the ICU with real cuffs: -0.96 without them, -1.02 with them. (2) Low pressure is read too high: below 100 mmHg
  the mean error is 12.9, kept reading 12.2; the gain is in the middle range (8.4 against 10.2). (3) These people were looked at twice, so this proves nothing.

## 2026-12-29: steps K and L, planned before their runs

- **Step K** (`14_parts.py`): after the decision of step J, on the same people: which part of the method does the work (signals, the person's own speed, number of people
  to learn from, numbers learned earlier), and whether it warns of a low or high next reading better than the last reading does. It describes and decides nothing.
- **Step L** (`15_last_layer.py`): the answer to weak point 1. The frozen network was trained to give the level of blood pressure of a stranger; the method needs the change
  inside one person. So only its last layer is learned again, by a closed formula, on the 2,593 training people of experiment 1 (PPG alone, no GPU), and tested on
  192 ICU and 266 surgery patients already used.
  **Rule, before any result:** the new last layer (learned in both places) is kept if, with one reading (random error SD 8) an hour, the SBP error is at least 0.3 mmHg
  lower than with the network's own output in the ICU (95% interval below 0) and not more than 0.3 mmHg higher in surgery (upper end of the interval).

## 2026-12-29: result of step L, the new last layer is not adopted

- `15_last_layer.py` (Kaggle `ra-tta-exp2-last-layer` v1, 41 min, no GPU), full log in `results/pilot_l_last_layer.txt`. Learned on 1,300 ICU and 1,293 surgery training
  people, tested on 192 ICU and 266 surgery patients already used, with the chosen method of step I and simulated readings (SD 8), judged by the arterial line.
- One reading an hour, SBP error, new last layer (both places) minus the network's own output, PPG alone: **ICU -0.28 mmHg (-0.37 to -0.19)**, surgery -0.26 (-0.44 to -0.08).
  **The rule asked for at least 0.3 in the ICU, so it is not adopted**, although it helps a little in both places. It nearly doubles what the signal adds in the ICU
  (from 0.37 to 0.65 mmHg against no signals). The correlation with SBP inside a person rises from 0.35 to 0.41 in the ICU and stays at 0.71 to 0.73 in surgery.
- Meaning: the features of the frozen network hold little more about changes in the ICU than its output shows. A clearly larger gain needs features trained for changes.
- The chosen method itself does well here: ICU 9.7 against 12.2 for the held reading (2% of people more than 2 mmHg worse), surgery 13.1 against 20.7 (6%).

## 2026-12-29: result of step J: GO

- `13_fresh_people.py` (Kaggle `ra-tta-exp2-fresh-icu` v1, 111 min): the other 792 used ICU patients, 399 with at least four real cuff readings, 8,440 readings, 199 also
  with an arterial line. Then `12_rethink.py`, unchanged (same SHA-256 as in step I; Kaggle `ra-tta-exp2-check` v1, 18 min). Logs: `results/pilot_j_*.txt`.
- One real reading about every 60 minutes, SBP / DBP error: last reading held 12.2 / 8.5, mean of all 12.2 / 8.3, mean of the last three 12.1 / 8.2, boosting 11.4 / 7.9, method
  of step E 11.5 / 7.8, **chosen repair B 11.0 / 7.6**.
- **The rule says go.** (1) SBP against holding **-1.19 mmHg (-1.46 to -0.92)**, asked for: 0.5 with the interval below 0. (2) Below both averages (against the last three:
  -1.09, -1.37 to -0.84). (3) **9%** of people more than 2 mmHg worse than holding, method of step E 30%; chance alone would give 14%.
- Judged by the arterial line at the same moment (199 people): -1.12 (-1.53 to -0.70). The 90% range holds 90% of the next SBP readings (half width 23 mmHg).
- **Second analysis, PPG alone** (`12b_check_ppg_alone.py`, Kaggle `ra-tta-exp2-check-ppg` v1): **-1.33 (-1.61 to -1.06)**, 10% worse (chance 14%).
- **Age of the reading**, SBP error under 20 / 20 to 40 / 40 to 75 / 75 to 150 / over 150 minutes: kept reading 10.3 / 11.4 / 12.8 / 14.0 / 14.8, person's average 11.1 / 11.9 / 12.8 /
  13.4 / 13.7, method with PPG alone 9.4 / 10.2 / 11.4 / 12.0 / 12.5. So a kept reading is worth more than the person's average for about an hour.

## 2026-12-29: result of step K, which part does the work

- `14_parts.py` (Kaggle `ra-tta-exp2-parts` v1, 11 min), `results/pilot_k_parts.txt`. The 399 people of step J, after its decision; one reading every 60 minutes unless said.
- **Learning the place does most of it.** PPG alone, SBP against holding and people more than 2 mmHg worse, by the number of people the place learned from: 0 people -0.71, 30%;
  5: -0.86, 24%; 10: -1.20, 17%; 25: -1.28, 13%; 50: -1.38, 10%; 100: -1.43, 10%. Numbers learned earlier from the 376 people of step E do as well as 50 people of the group.
- **Signals, now with real cuffs:** PPG alone against no signals -0.27 (-0.36 to -0.17), ECG and PPG -0.12 (-0.19 to -0.05). PPG alone is better than both together by
  0.15 (0.08 to 0.21). Known from experiment 1's plan: ECG and PPG in the MIMIC-III part can be out of step by up to 500 ms.
- **The person's own speed** hardly changes the mean error (-0.16 / -0.04 / -0.15 at 30 / 60 / 120 minutes) but protects people: 10% instead of 18% get worse.
- **Low pressure.** The value shown is too high when the next reading is below 100 mmHg (+12 mmHg, kept reading +9). As a warning it ranks slightly better than the kept
  reading: AUROC below 100 mmHg 0.836 against 0.818 (+0.019, +0.011 to +0.026), above 140 mmHg 0.915 against 0.898.
- All of these people were used in experiment 1. The locked test on never-used people is still to come.

## 2026-12-29: plan rewritten after steps E to L

- The claude.ai document for the guide now has six tabs: Plan, Gaps and papers, Datasets, Data requests (mails for the student, nothing sent), Architecture and steps,
  Reviews and experiment 1. Working title: "How long can a wearable trust its last cuff reading? Adaptive machine learning for non-stationary wearable sensor data in
  IoT healthcare systems".
- Main locked test: Boston, real cuff. The first 50 people teach the place, all later ones are the test. Success with one reading an hour: SBP error at least 0.5 mmHg below the
  kept reading (95% interval excludes zero), below both simple averages and the boosting, and people more than 2 mmHg worse at most 5 points above chance.
- Time per estimate with 40 remembered readings and 108 experts: about 10 ms on one core; one round of slopes 2 ms; about 70 kB sent per person while the place learns.
- `tests/test_safety.py`: the limit on the total log score against the keep experts was never broken on 1,200 artificial people.
- Still open: the guide's decisions, the data requests, the Warwick files (sign-in at Dryad), the MAIBO ring files (pickles, only with the student's yes).

## 2026-12-29: step M, people without a cuff, and what each part is worth (rules fixed before the run)

- Why: the student's question. In real life many people have no cuff, and a review of the plan (written with ChatGPT) asked which parts of the method are really needed and
  whether anything personal is learned at all. Analysis only, on the 399 used ICU patients of step J, network fed by PPG alone. No code of the method is changed, no locked
  group is touched.
- `16_no_cuff.py`. **M1:** the person has 0, 1, 2, 3 or 5 cuff readings at the start of the stay and none later; every variant is judged on the same later readings. With 0
  readings the person gets the network and what 0 to 100 other people of the place taught (volunteers with a cuff). **M2:** number of experts, reset share, share of the keep
  experts, which of the 14 numbers must be learned, own weights against another person's weights. **M3:** error by the last reading, error where the range is widest, true harm
  after taking out reading noise. `tests/test_few_readings.py`: with every reading allowed the new function gives exactly the method's estimate; an unseen reading or a later
  signal never changes an estimate.
- **Rules, before any result.** (a) Without any own cuff reading the plan may show a number only if the SBP error is at least 0.5 mmHg below the constant value, 95% interval
  below 0; otherwise a range and an average over many days, no number. (b) A part is proposed for removal if the smaller version is at most 0.05 mmHg worse in SBP, upper end
  at most +0.10, and people more than 2 mmHg worse rise by at most 1 point. (c) "Learns the person's own ageing speed" stays a claim only if own weights beat another person's
  weights, 95% interval below 0. The rules decide what version 2 of the plan proposes, nothing else.

## 2026-12-29: result of step M

- `16_no_cuff.py` (Kaggle `ra-tta-exp2-no-cuff` v1, 9 min), `results/pilot_m_no_cuff.txt`. 399 used ICU patients, PPG alone; 340 of them have at least 8 readings and are judged from the
  sixth reading on.
- **Rule (a): no number without an own cuff reading.** With 50 volunteers and no own reading the SBP error is 16.8 against 17.0 mmHg for a constant value: -0.26 (-0.84 to +0.33). Asked
  for was -0.5 with the interval below 0. With 100 volunteers -0.45 (-0.96 to +0.05). DBP does better (-0.72, -1.08 to -0.37). Ranking people whose average is 130 mmHg or more:
  AUROC 0.62 without a reading, 0.83 with one.
- **One reading changes the picture.** SBP error with 0 / 1 / 2 / 3 / 5 readings at the start and none later: 16.8 / 14.8 / 14.0 / 13.2 / 11.9. The mean of the same readings gives 17.4 / 15.9 / 14.8 /
  13.4 for 1 / 2 / 3 / 5. Method minus this mean with one reading: -2.65 (-3.20 to -2.11).
- **Weak point found:** with one to five readings the 90% range holds only 84 to 87% (one reading 79 to 80% if only 5 to 10 volunteers taught the place). It has to be widened in development.
- **Rule (b), parts that can go.** 30 experts (6 restless x 3 signals + 12 that keep the reading) do as well as 120: +0.02 (-0.01 to +0.05), 9% of people more than 2 mmHg worse instead of 10%. Speed and
  cuff-noise variants can go. Signal variants cannot (+0.07, +0.03 to +0.12). The 2% reset does nothing between 0 and 10%. The place needs only 6 of its 14 numbers here: two means and four
  spreads (+0.03, -0.02 to +0.08); means alone are not enough (+0.27, 19% worse).
- The floor of 10% for the keep experts changes nothing on average (without it -0.02). It works as a safety setting: at 25% only 7% of people get worse and the error rises by 0.09, at 50% 5% and 0.31.
- **Rule (c): the personal part is real but small.** Own weights against the weights of another person: SBP -0.12 (-0.19 to -0.05), DBP -0.07 (-0.11 to -0.03). Against the weights of the place:
  -0.05 (-0.11 to +0.02), and 10% instead of 12% of people get worse.
- **Low and high pressure, grouped by the LAST reading** (known when the estimate is made): below 100 mmHg the held reading is 7.8 too low, the method 1.4 too low; from 140 on 13.1 and 4.5 too high.
  The error grouped by the NEXT reading (step K) mixes in sudden changes and chance.
- The range knows when it is unsure: from the narrowest to the widest fifth the error rises from 7.9 to 14.0 mmHg, and 87 to 89% of readings lie inside in every fifth.
- **Harm after taking out reading noise:** 4.6% of people (1.3 to 7.7%) are truly more than 2 mmHg worse than with the last reading held; 6.0% look so in the raw count of this analysis.
- Nothing of the method was changed. The results only shape version 2 of the plan, which waits for the student's approval.

## 2026-12-29: step N, the smaller version on other people (rules fixed before the run)

- Why: step M removed the parts one at a time and on people who had been looked at three times. A plan may only propose the smaller version if all changes together hold on OTHER used people.
- `17_small_version.py`, analysis only: the 376 used ICU patients of step E, network values as stored there (ECG and PPG). FULL is the method of steps I to M: 108 + 12 experts, 2% return, 14 numbers.
  SMALL has 18 + 12 experts, no return, six numbers. Tested on artificial people first: there SMALL was clearly worse without own readings, because the numbers that describe the signal stay
  as they were in surgery. The rule therefore also looks at people with few or no readings.
- **Rules, before any result.** (a) SMALL is proposed if, with one reading an hour, SBP is at most 0.05 mmHg worse than FULL, upper end at most +0.10, people more than 2 mmHg worse than the last reading
  held rise by at most 1 point, and with 0, 1, 2, 3 and 5 readings at the start SBP is at most 0.15 mmHg worse each time. If not, one part goes back, in this order: all 14 numbers, the 2% return,
  108 experts; the first version that passes is proposed. (b) A repair of the range (factors learned on left-out volunteers, by number of own readings) is proposed if the 90% range of SBP then holds 86 to 94%
  for 0, 1, 2, 3, 5 readings and for one an hour. (c) No decision: second look at "no own reading against a constant value".

## 2026-12-29: result of step N: the smaller version is NOT proposed, the repair of the range is not good enough yet

- `17_small_version.py` (Kaggle `ra-tta-exp2-small-version` v1, 19 min), `results/pilot_n_small_version.txt`. The 376 used patients of step E, 312 with at least 8 readings.
- **Rule (a) says: keep FULL.** SMALL fails everywhere (one reading an hour +0.10, +0.04 to +0.16; with 0 to 5 readings at the start +0.16 to +0.47). With all 14 numbers back it is as good as FULL with one
  reading an hour (+0.02, -0.01 to +0.05; 7.2% of people harmed instead of 8.5%), but **with one, three and five readings at the start it is 0.16, 0.22 and 0.17 worse; allowed was 0.15.**
- So step M, which only looked at one reading an hour, was too kind to the smaller version. People with few readings need the variants of speed and cuff noise. **Version 2 of the plan keeps 120 experts and 14 numbers.**
- **The 2% return makes no difference** here either (same version with and without: +0.019 and +0.015 with one reading an hour, equal to two decimals with few readings). Step M found the same (0.00). It goes.
- **Rule (b) fails.** The repair lifts the 90% range from 85 to 89% after one reading, but after five readings at the start it falls to 84.8% (asked for: 86 to 94%). Reason: the factor for "five or more" was
  learned from people with a fresh reading every hour, not from people whose readings are old. The next try has to use the time since the last reading. Open until the worn development.
- **Rule (c), second look, no own reading:** -0.08 mmHg (-0.42 to +0.27) against the constant value, DBP -0.49 (-0.74 to -0.24). The first look (step M) gave -0.26 (-0.84 to +0.33). Two groups agree: without an own cuff
  reading there is no usable systolic number in intensive care.
- **The first own reading again helps most:** FULL goes from 18.06 to 14.58 mmHg (-3.48); the version with 30 experts and 14 numbers -3.32 (-4.61 to -2.04); step M -1.98 (-3.09 to -0.81). FULL with 0 / 1 / 2 / 3 / 5
  readings: 18.1 / 14.6 / 13.8 / 13.2 / 12.1; mean of the same readings 16.7 / 15.5 / 14.8 / 13.5.
- `18_chart_numbers.py` only prints intervals for one chart of the plan from the saved errors of steps M and N.

## 2026-12-29: version 2 of the plan written, waiting for approval

- claude.ai document "Experiment 2: revised proposal (version 2)" with five tabs: Proposal (sections A to S), What changed (against version 1, and the check of the review text from ChatGPT), With and
  without a cuff, Wearable data check (ten questions for every worn set), Mails to send (nothing sent). Version 1 stays as it was.
- New title: "Adaptive Machine Learning for Non-Stationary Wearable Blood Pressure Monitoring in IoT Healthcare Systems: One Model With or Without a Cuff".
- **Three main questions** instead of one: (1) with cuff readings at the bedside (Boston), (2) with cuff readings on a worn sensor (348 locked people of Aurora-BP), (3) without any own cuff reading (the 672 people of
  the two-visit part of Aurora-BP, never downloaded) against a simple guess from age, sex, body size, known high blood pressure and time of day. Holm's correction.
- **Not done before approval:** no code of the method changed, no split of Aurora-BP drawn, no locked file fetched.
- Newly found worn sets: CAS-BP Dataset-1 (1,272 people, smartwatch, four days in three weeks, on request), the 672 other people of Aurora-BP, the Shanghai ring cohort (86 people, on request). CRHE is open now on GitHub
  (29 people; only the structure was looked at). Warwick has no PPG and leaves the plan.

## 2026-12-29: review of version 2 by ChatGPT, and step O (rules fixed before the run)

- The student sent a second review of version 2, asked for a version 3 with the true points in it, and asked for the IoT part to leave the plan. Two of its points need numbers: the 90% range that is too narrow
  (84 to 87% after one to five readings) and a rule that says when no number may be shown because pressure may be low.
- `19_range_and_low.py`, analysis only, on people already used: choice on the 376 of step E, check once on the 399 of step J (PPG alone). Method as in version 2 (108 + 12 experts, 14 numbers, no return). New against
  step N: the factor on the range also depends on the age of the last reading, the range is never made narrower, it is learned from volunteers in every schedule (0, 1, 2, 3, 5 readings at the start; one an hour; one
  every four hours), and it allows for the small number of volunteers. Two ways to learn it: cells, or a smooth line.
- **Rules, before any result.** (a) Choice on the 376: the way whose 90% range of SBP is closest to 90% in its worst group (0, 1, 2, 3, 5 at the start; one an hour; one every four hours; last reading under 1 h, 1 to 4 h,
  over 4 h old); if they differ by less than half a point, the one with the narrower range. (b) Check on the 399: adopted if the range holds 85 to 95% in every one of these groups, the limits of version 2. (c) "No
  number if the lower end of the repaired range is below 90 mmHg" is adopted if, with one reading an hour, at most 5% of the numbers shown are followed by a cuff reading below 90 mmHg.
- Tested on artificial people first (they fit the model, so their ranges hold 92 to 96% before and after).

## 2026-12-29: result of step O: the range is repaired, the rule for low pressure is adopted

- `19_range_and_low.py` (Kaggle `ra-tta-exp2-range-and-low` v1, 11 min), `results/pilot_o_range.txt`. Details from the saved estimates, which decide nothing: `20_range_details.py` (Kaggle
  `ra-tta-exp2-range-details` v1, 1 min), `results/pilot_o_details.txt`.
- **Rule (a):** on the 376 both repairs are 3.3 points off in their worst group. The smooth one is narrower (mean half width 29.4 against 29.9 mmHg) and is taken.
- **Rule (b) PASSES:** on the 399, PPG alone, the range holds 91.7 to 93.4% of the SBP readings in all ten groups (before 87.1 to 91.3%), DBP 91.2 to 93.9%. Mean half width 26.2 before, 30.6 mmHg after.
  6 to 11% of people still have fewer than 75% of their readings inside.
- Before the repair this run gives 87 to 89% after one to five readings, step M gave 84 to 87%. The code of the method is the same (compared line by line; the only difference is the 2% return, which changes
  nothing). Other volunteers were drawn, so the width depends on who teaches. The 20 draws planned for the development will show how much.
- **Rule (c) ADOPTED:** with one reading an hour 2.7% of the numbers shown are followed by a cuff reading below 90 mmHg, against 10.5% without the rule, and 88% of the readings below 90 come while no number is
  shown. **Its price: no number in 54% of the moments.** By the usual pressure of the person: below 100 95%, 100 to 110 80%, 110 to 120 52%, 120 to 130 18%, above 5 to 6%. After one single reading at the
  start the share is 5.3%, just above the 5%. In people whose usual pressure is below 100 the few numbers left are often wrong (29% are followed by a reading below 90).
- **Both display rules together** (lower end below 90, or half width above 30 mmHg): no number in 63% of the moments with one reading an hour, 78% with one every four hours, 96% after one reading at the start
  (the 376: 55, 67 and 84%). At the moments shown, one an hour, the error is 10.2 mmHg against 11.1 for the last reading kept.
- **The width tells how good a number is:** error 6.3 / 8.4 / 9.9 / 11.8 / 13.3 / 15.9 mmHg for a half width under 15 / to 20 / to 25 / to 30 / to 35 / wider.
- **Correction of a sentence in version 2:** "12 mmHg too much when pressure falls below 100" is the mean over ALL next readings below 100. Counted apart (one reading an hour): the last one was below 100 too, method +5.3,
  last reading kept -0.6; a real fall from 100 or more, method +20.5, kept +22.4. Known at the time (last reading below 100): method -1.0, kept -7.8.
- New weak point: after a last reading of 140 or more 86 to 89% lie inside and 9 to 12% fall below the range. The method follows high readings a little too far. To look at in the development.
- Nothing of the method's shared code was changed. The repair is written in the script of step O and moves into the shared code only after the approval.

## 2026-12-30: version 3 of the plan written, waiting for approval

- claude.ai document "Experiment 2: the plan (version 3)", three tabs: Plan (14 short sections), What changed (the eight points of the review, errors of version 2, what left, what is new), Evidence so far. Versions 1 and 2
  stay as they were.
- **The review (ChatGPT, eight points) is right in substance.** The rule for low pressure was missing; the other points were there, but unclear, too short or not solved. All eight are in version 3. The method is not redesigned.
- **IoT is out** (chain, small processor, data sent, title words). Title: "Adaptive Machine Learning for Non-Stationary Wearable Blood Pressure Monitoring: One Model With or Without a Cuff".
- **Errors of version 2 that the review did not see:** the 12 mmHg sentence; the simple guess did not get the question about medicine; the last reading kept is too weak a rival in daily life (now the best simple rule);
  question 3 took its level from people measured with another kind of cuff (now 50 of the 672 teach, 622 are judged); the 672 were to be fetched early, which would close the journals that review the plan first; Boston was
  called another place although the development patients come from the same hospital; a noisy test of strong changes; arterial-line groups without a use.
- **About 2,000 usable people in Boston** rests on the count of 28 December: 55 of 60 never-used records had at least five cuff values in 24 hours. In steps E and J only half of the used people were usable, because they had been
  chosen in experiment 1 for their arterial line and often have few cuff readings.
- **Not done before approval:** no split of Aurora-BP, no download of the 672, no locked file fetched, no shared code changed. First step after the yes: does the network follow and help on the forearm of the 200 (section 8)?

## 2026-12-30: second review (ChatGPT, of version 3), five points checked, version 3 corrected

- The review keeps the method and asks for five corrections. All five are right in substance. No redesign, no new decision.
- **524 or 548 people of Aurora-BP?** Both are right. Experiment 1 opened all 548 (24,798 recordings with a valid cuff reading: 17,243 in daily life, 5,854 in the first visit, 1,701 in the return visit; log of `ra-tta-phase-2-pat` v10).
  524 could be scored with the PPG alone (16 clean windows before the first update, a cuff reading before it, 10 recordings after it). All 548 count as already used.
- **The pulse in Aurora-BP is much shorter than the plan said.** "Two minutes before and after" is how the devices recorded. The public files hold 15 s per reading in daily life, 30 s in the visits and 15 to 27 s (median 19) in the
  two-visit protocol (public sample of 6 + 6 people, only the length was looked at). The error was ours, the review repeated it. The documents do not say whether these seconds lie before or after the cuff value; the cuff
  sits on the other arm. No claim about continuous monitoring.
- **What the rule for low pressure does not catch** (`21_real_falls.py`, Kaggle `ra-tta-exp2-real-falls` v1, 1 min, saved estimates of step O, decides nothing; `results/pilot_o_real_falls.txt`). 399 people, one reading an hour
  (in brackets the 376): of all readings below 90 mmHg 12% (10%) came while a number was shown, with both display rules 10% (8%); **at a real fall, last own reading 100 or more, 40% (35%), with both rules 33% (28%)**, and the
  device then showed 124 (128) mmHg on average while the cuff said 82 (81). Of the requests because of low pressure only 17% (18%) were followed by a reading below 90. So it is a rule for the display, not an alarm, and no
  clinical safety is claimed. Every test reports the four numbers together.
- **The schedule of teaching and judging is now written down exactly** (plan, section 6), as the code does it (`spaced`): first valid reading, then the next one at least 60 minutes after the last teaching reading in Boston; in daily life
  "sitting, arm in the lap" of the first visit, then the next one at least 4 hours later, between 8:00 and 22:00; in surgery at least 15 minutes (new, there was no rule yet). A withheld reading never becomes available for learning.
- **The 50 volunteers in Boston** are drawn at random, taken out first and never judged. About 2,000 people to judge does not include them; the limit for go is 1,500 people to judge.

## 2026-12-30: version 3 is approved, the work on people who wear the sensor begins

- **Approvals (Chandra, 30 December, about 14:45):** the guide agrees that the data use agreement for Aurora-BP covers experiment 2; the random split of the 548 people into 200 for development and 348 locked; the start of the
  work on the 200. Not included: the 348, the 672 people of the two visits, Boston, Seoul, CRHE. They need a second yes after the freeze and the registration.
- No owner of CAS-BP, the Shanghai rings or HEART-Watch has answered yet. The work goes on with what we have; a set that arrives later joins later.
- **New rule for changes** (his wish, and right for the development): the plan may change whenever a problem shows up, and every change is written into [CHANGES.md](CHANGES.md) with date, reason and what we had already seen. For the
  one final test on locked people it is fixed. Sources and table: [PLAN.md](PLAN.md), end of section 12. The plan is now also a file in this folder.
- **The method is now one file,** `scripts/lib/exp2method.py`: schedule, start level (answers and time of day), new last layer, 120 experts, range, simple rules, statistics. `exp2lib.py` stays as it is. `lib/bundle.py` packs a script and this
  file into one text for Kaggle, and the first line of every log names the commit and the fingerprints.
- **Checks on artificial people** (`tests/test_method.py`, all passed): the schedule does what section 6 of the plan says (hand-made day and 300 random days); the estimates are the same as those of the code of steps I to O (largest difference
  1e-12); nothing later than a moment changes its estimate; the value of a withheld reading changes nothing, for the model and for the simple rules; the start level and the last layer find what was put in; on people who follow the model it
  beats the simple rules, and the signal helps.
- **Rule of the draw, before the run** (`30_split_and_dev_data.py`): the coded numbers of the 548 people, sorted, are put into random order with numpy's `default_rng(20261230)`. The first 200 are for development, the other 348 are locked.
  In the locked run the first 50 of the 200 teach the device. The draw reads only file names. After it the script opens the 200 only, and its output holds the 200 only. The test uses unreadable files for the locked people, so a script that
  opened them would fail.
- The table with the answers (age, sex, ...) is one file for all people of the dataset, also for the 672, and holds no blood pressure. The lines of everybody but the 200 are dropped unread.
- `31_surgery_numbers.py` only prints the 14 starting numbers of step O in full, so that later scripts can use fixed values.

## 2026-12-30: the split is drawn, the data of the 200 are ready

- `30_split_and_dev_data.py` (Kaggle `ra-tta-exp2-worn-dev` v1, private, 2 min), commit f866053, `results/worn_split_and_dev.txt`. **200 development people, 348 locked.** The lists are in the private output (`split.json`); here are their
  fingerprints (sha256 of the numbers joined by line breaks): development sorted `d9e4838076dfc268...`, locked sorted `3ce12a09fc5421f6...`, the 50 who teach in the locked run, drawn order, `0d9923f70bcdd955...` (in full in the
  result file).
- The 200: average age 44, half are women, 47% know of high blood pressure, 39% take medicine for heart or pressure. Every question of the start level is answered by all 200. Skin tone is known for only 55, so results by skin tone will be thin.
- 9,151 valid cuff readings, 6,418 of them in daily life (median 34 per person). **194 people have at least 8 in daily life and are judged.** The first own reading ("sitting, arm in the lap") is missing in fewer than 10 people.
- 97.6% of the daily-life readings have a pulse recording, 91.2% a readable pulse.
- Systolic pressure in daily life: average 125.9, SD between people 13.1, inside a person 14.0 mmHg. A person moves as much in a day as people differ from each other.
- `31_surgery_numbers.py` (`ra-tta-exp2-surgery-numbers` v1, 2 min), `results/surgery_numbers.txt`: the 14 starting numbers in full; they are now fixed values in `exp2method.py`.
- **A detail of the method settled before the first run:** the start level is learned on all training people, so what is left has the average 0. The average of the 50 volunteers alone is no longer added on top (artificial people showed that it only
  brings the luck of the draw into it). Without own reading and without signal the method is now exactly the simple guess, so in question 3 only the pulse can make a difference.

## 2026-12-30: rules of the first test on the worn sensor, before the run

- `32_first_worn_test.py`, on the 200. The rules stand at the top of the script and are printed first in its log. In short: five folds by person, four times; the 14 numbers from 50 people drawn at random each time; SBP decides.
  (1) the signal follows: average correlation inside a person above 0; (2) it helps: error on the schedule below that of the same method without signal; (3) the version with the lowest error is taken; (4) with own readings: below the best simple
  rule, and at least 0.5 mmHg below the last reading kept; (5) without own reading: the error of the person's average below that of the simple guess. All with intervals.
- Tested on artificial people: with a signal that follows pressure it is found (-1.5 mmHg), with a signal that does not, nothing is found (0.00).

## 2026-12-30: first test on the worn sensor: the signal helps, the method beats the best simple rule; without an own reading it does not

- `32_first_worn_test.py` (Kaggle `ra-tta-exp2-first-worn-test` v1, 22 min), commit fcc3811, `results/first_worn_test.txt`. 194 people, 6,398 judged readings, about 4 teaching readings per person in 24 hours. Development, used people.
- **Rule 1, the signal follows: PASSES.** Average correlation inside a person with systolic pressure in daily life: network as it is +0.15, new last layer +0.25, pulse rate alone +0.41, all intervals above 0. After answers and time of day
  are taken away: +0.09, +0.30, +0.24.
- **Rule 2, it helps: PASSES.** On the schedule -0.34 mmHg (-0.44 to -0.24) against the same method without signal. The network as it was trained in surgery does not help (-0.03, -0.07 to +0.01); the pulse rate alone gives -0.18.
- **Rule 3:** new last layer with pulse rate (10.10 mmHg); without the pulse rate it is the same (10.10).
- **Rule 4, with own readings: PASSES.** SBP error 10.1 mmHg; best simple rule (own average and time of day) 11.0; last reading kept 13.5. Differences -0.94 (-1.19 to -0.69) and -3.41 (-3.89 to -2.93). More than 2 mmHg worse than with the last
  reading kept: 6% of people, chance alone would show 14%. The method without any signal also passes: -0.60 (-0.84 to -0.36) against the best simple rule.
- **Rule 5, without own reading: FAILS.** Error of the person's average 9.38 against 9.46 mmHg for the simple guess, -0.08 (-0.24 to +0.09). So without an own reading the device shows a range and asks for one reading, as planned for this
  case. For single readings the signal lowers the error a little (13.0 against 13.3), and for diastolic pressure also that of the average (6.15 against 6.54, -0.40, -0.66 to -0.14).
- One reading at the start and none later: 11.2 mmHg against 13.8 for the reading kept and 12.5 for the best simple rule. Three: 10.9 against 11.9. Five: 10.4 against 11.3.
- At night, more than 8 hours after the last own reading: 11.3 mmHg against 19.5 for the reading kept and 12.5 for the best simple rule.
- Who teaches hardly matters: over the four repeats the gain against the best simple rule is 0.91 to 0.97 mmHg.
- The version was chosen on the same people, so these numbers are a little too good. Only the 348 decide.

## 2026-12-30: rules for the range, for the parts of the method and for the rivals, before the runs

- `33_worn_range.py`: the 90% range and the display on the worn sensor. (A) After the repair the range holds 85 to 95% of the SBP readings in every group. (B) Width limit: the smallest of 25, 30 and 35 mmHg that leaves a number in at least half of
  the moments on the schedule. (C) With "no number if the lower end is below 90" at most 5% of the shown numbers are followed by a reading below 90.
- `34_parts_and_rivals.py`: (A) every part is taken out once; a part has shown its use if the error rises by at least 0.1 mmHg without it, interval above 0, on the schedule, with one reading at the start or without an own reading. (B) Rivals: the four
  simple rules, network with last offset, own average pulled to the simple guess, the same with the signal (linear mixed model), one trust for everybody, last layer fine-tuned on own readings, boosting. The method stays if all of them have a higher
  error on the schedule, interval above 0; otherwise it is thought over before anything is locked. The update without true readings (the harmful method of experiment 1) is not in this run.
- Tested on artificial people who are all alike in how their pressure moves. There a linear mixed model does as well as the 120 experts, as it should. Whether real people differ enough for the experts to pay is the question of (B).

## 2026-12-30: checks of the first test, expectations before the run

- `35_controls.py` decides nothing, it looks for mistakes: (1) schedule and simple rules again with other, very plain code; expected: the same numbers. (2) Pulse signals of the test people in random order inside each person; expected: no gain over
  the method without signal. (3) The pulse of the reading before instead of the pulse of now; expected: a smaller gain.

## 2026-12-30: the range holds on the worn sensor, and the checks find no mistake

- `33_worn_range.py` (Kaggle `ra-tta-exp2-worn-range` v1, 20 min), commit 8e03a55, `results/worn_range.txt`; 194 people, signal "new last layer and pulse rate".
- **Rule A PASSES:** after the repair the 90% range holds 91.1 to 92.4% of the systolic readings in all nine groups (before 88.7 to 90.3%), the diastolic 90.2 to 92.5%. Its mean half width is 23 mmHg on the schedule, 25 after one reading at the
  start and 29 without an own reading. In daily life the raw range was already almost right; in intensive care it was not.
- **Rule B: the limit on the width is 25 mmHg.** Alone it leaves a number in 80% of the moments on the schedule (30 mmHg: 97%, 20 mmHg: 16%). Together with "lower end 90 or higher" a number is shown in 69% of the moments, after one single
  reading at the start in 45%.
- **Rule C PASSES:** 0.5% of the shown numbers are followed by a reading below 90 (2.4% without the rule). The other three numbers, with both display rules: 14% of the readings below 90 and 17% of the real falls came while a number was shown, and
  89% of the requests because of low pressure were needless.
- The width tells how good a number is: error 8.5 / 9.8 / 11.3 / 13.0 mmHg for a half width of 15 to 20 / to 25 / to 30 / to 35.
- `35_controls.py` (`ra-tta-exp2-controls` v1, 9 min), commit a9c1e5d, `results/worn_controls.txt`. **All three as expected:** plain code gives the same errors of the simple rules (largest difference 0.00001 mmHg); with the pulse signals in random
  order the gain is gone (+0.17 mmHg, worse than no signal); with the pulse of the reading before it is almost gone (-0.04, -0.12 to +0.04). So the gain of 0.3 mmHg comes from the pulse of the moment itself.

## 2026-12-30: parts and rivals on the worn sensor: the method beats every other method, but its 120 experts are not worth more than one

- `34_parts_and_rivals.py` (Kaggle `ra-tta-exp2-parts-and-rivals` v1, 23 min), commit c62d9b2, `results/worn_parts_and_rivals.txt`. 194 people, SBP, on the schedule the method has 10.09 mmHg.
- **Rivals.** All other kinds of method have a higher error, interval above 0: last layer fine-tuned on own readings +0.19 (0.05 to 0.33), linear mixed model with the signal +0.21 (0.07 to 0.35), boosting +0.32 (0.16 to 0.48), own average pulled to the
  simple guess +0.58, own average and time of day +0.94, network with last offset +4.54. With 1 or 3 readings at the start and none later, the mixed model and the fine-tuned layer do as well as the method (differences up to 0.08, intervals over 0).
- **Rule B FAILS all the same, because of our own simple version:** one expert, one trust for everybody (the 14 numbers as they are) has 10.08 mmHg, -0.02 (-0.10 to +0.07). It must be thought over before anything is locked.
- **Parts that have shown their use** (error rises by 0.1 mmHg or more without them): the signal (+0.34), the time of day (+0.50), the questions (only without own reading, +0.56), the volunteers (+0.32 without any).
- **Parts that have not:** personal weights (-0.01), the 12 experts that keep the last reading (-0.03), all experts but one (-0.02). **25 volunteers are as good as 50 or 100;** 10 are a little worse (+0.08, 0.04 to 0.13).
- Why: in 24 hours a person gives about four own readings. That is too few to learn what kind of person this is, and the 14 numbers of the group already fit most people.

## 2026-12-30: rules for the question "are the 120 experts needed?" in intensive care, before the run

- `36_experts_in_icu.py`, on the 376 and 399 patients who are already used. There a person gives more own readings (about one an hour for 16 hours), so the experts have a better chance. Three simpler versions against the full one: weights that never
  change, no keep experts, one expert. A simpler version is good enough in a group if its error is at most 0.1 mmHg higher (upper end of the interval at most 0.2) in each of four schedules, and at most 2 points more people get more than
  2 mmHg worse than with the last reading kept. **If a version is good enough in both groups and on the worn sensor, the simplest such version becomes the method.** If not, the 120 experts stay.

## 2026-12-30: the 120 experts stay: they do not lower the average error, they protect people

- `36_experts_in_icu.py` (Kaggle `ra-tta-exp2-experts-in-icu` v1, 15 min), commit a674a2a, `results/experts_in_icu.txt`. 376 and 399 used patients, four schedules. **By the rule none of the three simpler versions is good enough, so the method stays.**
- **One expert:** the same average error (differences -0.16 to +0.07 mmHg, no interval away from 0), but **14.6 and 14.8% of the people get more than 2 mmHg worse than with the last reading kept, against 8.2 and 9.2% with the 120 experts.** Allowed were
  2 points more; it is 6.
- **Without personal weights:** up to 0.19 mmHg worse with one reading at the start, 1 point more people get worse.
- **Without the 12 keep experts:** the average error is the same or a little lower (-0.19 to +0.01), but 2.6 and 2.1 points more people get worse, just above the limit.
- **What this means for the paper:** the sentence "personal weights make the method more accurate" is not true and must not be written. True is: the average is the same, and fewer people are harmed. The stop rule of week 3 (no other method is better) is met: every other
  kind of method has a higher error on the worn sensor, and the one that is equal harms more people in intensive care.

## 2026-12-30: who gets worse in daily life

- `37_who_gets_worse.py` (Kaggle `ra-tta-exp2-who-gets-worse` v1, 1 min, saved errors of step 34, decides nothing), commit d576cc7, `results/worn_who_gets_worse.txt`. People whose SBP error is more than 2 mmHg above that of the last reading kept: the method
  **5.4%**, one expert 6.4% (+1.0 points, 0.0 to 2.3), boosting 7.5%, last layer fine-tuned 8.5% (+3.1, 0.8 to 5.8), linear mixed model 9.0% (+3.6, 1.2 to 6.4), own average pulled to the simple guess 9.4%, nobody teaches (surgery numbers) 10.7%.
- Spread of the gain between people, for the power table: 1.78 mmHg against the best simple rule, 3.45 against the last reading kept, 1.19 without own reading (error of the average). With these the half widths of the locked tests would be 0.23 mmHg for
  question 2 (348 people) and 0.11 for question 3 (622, if resting readings behave like those of daily life). To be calculated again before the registration.
- The plan document (version 3) now holds these results: section 8, section 12, tabs What changed and Evidence so far. `PLAN.md` is its copy (revision 68).

## Next steps (state 30 December 2026, evening)

1. **Without own reading:** the network as it is seems to know a little about the level of a person (-0.20 mmHg for the person's average, -0.45 to +0.05), the new layer about the changes. Try both together: level from the first, changes from the second. Rule before the run.
2. **More signal:** the motion sensor of the same device (lying or upright, moving or not) is in the files and not used yet. A watch has one too. A change of the plan, so it needs a line in CHANGES.md with its reason.
3. **Rivals still missing:** the whole network taught by the same cuff readings (needs a GPU; 30 free hours a week), and the update without true readings.
4. The changes of section 10: day and night, posture, exercise, age of the reading.
5. 20 draws of the volunteers are done (four repeats of five folds); the final settings are learned on all 200, then freeze, rehearsal and registration.

## 2026-12-30, evening: go on with three things (Chandra: yes)

(1) the case without an own reading, (2) the motion sensor, (3) the last two comparison methods. Changes 5 and 6 in [CHANGES.md](CHANGES.md).

- `38_motion_and_windows.py` only prepares data of the 200: the direction of gravity and the movement of the forearm in the seconds of each reading, and the 10-second pulse windows (to train a whole network). The motion sensor sits in the wrist unit on the
  same arm as the pulse sensor. The log also shows when the recordings lie relative to the time of the cuff reading in the table, a point that is open in section 6 of the plan. Tested on artificial files; the file of a locked person in the test cannot be read.

- **Rules for the case without an own reading, before the run** (`39_no_own_reading.py`, change 6): two situations, (A) the sitting and lying readings of both study visits, as in main question 3, and (B) daily life. Five ways to add the pulse to the simple
  guess: the network's value as it is, the pulse rate, both, a layer learned between people on the 384 frozen features, and that layer with the network's value. The way with the lowest SBP error of the person's average in (A) is taken if the 95%
  interval of its gain over the simple guess lies below 0, and if it is not worse than the simple guess in (B). Otherwise the start level stays without the pulse.

## 2026-12-30, evening: without an own reading the pulse says too little about the level; the motion sensor is not in the daily-life files

- `39_no_own_reading.py` (Kaggle `ra-tta-exp2-no-own-reading` v1, 1 min), commit 06efc42, `results/worn_no_own_reading.txt`. 194 people. **By the rule: NOT taken.** Error of the person's average, SBP, minus the simple guess: at rest (both study visits)
  network's value as it is -0.17 mmHg (-0.49 to +0.15), with the pulse rate -0.15, level layer -0.11; in daily life -0.08, -0.18 (-0.44 to +0.09) and -0.17. In people who were left out the pulse explains only 5 to 8% of what the questions leave open of the
  usual systolic level. For the diastolic average in daily life there is a small gain: -0.38 (-0.71 to -0.07).
- So the start level stays without the pulse, and a person without an own reading gets a range and the request for a reading. What could help is more people to learn from: here 157 people are 157 examples. CAS-BP would add 1,272.
- `38_motion_and_windows.py` (`ra-tta-exp2-worn-more` v1, 2 min), commit 1198290, `results/worn_more.txt`: 16,320 readable pulse windows of the 200. **The motion sensor could be used only in the study visits:** in the daily-life files its average is taken out, so
  the direction of gravity is lost (seen in the public sample). The open point of section 6 of the plan stays open: the recordings of the visits and of daily life start at 0 s of their own clock.
- The authors give arm angle, movement and the steps of the last 5 and 30 minutes in one table for everybody, also for the 672 people who must stay closed. `38b_arm_and_steps.py` therefore does not download it: it asks the server for pieces, reads only as far as
  the 200 reach, and stops before the lines of the others. `tests/test_arm_and_steps.py` counts the bytes that are asked for: at most one line (800 bytes) of the other group, and it is dropped unread.

- First run of `38b_arm_and_steps.py` (Kaggle `ra-tta-exp2-worn-steps` v1, commit bc4eaab): **stopped after 2.5 minutes, nothing was saved.** The server of the dataset answered "504 Gateway Time-out" in the middle of the table. The script now waits and asks
  again; the test has a server that is busy now and then. The arm and steps of the 200 people had not been compared with anything.

- **Rules for arm position, movement and steps, before the run** (`40_arm_and_steps_test.py`, change 5): same people, stream, schedule, folds, volunteers and method as in the first test. Three signals: the pulse as now | arm angle, movement and the steps
  of the last 5 and 30 minutes, without the pulse | both, one layer after the other (the pulse layer learns what arm and steps leave open). They are taken into the method if, together with the pulse, they lower the SBP error on the schedule by at least
  0.1 mmHg against the pulse as now, with the 95% interval below 0. If they are taken, every rival gets them too, and the comparison with the rivals is run again. Steps are not known at the study visit; there they count as 0, because people had been
  sitting for ten minutes.

## 2026-12-30, evening: arm position, movement and steps are as good as the pulse, but miss the limit by a hair

- `38b_arm_and_steps.py` (`ra-tta-exp2-worn-steps` v2, 21 min, most of it waiting for the server), commit 22551a1, `results/worn_steps.txt`. The 24-hour group stands first in the table, so the reading stopped inside it: 19.9 of 30 MB, **not one byte of the
  lines of the 672 other people was asked for.** 177 of the 200 have arm and steps, in 94 to 95% of their daily-life readings; the pressures of both tables are the same. Our pulse rate is the same as that of the authors within 5 beats in 84% of the readings.
  Without a step for half an hour SBP is 12.6 mmHg below the person's own average, with more than 600 steps 5.4 above.
- `40_arm_and_steps_test.py` (`ra-tta-exp2-arm-steps` v1, 13 min), same commit, `results/worn_arm_and_steps.txt`, 194 people. SBP on the schedule: pulse as now 10.09 mmHg; arm, movement and steps **without any pulse 10.11** (+0.02, -0.09 to +0.12); both **9.99**
  (-0.10, -0.18 to -0.02). **By the rule NOT taken:** the limit was a gain of 0.1, and the gain is a hair smaller. The limit was written down before, so it is not moved now.
- With readings only at the start both together gain more: -0.16 (-0.25 to -0.07) with one reading, -0.17 (-0.28 to -0.07) with three; DBP on the schedule -0.16 (-0.22 to -0.09). Without an own reading nothing is gained (-0.08, -0.19 to +0.03).
- **What this means for the paper:** a step counter says as much about the changes of blood pressure in daily life as a network that reads the pulse. It would be wrong to write only "the pulse signal helps". So the locked test gets one more comparison method:
  the same method with arm, movement and steps instead of the pulse (change 7).
- `43_worth_of_the_signals.py` (`ra-tta-exp2-worth-of-signals` v1, 1 min, saved errors, decides nothing), commit 5c21798, `results/worn_worth_of_the_signals.txt`. SBP on the schedule, against the method without any signal (10.44 mmHg): pulse -0.34 (-0.44 to -0.24), arm and
  steps -0.32 (-0.43 to -0.22), both -0.44 (-0.56 to -0.32). **The pulse still says something that arm and steps do not say: -0.12 (-0.17 to -0.07) on top of them;** DBP -0.11 (-0.14 to -0.07), and without an own reading -0.23 (-0.33 to -0.13). So about two thirds of
  what the pulse is worth can also be had from a step counter.

## 2026-12-30, evening: rules for the last two comparison methods, before the runs

- `41_networks_for_the_last_rivals.py` (graphics card) trains the networks and saves only values, `42_last_rivals_test.py` judges them. First repeat of the five folds of the first test, same people, stream, schedule and volunteers.
- **(A) The whole network** is trained on with the cuff readings of the training people, all weights and not only the last layer. It starts at the closed formula and has the same aim (mostly the changes inside a person). Six tries and the number of epochs are chosen in four
  parts of the training people. **(B) Personal training:** at every new own reading all weights are trained again on the own readings of the person so far. **(C) Update without true readings,** as in experiment 1 (weights of the normalization layers, 16 clean
  windows, again after 8 new ones), six tries of experiment 1.
- **Rule 1: the method stays if both rivals have a higher SBP error on the schedule, interval above 0:** the whole network taught by the own readings (A, then B, plus the average rest of the own readings; best of 18 settings, chosen on the training people), and the
  method with a network that updates itself without true readings (C; best of six settings, chosen on the volunteers).
- **Rule 2: the whole network becomes the signal of the method** if it lowers the SBP error on the schedule by at least 0.1 mmHg against the closed last layer, interval below 0. Then every rival gets it too and the comparison is run again. Otherwise the closed formula
  stays, because it needs no training on a graphics card.
- **Rule 3:** the share of people who get more than 2 mmHg worse than with the last reading kept is reported for every method; for the update without true readings also against the frozen network, with and without own readings.
- Checked on artificial people (`tests/test_networks.py`, 6 minutes): many networks at once give the same as torch's own layers; the update is the same as the code of experiment 1 in 60 cases; personal training is the same as a plain loop; the whole network starts
  at the closed formula; nothing but the own readings of a tested person is used, and nothing from later.

## 2026-12-30, night: the last two rivals; the whole network is a better signal and is taken

- `41_networks_for_the_last_rivals.py` (`ra-tta-exp2-networks` v1, two T4 cards, 56 min of computing after half an hour in the queue) and `42_last_rivals_test.py` (`ra-tta-exp2-last-rivals` v1, 9 min), commit 5c21798, `results/worn_networks.txt`,
  `results/worn_last_rivals.txt`. 194 people, first repeat. Before that a speed test with artificial people (`ra-tta-exp2-speed-test` v1) hung and was stopped after an hour: its parent process had calculated before the two card processes were started. The
  real script does not do that (checked on this side).
- **Rule 2: the whole network as a signal is TAKEN.** Trained on with the cuff readings of the training people, it explains 10 to 13% of the systolic changes in people it has not seen, the closed last layer 8 to 9%. Inside the method: 9.96 against 10.12 mmHg on the
  schedule (**-0.16, -0.24 to -0.08**), -0.20 (-0.32 to -0.07) with one and -0.25 (-0.37 to -0.12) with three readings at the start, **-0.31 (-0.43 to -0.19) without any own reading;** DBP -0.19 (-0.26 to -0.12). The error of a person's average without
  an own reading falls from 9.43 to 9.19 (-0.24, -0.41 to -0.08); the simple guess has 9.51.
- **Rule 1: the method as it was "must be thought over".** The whole network taught by the own readings has 10.30 (+0.19, -0.02 to +0.40): the interval touches 0. The network that is updated without true readings has 10.13 (+0.02, 0.00 to +0.04). Both rivals are judged again
  against the method with the new signal.
- **Personal training does not help:** the weakest of the six settings was chosen in every fold, and without any personal training the same network has 10.14. 8.8% of the people get worse than with the last reading kept (the method 4.6%).
- **The update without true readings brings nothing in daily life:** the more steps, the worse (ten steps +0.14 to +0.15 mmHg on the schedule, +0.16 without an own reading). Nobody is harmed on the schedule, 2.1% without an own reading with ten steps. The large harm
  of experiment 1 does not appear, because here the level comes from the cuff and from the questions and not from the network.
- By rule 2 every rival now gets the new signal too, and the comparison is run again (next entry).

## 2026-12-30, night: rules for the comparison with the new signal, before the runs

- The signal of the method is now the whole network (change 8), so everything that depends on it is judged again: same people, stream, schedule, folds and volunteers, four repeats. `44_networks_all_repeats.py` (graphics card) trains the networks and saves only values;
  `45_comparison_again.py` and `46_range_again.py` judge them. The shared code is now in `lib/exp2net.py`; `tests/test_net_library.py` shows that it gives the same as script 41 and as the code of experiment 1.
- **What is different from script 41:** (A) two tries instead of six, learning rate 0.0001 and 0.0003 with fixed signal statistics, because the others brought nothing. (B) Weaker settings for the personal training (0.00001, 0.00003, 0.0001; 5 and 20 steps), because the
  weakest one was chosen in every fold. (C) The update without true readings starts from the new networks, with the settings that experiment 1 used for this dataset (0.0003; 1, 3 and 10 steps).
- **Rule 1, the method stays** if every other kind of method has a higher SBP error on the schedule, interval above 0, now that all have the same new signal: the simple rules, the own average pulled to the simple guess, the linear mixed model, the last layer fine-tuned on
  own readings, the whole network taught by the own readings, boosting. If one has not, the method is thought over before anything is locked. (One expert instead of 120 is not a rival here: that was decided in intensive care by the number of people who get worse. It is
  reported.)
- **Rule 2, the update without true readings** is one step more in our own method, so it has to earn its place: it is taken only if it lowers the SBP error on the schedule by at least 0.1 mmHg, interval below 0. Otherwise the network stays fixed between cuff readings.
- **Rule 3, without an own reading** (question of week 2 of the plan, asked again because the signal has changed): the answer is yes if the SBP error of the person's average in daily life is lower than that of the simple guess, interval below 0. The same at rest in both
  study visits, as in main question 3, is reported beside it.
- **Rule 4, range and display:** the rules of the first range test stay as they are (85 to 95% of the readings inside the range in every group; the limit of 25 mmHg stays if it leaves a number in at least half of the moments; at most 5% of the numbers shown on the schedule
  followed by a reading below 90).
- Reported without a rule: the method with the closed last layer, without any signal, and with a step counter instead of the pulse; the simpler versions of the experts; the people who get worse with each method.

## 2026-12-30, 21:20: no waiting for weeks (Chandra's wish); tests of change and final networks, rules before the runs

- Chandra: every step starts as soon as the one before is finished, without a question in between; Kaggle runs are checked by schedule. Two points stay as they are, because the locked people can be opened only once: the public registration, which Chandra makes in the own
  name, and the second yes of Chandra and the guide.
- `44_networks_all_repeats.py` is finished (`ra-tta-exp2-networks2-a` and `-b`, 49 and 50 min), commit ace6bf6, `results/worn_networks2_a.txt`, `_b.txt`. In people who were left out the whole network explains 10 to 14% of the systolic and 14 to 18% of the diastolic changes in
  all 20 folds. `45_comparison_again.py` and `46_range_again.py` are running.
- `47_networks_for_change_and_final.py` (graphics card): (1) the values of the whole network at every reading of the study visits, repeats 1 and 2, for tested people from networks that have not seen them; (2) the final networks, which learn from all development people.
- **Rules for the tests of change** (section 10 of the plan, development people, `48_when_things_change.py`), four changes: **(A) age of the reading:** one own reading at the start, judged after under 4, 4 to 8, 8 to 12, 12 to 18 and over 18 hours. **(B) Day and night:** the schedule,
  judged by day (8 to 22 h), at night (0 to 6 h) and in the early morning (6 to 8 h). **(C) Posture and arm:** one own reading while sitting with the arm in the lap, judged at the later readings of the first visit: sitting with the arm with the sensor held up, lying, standing with the
  arm down and up. **(D) Exercise:** the same own reading, judged at "Walking", "Running" and the two readings of the cool down.
- **Passed** (as in the plan) if in no row the SBP error of the method is more than 0.5 mmHg above that of the best simple rule. A row that does not pass is looked at before anything is frozen. **Does it adapt?** The same model with fixed weights runs beside it; only a smaller error, interval
  below 0, counts. Reported in every row: the method without the pulse, the last reading kept, the share of readings inside the repaired 90% range, and how far pressure really moved.

## 2026-12-30, 21:30: rules for the rehearsal and for the freeze, before the runs

- `50_rehearsal.py`: the frozen form of the method (`lib/exp2final.py`: plain numbers in one file with a fingerprint, no training code) is made in every fold from the training people, written to a file, read again and used on the tested development people. Nobody locked is
  read. **It passes if** (1) every error of `45_comparison_again.py` and every range of `46_range_again.py` comes out again, person by person (largest difference below 0.001 mmHg), and (2) nothing that is said before a moment changes when everything after it is changed, and
  nothing at all changes when a reading is changed that the schedule withholds (exactly 0). If it fails, the error is found before anything is frozen.
- It also prints the report of the three main questions in the form of the locked run (rules at 95%, 97.5% and 98.333%). On these people it proves nothing: they taught the method. The spread between people that it prints goes into the power table.
- `51_freeze.py`: the numbers for the worn sensor are learned once more, now from all 200 development people (the first 50 of the draw teach the 14 numbers, the start weights and the range), calculated twice, written to one file and given a fingerprint (SHA-256), as are the
  three final networks. Both fingerprints go into the public registration. It is run only after the tests of change and the rehearsal have been read.
- Both scripts were tried on artificial people first: rules 1 and 2 of the rehearsal pass there (largest difference 0.000002 mmHg), and the freeze gives the same fingerprint every time.

## 2026-12-30, 21:45: comparison and range with the new signal

- `45_comparison_again.py` (`ra-tta-exp2-comparison` v1, 31 min) and `46_range_again.py` (`ra-tta-exp2-range-again` v1, 17 min), commit 45db8fd, `results/worn_comparison_again.txt`, `results/worn_range_again.txt`. 194 people, four repeats of five folds.
- **Rule 1: the method STAYS.** On the schedule (about four own readings in 24 hours) it has 9.96 mmHg SBP. Every other kind of method has more, now that all of them have the same new signal: whole network taught by the own readings 10.11 (+0.15, 0.01 to 0.29), last layer
  fine-tuned 10.12 (+0.16, 0.03 to 0.30), linear mixed model 10.14 (+0.18, 0.04 to 0.32), boosting 10.36 (+0.39, 0.23 to 0.56), own average pulled to the simple guess 10.67 (+0.71), own average and time of day 11.03 (+1.07, 0.81 to 1.33), own average 12.46, last three
  12.53, last reading kept 13.51 (+3.55, 3.06 to 4.02).
- **The gap to the three learning methods is small (0.15 to 0.18 mmHg), and with one or three readings at the start they are as good as the method** (-0.06 to +0.01). What separates them is harm: 5.0% of the people get more than 2 mmHg worse than with the last reading kept,
  against 8.2 to 8.6% with these three (+3.2 to +3.6 points, intervals above 0) and 8.1% with boosting. The paper has to say both.
- **Rule 2: the update without true readings is NOT taken** (+0.03, 0.00 to 0.06; more steps make it worse). The network stays fixed between cuff readings.
- **Rule 3: without an own reading the answer stays NO.** The person's average in daily life: 9.29 against 9.46 of the simple guess (-0.17, -0.37 to +0.03); at rest 9.94 against 10.03 (-0.09, -0.20 to +0.02). The first repeat alone had given -0.24 (-0.41 to -0.08); the four
  repeats together do not bear that out. For DBP the method is better in daily life (-0.37, -0.66 to -0.07). Counted over single readings the method is better for SBP too (12.83 against 13.33: -0.50, -0.65 to -0.34), because the pulse follows the changes; it does not know the level.
- **Rule 4: range and display hold.** 91.1 to 92.5% of the readings are inside the range in all nine groups. The limit stays at 25 mmHg to each side: a number is shown in 72% of the moments on the schedule (52.6% after one single reading). 0.4% of the shown numbers are followed by a
  reading below 90; 13% of the low readings and 17% of the real falls came while a number was shown; 89% of the requests because of low pressure were needless.
- **What the signal is worth now:** 0.47 mmHg on the schedule (0.36 to 0.59), 0.55 for DBP. **A step counter no longer does the same:** with arm position, movement and steps instead of the pulse the error is 0.15 higher (0.04 to 0.26). With the closed last layer it had been a draw.
- One expert instead of 120 is as accurate as before (-0.04, -0.13 to +0.05) and harms more people (6.3 against 5.0%, +1.3 points, 0.1 to 2.7).
- Spread of the gain between people, for the power table: 1.88 mmHg against the best simple rule, 3.43 against the last reading kept, 1.45 without an own reading in daily life, 0.81 at rest.

## 2026-12-30, 21:50: the road from the raw files, and the public sample

- For the locked runs the reading of the raw files is now one library (`lib/exp2raw.py`) for development and locked people. `tests/test_raw.py`: on 300 artificial recordings with noise, drift and gaps it gives the same pulse windows as the code of experiment 1, bit by bit.
- **The public sample of the dataset (6 people of the two visits and 6 of the 24-hour group, on GitHub) was used to try the reading of the files:** counts only, 93 of 93 recordings of the two visits are readable. While I looked at the format, two cuff readings of one of these
  people were printed. So that "never opened" stays true for everybody who is judged, the six are taken out of the two-visit group before the draw, if they are in the full table (change 9).

## 2026-12-30, 21:55: the final runs are written, and tried on artificial people

- `lib/exp2raw.py`, `lib/exp2final.py`, `lib/exp2report.py`: reading of the files, frozen method with the answers of the three main questions, and the tables beside them. `61_locked_24_hours.py` (main question 2) and `62_locked_two_visits.py` (main question 3) use nothing
  else. **Both are locked:** without the address of the public registration, the date of the second yes and the registered fingerprints they stop before a file of a locked person is read. Without these they run as a rehearsal on the development people.
- In both, the schedule and every estimate are stored with a fingerprint before the first error is calculated.
- `tests/fake_raw.py` makes a small artificial Aurora-BP in the real file formats (recordings at 500 Hz in a .zip, tables, answers) and sends it through the real scripts 24 (experiment 1), 30, 38 and 47. On it the whole road works for both groups, also in the locked mode.
- **It found an error that would have broken the locked run:** several processes read the same opened .zip file, and their positions got mixed up. Now every process opens the archive itself.
- **Rules for `60_rehearse_the_raw_data.py`** (before the run): (1) table, saved windows and answers give every array of `dev.npz` and `more.npz` again; (2) the recordings with 500 samples a second give the windows of experiment 1 bit by bit for all 200 people; (3) the study
  visits of the 200, written in the format of the closed two-visit group, give the same values of the final networks as on the usual road (within 0.001 mmHg), and the frozen method runs on them from start to end. If one fails, the error is found first.

## 2026-12-30, 22:00: rule for the rehearsal of the Boston data, before the run

- `63_boston_data.py` reads the patients of Boston for main question 1. It is the script of step J (`13_fresh_people.py`) with two differences, both written down now: an ECG is no longer asked for, because the method uses the PPG alone, and at least one hour of PPG is asked for (plan,
  section 5). In step J every patient needed both signals.
- **Rehearsal** on 60 people of step J, who are already used: with the conditions of step J the script must give the saved numbers again (times, cuff readings, network values and arterial line, largest difference below 0.001). Then it counts how many of the same 60 people count with
  the new conditions.
- The 2,490 people of the plan were counted with ECG, PPG and cuff together, so without the ECG there may be a few more.

## 2026-12-30, 22:10: the final run for Boston tried on used patients

- `64_judge_boston.py` (`ra-tta-exp2-boston-judge-rehearsal` v1, 6 min, commit 914ba5e, `results/final_run_boston_rehearsal.txt`) on the 399 patients of step J, who are used and prove nothing: 50 teach, 349 are judged. It runs from start to end. SBP 10.73 mmHg against 12.09 for
  the mean of the last three (-1.35, -1.67 to -1.05) and 12.16 for the last reading kept (-1.43, -1.73 to -1.14); harm 4.9%, by chance 9.1%. All three rules would be met, also at the strictest level. The pulse is worth 0.26 mmHg there (0.17 to 0.34), 50 volunteers instead of
  25 give 0.11 (0.05 to 0.17), and with nobody of the new place teaching the error is 0.74 higher (0.44 to 1.04).
- With the width limit of 25 mmHg, chosen on the worn sensor, a number is shown in only 25% of the moments in intensive care (48% with the rule for low pressure alone).
- **An error in the tables was found and repaired:** 28 of the 349 people have fewer than six readings and are not judged when only the first readings teach; their gaps made the intervals of these rows empty. The answer of the main question was not affected.

## 2026-12-30, 22:15: rehearsal of the Boston data passes

- `63_boston_data.py` (`ra-tta-exp2-boston-rehearsal` v1, 16 min, commit eaa6187, `results/boston_data_rehearsal.txt`): of 60 used people 34 count, the same as in step J, and times, cuff readings, network values and arterial line come out again (largest difference 0.00003). With
  the conditions of the locked run (no ECG asked for, one hour of PPG) the same 34 count, so the change of conditions costs and adds nobody here.
- About 8 seconds for each used person at the allowed speed. The locked run asks for 8,607 never-used people, most of them without a cuff in their record, which takes a moment only: about 10 hours, in four parts that run one after the other.

## 2026-12-30, 22:20: first rehearsal of the frozen method: FAILS in the comparison of the ranges, and why

- `50_rehearsal.py` (`ra-tta-exp2-rehearsal` v1, 30 min, commit 3366b1f, `results/rehearsal_1.txt`). The 24,832 errors of `45_comparison_again.py` come out again without any difference, and the look-ahead test gives exactly 0 for 1,551 series of readings. **But the ranges of
  `46_range_again.py` do not agree** (difference up to 30 mmHg, 7,048 of 51,184 not found). By the rule the error is looked for first.
- **The error is in the comparison, not in the method:** script 46 names a person by the place in the file of all 200, the rehearsal by the place among the 197 who have a stream. From the first person without a stream on, everybody was compared with somebody else. The artificial
  people all had a stream, so the trial could not show it. Repaired, and run again; the rule stays the same.
- The reports of the main questions on people who taught the development, for orientation: question 1 on used patients -0.99 (376 people) and -1.31 mmHg (399 people) against the best simple rule; question 2 on the 194 people -1.07 (-1.33 to -0.81) and -3.55 (-4.02 to -3.06)
  against the last reading kept, harm 5.2% (by chance 10.9%). **Question 3 at rest, with 50 people who teach everything: 10.42 against 10.44 mmHg (-0.03, -0.15 to +0.10).** The honest expectation for question 3 is therefore a "no", or a very small gain.

## 2026-12-30, 22:20: final networks trained; tests of change, second rehearsal and the raw data are running

- `47_networks_for_change_and_final.py` (`ra-tta-exp2-change-final` v1, two T4 cards, 22 min after 40 min in the queue, commit 1f2a1e5, `results/worn_networks_change_final.txt`). In all ten folds the whole network explains 10 to 13% of the systolic and 14 to 18% of the diastolic
  changes in people who were left out. **The final networks learned from all 197 development people with a stream** (learning rate 0.0003, 4 epochs) and give the same values after they are saved and loaded.
- Started: `48_when_things_change.py` (`ra-tta-exp2-when-things-change`), `50_rehearsal.py` again (`ra-tta-exp2-rehearsal` v2), `60_rehearse_the_raw_data.py` (`ra-tta-exp2-raw-rehearsal`).
- The shared code is now also written out by two small notebooks (`ra-tta-exp2-shared-1`, `-2`), because three scripts would be longer than Kaggle's interface takes. Each script checks the fingerprint of every shared file before it starts.

## 2026-12-30, 22:40: the road from the raw files passes; tests of change passed, and a gap after exercise

- **`60_rehearse_the_raw_data.py` passes all three rules** (`ra-tta-exp2-raw-rehearsal` v1, 7 min, commit 3bdfd24, `results/raw_data_rehearsal.txt`): table, windows and answers give `dev.npz` and `more.npz` again without a difference (network values within 0.00002); the recordings at 500 Hz
  give all 16,320 pulse windows of experiment 1 bit by bit; the study visits written in the format of the closed two-visit group give exactly the same values of the final networks, and the frozen method runs on them from start to end.
- **`48_when_things_change.py`** (`ra-tta-exp2-when-things-change` v1, 12 min, commit 527e199 with an addition that does not touch the development, `results/worn_when_things_change.txt`). **Rule: PASSED.** In none of the 16 rows is the method more than 0.5 mmHg above the best simple rule;
  the highest is standing with the arm down (+0.24, -0.19 to +0.68). It is better where pressure moves most: 12 to 18 hours after the only own reading -2.05 mmHg (-2.81 to -1.28), at night -1.66 (-2.25 to -1.09), in the early morning -1.72 (-2.42 to -1.04), right after running -2.52
  (-3.11 to -1.92).
- **Does it adapt? In no row.** The same model with fixed weights has the same error everywhere (largest difference 0.11 mmHg, no interval above 0). So with about four own readings in 24 hours the personal weights bring nothing that can be measured. What helps is that each own
  reading moves the level of the person and that the trust in it fades with time. The paper has to say this plainly, and the word "adaptive" may only mean that.
- **The range does not hold right after exercise:** 73% of the readings after walking on the bike and 30% after running are inside the 90% range (pressure had risen by 15 and 31 mmHg, and the method follows only a part of it). In all other rows 90 to 96%.
- **Rule for a test of one more line on the display, before the run** (`49_fast_pulse_rule.py`; display only, no main question is touched): the rise of the pulse is the rate now minus the average rate at the own readings so far. From a rise of D beats a minute on the device shows no
  number, but "rest first, then measure". D is the smallest of 10, 15, 20, 25 and 30 that hides at most 5% of the numbers of daily life on the schedule. The rule is taken if this D hides at least 80% of the numbers right after running.

## 2026-12-30, 22:50: the pulse rate is no help against wrong numbers after exercise

- **`49_fast_pulse_rule.py`** (`ra-tta-exp2-fast-pulse` v1, commit 0e0bfd1, `results/worn_fast_pulse.txt`). **Rule: NOT taken.** The smallest rise that hides at most 5% of the numbers of daily life is 30 beats a minute (3.6%), and it hides only 15% of the numbers right after
  running. The reason: when the reading after the run was taken, the pulse had already fallen again (median rise 16 beats), while in daily life a rise of 20 beats is common (8% of the shown numbers). So the pulse rate cannot tell the two apart.
- What stays: right after exercise the 90% range holds only 73% (walking) and 30% (running) of the readings, and three minutes later 88%, six minutes later 96%. This goes into the limits of the paper and into the instructions of use: measure after five minutes of rest, as with every cuff.
  The motion sensor of the wrist could be the better sign; the 200 have it for daily life only in part, so this is work for later and no rule is invented now.
- **`66_seoul_data.py`, rehearsal on used patients (v1) stopped with an error** before the first person: four threads asked a new pandas index for the first time at the same moment and got a table instead of one name. Repaired (a plain dictionary), tried again with the artificial server
  and a second track of the same name; runs again as v2. Nothing of the never-used people was opened.

## 2026-12-30, 23:00: Seoul rehearsal, and names in a public dataset

- **`66_seoul_data.py`, rehearsal on used patients** (`ra-tta-exp2-seoul-rehearsal` v2, 1 min, commit c6740fc, `results/seoul_data_rehearsal.txt`): 56 of 60 people count, 808 arm-cuff readings, half of them within 2.4 minutes of the one before, 95% with a readable pulse just before.
  Inside a person the network's value follows the cuff (average correlation 0.50, 45 people who were used to train it), so the time axes of pulse and cuff fit. About one second per person: the never-used people take about 40 minutes. A longer rehearsal with 400 used people is running, for the
  judge (`64_judge_boston.py` with `EXP2_PLACE=Seoul`).
- **The ring dataset CRHE is taken out (change 11).** I wanted to write its script and looked at the form of the files only: names and types of the columns, number of rows. The column for the person's number holds what look like the real names of the 29 patients. No blood pressure was looked at. My
  copy in the workspace is not opened again (it could not be deleted there: the safety check of the workspace asks a person for that). The owners should be told, by a mail that Chandra sends if he wants to.
- **For the record:** while I looked up when the two cool-down readings of Aurora-BP are taken (after three and six minutes of rest, documentation of the dataset), the search also printed these readings of five people of the public sample, 24-hour group. Cool-down readings are never judged in main
  question 2, and no choice was made with them.

## 2026-12-30, 22:50: the rehearsal of the final run passes, and the method is frozen

- **`50_rehearsal.py`** (`ra-tta-exp2-rehearsal` v2, 28 min, commit d9e9be9, `results/rehearsal_2.txt`). **Rules 1 and 2: PASSED.** The frozen form, written to a file and read again, gives all 24,832 errors of the comparison without a difference and all 51,184 half widths of the range within
  0.000002 mmHg. In 1,551 people nothing changes before a moment when everything after it is changed, and nothing changes when a withheld reading is changed (exactly 0). The reports of the three questions on development people and used patients prove nothing; they are those of the first
  rehearsal (question 1: -0.99 and -1.31 mmHg against the best simple rule; question 2: -1.07; question 3: -0.03, -0.15 to +0.10).
- With this, all go-or-stop points of section 12 before the freeze are answered: signal, own readings, other methods, range, rehearsal, and the road from the raw files. **Next: `51_freeze.py`** writes the final settings of the worn sensor from the 200 and prints their fingerprints; then the scripts
  of questions 2 and 3 are rehearsed with exactly these files on development people. From now on a change of the method needs an error as its reason, and a dated entry.

## 2026-12-30, 22:50: FROZEN

- **`51_freeze.py`** (`ra-tta-exp2-frozen` v1, 3 min, commit d7846c5, `results/frozen.txt`). The final settings of the worn sensor: start level from 197 development people, 14 numbers, start weights and range from the 49 drawn volunteers who have a stream, networks from
  `ra-tta-exp2-change-final`.
  - frozen numbers: `7c6e18073f22bfbb4f05c0cca269558aaae3bf04c3f316f1bf760cfe30ba90bc`
  - three final networks: `fbc189a3b7bc9d741fd1cd9f3450e4bb920c036ed6816d21b7691a5db155a57f`
- What the numbers say: people differ by 9.1 mmHg (SBP) after the answers; inside a person pressure moves by 5.4 mmHg within minutes and by 10.5 within hours; the cuff has a noise of 5.8 mmHg; the pulse signal shows about 18% of the changes and 7% of the level.
- `52_lists.py` prints the fingerprints of the drawn lists of never-used people in Boston and Seoul, from names and coded numbers only. The scripts of the locked runs now stop if they find another list.
- **After the freeze, scripts only (no change of the method):** the packed scripts and the list of the six sample people in `62_locked_two_visits.py` carry fingerprints of 16 instead of 64 digits, because the connector to Kaggle refuses files with long number strings.

## 2026-12-30, 23:05: question 3, a weakness found by the rehearsal, before the registration

- **`62_locked_two_visits.py`, rehearsal** (`ra-tta-exp2-question-3-rehearsal` v1, 3 min, commit 0c364b4, `results/question_3_rehearsal.txt`): the whole road works on the study visits of the development people (194 in the table, 1 plays a person of the public sample and is taken out, 50 teach, 143 are
  judged). The numbers mean nothing, because these people have taught the networks.
- **But it shows a weakness.** The gain differs between people by 2.0 mmHg (SD), not by 0.87 as in the rehearsal of 50. Two reasons: (1) 0.87 was calculated from the average of four repeats, and one single run, as it will be, differs more; so the precision stated for question 3 was too good, and that of
  question 2 has to be checked as well. (2) In both scripts the 50 people of the new group teach **everything**, also the formula of the simple guess. The plan (section 4) says that this formula is learned on development people. Learning five answers and the clock from 50 people makes both
  opponents worse and noisier than they have to be.
- **Rule for `53_who_teaches_question_3.py`, before the run:** in every fold 50 training people play the new group and the others the development people. A: the 50 teach everything. B: the formulas and the 14 numbers come from the development people, and the 50 only move the two averages (the
  reference is another one there: two observers instead of an automatic cuff). B is taken if both the simple guess and the method have a lower error of the person's average systolic pressure than with A. The gain of the method over the simple guess is printed, but it is no reason for the choice.
  Nobody of the two-visit group has been opened, and nothing is registered yet.
- `67_locked_steps.py`: arm position, movement and steps of the tested people, for the comparison with the step counter (information only). Tried with an artificial server: the same numbers as `38b_arm_and_steps.py`, no line of the other group, locked without the registration.
- **`61_locked_24_hours.py`, rehearsal** (`ra-tta-exp2-question-2-rehearsal` v1, 6 min, commit 0c364b4, `results/question_2_rehearsal.txt`) with the frozen numbers and networks (both fingerprints found again): 200 people, 197 with a stream, 194 judged, as in development; estimates and
  schedule stored before the first error; every table of the report is there. The numbers are too good (the people have taught everything) and mean nothing. In one run the gain differs between people by about 2.0 mmHg (against the best simple rule) and 3.6 (against the last reading kept).

## 2026-12-30, 23:10: question 3, the 50 volunteers go on teaching everything

- **`53_who_teaches_question_3.py`** (`ra-tta-exp2-who-teaches` v1, 7 min, commit 37a93dd, `results/who_teaches_question_3.txt`): four repeats, 189 people at rest, networks that have not seen the tested people. **By the rule: A stays.** With B the simple guess is a hair better (10.19 against
  10.22 mmHg, -0.02, -0.31 to +0.27) and the method a hair worse (10.22 against 10.15, +0.07, -0.24 to +0.38); B needed both to be lower. So 50 volunteers of the group teach the formula of the start level as well as about 100 other people do. The code that I had prepared for B is not used and was
  taken out again; script 53 holds all versions.
- This makes the plan inexact in one place: section 4 says that the formula is learned on development people. For question 3 it is learned from the 50 volunteers of that group (change 12).
- **What question 3 will probably say.** Taught in this way, exactly as in the locked run, the method is no better than the simple guess on development people: -0.06 mmHg systolic (-0.18 to +0.05); diastolic -0.36 (-0.66 to -0.06). The expected answer for systolic pressure is no.
- **Precision, corrected with single runs.** Question 3: the gain differs between people by 0.7 to 1.4 mmHg (four repeats: 0.87, 0.72, 1.23, 1.43), so with 616 people the half width of the strictest interval is 0.07 to 0.14 mmHg, and a true gain of 0.09 to 0.19 is found in four of five cases. The
  2.0 mmHg of the rehearsal of 62 came from networks that knew the tested people. Question 2: 1.9 mmHg (1.87 to 2.00) against the best simple rule and 3.4 to 3.5 against the last reading kept; what the registration says about it stays (0.25 instead of 0.24 and 0.34 instead of 0.33 after rounding).

## 2026-12-30, 23:30: every promise of the registration checked against the scripts

I went through the list of supporting results in the registration (answer 24) and looked for each of them in the rehearsal logs. Three gaps, all in results that decide nothing; the method, the frozen numbers and the main questions are untouched:

- **The hospital judge did not print the parts of the model.** `64_judge_boston.py` now also prints the method without personal weights, without the 12 keep experts and with one expert, two learning rivals with the same signal and readings (own average pulled to the start level, linear mixed model;
  their settings are chosen on the 50 volunteers), and for every version the share of people who get more than 2 mmHg worse than with the last reading kept. On artificial patients every line of the main answer is the same as before.
- **`65_locked_24_hours_networks.py` had only been tried on artificial people.** It is now rehearsed on Kaggle with the graphics card, and 45 and 48 after it. In its list of teachers the drawn volunteers of the frozen method now stand first (with `EXP2_SMALL=1,1,49`: 49 of the 50 have a stream), so that "the
  method" of the comparison tables is the frozen one and not a method taught by 50 other development people.
- **The text of answer 24 was too general.** It now says which result is given for which group.
- `64_judge_boston.py` with `EXP2_PLACE=Seoul` (`ra-tta-exp2-seoul-judge-rehearsal` v2, 5 min, commit 5f609e2, `results/seoul_judge_rehearsal.txt`): the main answer is that of version 1 to the last digit. The new lines, on training patients of the network and therefore without meaning for the paper: one expert has a lower
  error (17.58 against 18.08 mmHg) but 10.7% instead of 6.8% of the people get worse; the mixed model 17.81 mmHg and 14.9%.
- `64_judge_boston.py` (`ra-tta-exp2-boston-judge-rehearsal` v2, 6 min, commit 5f609e2, `results/final_run_boston_rehearsal.txt`) on the 349 used patients: the main answer is that of version 1 to the last digit, and the lines "1, 2, 3, 5 at the start", which were empty in version 1, are filled.
  - **The mixed model fails in hospital:** 11.45 against 10.73 mmHg (+0.72, 0.47 to 0.98), and 19.2% instead of 4.9% of the people get worse than with the last reading kept. Own average pulled to the start level: 11.76 and 21.5%. Both give every old reading the same weight. On the worn sensor the mixed model was only
    0.18 mmHg behind.
  - **One expert, a correction:** 10.71 mmHg, 6.9% instead of 4.9% of the people get worse. The 14.6 and 14.8% of `36_experts_in_icu.py` count a person whose systolic OR diastolic value is worse, these 6.9% the systolic value alone, as in the registered rule. I had written both kinds of shares side by side without saying so; plan, change
    list and paper now name the definition. The decision (120 experts stay) followed the rule that was written down before, and stays.
  - Without the pulse +0.26 (0.17 to 0.34), without personal weights +0.04 (-0.02 to 0.09), nobody of the new place teaches +0.74 (0.44 to 1.04) and 21.2% worse.
- `67_locked_steps.py`, rehearsal (`ra-tta-exp2-steps-rehearsal` v1, 12 min, commit 37a93dd, `results/steps_rehearsal.txt`): **passes,** exactly the numbers of `38b_arm_and_steps.py`.
- `70_paper_figures.py` draws the two result figures of the paper from the printed totals in `results/`; the locked runs of 45 and 48 print the same tables, so the same code will draw them.

## 2026-12-31, 00:40: the last rehearsal, comparison methods on the people of question 2

- `65_locked_24_hours_networks.py` (`ra-tta-exp2-rivals-rehearsal` v2, 20 min on the graphics card after waiting since 23:12, commit 1c53e45, `results/rivals_rehearsal.txt`), then `45_comparison_again.py` and `48_when_things_change.py` with `EXP2_GIVEN=1 EXP2_SMALL=1,1,49` (`ra-tta-exp2-comparison-rehearsal` v1, 10 min, and
  `ra-tta-exp2-change-rehearsal` v1, 5 min, commit 428e2e5, `results/comparison_rehearsal.txt`, `results/change_rehearsal.txt`). **The road works from start to end.** The method has the errors of the rehearsal of 61: 9.56 mmHg SBP and 6.99 DBP on the schedule, 11.01 for the best simple rule, 13.51 for the last
  reading kept, 5.2% worse. With few or no own readings the two differ by 0.01 to 0.03 mmHg, because the crossed networks of the development people are trained again and a graphics card does not repeat itself exactly (same learning rate and number of epochs; the largest difference of one single value is 6 mmHg).
  The registered final networks speak for the locked people, so question 2 is not touched by this.
- **The numbers mean nothing:** the tested people are the same who taught every method. Boosting profits most from this (9.44 mmHg, with one reading 0.58 below the method), and the printed "RULE 1: must be thought over" is a result of it. In the locked run nobody who is tested has taught anything.
- With this, every script that the registration names has been rehearsed on Kaggle.

## 2026-12-31, evening: decisions of the student, and the steps on osf.io corrected

- **Decisions (message of 31 December, 22:08 IST):** no change to the text of the registration for now; the department pays no fee, so the route is register, test, submit; the locked data may be opened **after** the registration; no waiver of an ethics committee. Still missing before any locked run: the address of the registration, and the yes of the guide with its date.
- **The steps in the text were out of date.** OSF is closing its projects: no new ones since 16 November 2026, read-only from 19 February 2027. Registrations stay. The text now says: start from scratch at osf.io/registries/osf/new, no project.
- **The answers were compared with the official list of fields of the form** (`website/project/metadata/secondary-data.json` in the public code of OSF). All 24 fields have an answer; our number 7 fills "Data identifiers", number 6 "Data access". Files can be attached at "Data collection procedures", "Codebook" and "Manipulated variables"; the code goes to "Codebook".
- `scripts/lib/registration_answers.py` writes the answers as plain text, one block for each field, because the form does not show tables. Only the layout and the references between fields differ from `REGISTRATION.md`. The 25 answers, the code file and its fingerprint are unchanged.

## 2026-12-31, 23:05 IST: the registration exists

- The student registered on osf.io, address [osf.io/8yprc](https://osf.io/8yprc), under embargo. The approval link in the mail gave "An unexpected error occurred", but the page shows "Embargoed registration" (screenshot of the student). By the help page of OSF that state means approved and private. To be confirmed in "My Registrations"; without an answer to the mail it is approved by itself after 48 hours.
- **Nothing locked is opened yet.** Missing: the confirmed state, and the yes of the guide with its date.

## 2027-01-01, 00:42 IST: the locked data may be opened

- **The registration is in force.** The student reports that [osf.io/8yprc](https://osf.io/8yprc) stands as an approved, embargoed registration and that the code file is attached (I cannot open the page, it is private).
- **The second yes.** I had asked for the yes of the guide with its date. The student answered on 1 January 2027, 00:42 IST: "yes open the closed data", and asked to do all open steps without further questions. I take this as the yes of student and guide. The student did not name a date for the guide; I ask for it once more for this diary, and nothing waits for it. The guide's agreement that the data of Aurora-BP are used in this experiment is of 30 December 2026.
- **The code is the registered one:** since commit f1de10a, from which the attached file was made, no script has changed; only `scripts/lib/registration_answers.py`, which writes the answers for the form, came in addition.
- **What runs now, each group once, in the settings of the README:** 63 in four parts one after another (Boston, about 10 hours), 61 (question 2), 62 (question 3); then 64 (question 1), 66 and 64 (Seoul), 65, 67, 45, 48 (comparison methods and changes, for information). The rules stand in the registration, answers 4, 13, 19 and 22, and are printed at the top of every log. A run that stops for a technical reason before a result is started again unchanged, and this is written down here.

## 2027-01-01, 00:50 IST: question 2 stopped for a technical reason, before any estimate

- `61_locked_24_hours.py`, locked run (`ra-tta-exp2-question-2-locked` v2, commit c01d9bc). List, frozen numbers and networks have the registered fingerprints. **It stopped after 15 seconds, while the table was read:** `ValueError: time data "2018-01-01 13:27:20" doesn't match format "%y-%m-%d %H:%M:%S"`. No
  pressure was estimated, no error calculated, nothing printed. (Version 1 of this notebook was only saved to compare its text with the registered script; the script was not started.)
- **Reason:** `exp2raw.table()` asks whether *every* line has a year with four digits. A line without a time stamp makes the answer no, and then all times are read in the wrong form. The code of experiment 1 asked only the lines that have a time. None of the 200 development people has such a line, so no
  rehearsal could show it.
- **Rule for the repair, written before anything is counted:** (1) lines without a time stamp are taken out of the table before it is read; nothing else changes. A reading without a time cannot be placed in the schedule. (2) `71_lines_without_time.py` counts these lines and how many of them hold a valid
  cuff reading; the numbers are reported. (3) On the development people the repaired road must give the rehearsal of 61 again to the last digit.
- **The registration says "started again unchanged", and that would stop at the same place.** So the repair is a deviation, and by the plan (end of section 12) it needs a dated update of the public registration before anybody looks at a result. The student has to file it. Question 2 waits for this; all other
  runs go on.
- 66 (Seoul, data only) was started together with the main questions, although its heading says "after the main questions". It prints counts and no pressure; its judge (64 with `EXP2_PLACE=Seoul`) still runs only after the three main answers are known.

## 2027-01-01, 01:00 IST: MAIN QUESTION 3 is answered

- `62_locked_two_visits.py`, locked run (`ra-tta-exp2-question-3-locked` v1, 13 min, commit c01d9bc, `results/locked_question_3.txt`). 673 people in the table, 6 of the public sample taken out, 50 teach, **617 are judged**, a median of 18 resting readings each, 97.6% with a readable pulse. Every estimate was
  stored before the first error (fingerprint 3fe347ea...).
- **The rule says yes, at every level of the correction:** without any own cuff reading the error of the person's average systolic pressure is 11.35 mmHg with the method and 11.52 with the simple guess: -0.17, 98.33% interval -0.31 to -0.04. Diastolic 7.99 against 8.39 (-0.39, 95% interval -0.53 to -0.26).
- **What it means, said plainly:** the pulse knows a little about the usual pressure of a stranger, and it is worth a sixth of a mmHg. That is 1.5% of the error. The limit of change 10 for showing a number without an own reading was a gain of 0.5 mmHg, so **the device still asks for one reading first.** On the
  development people the same gain was -0.06 (-0.18 to +0.05), so I had expected a no; both results fit a true gain of about 0.1 to 0.2 mmHg, for which this group was large enough.
- For information: with one own reading the error of the later resting readings falls from 12.65 (simple guess) to 6.92 mmHg; there the method is as good as the last reading kept (6.90) and own average with time of day (7.00). With one reading a day old: 8.22 against 8.18 for the reading itself; the 90% range holds
  91.2% and a number is shown at 92% of the moments. People at rest, two visits a day apart: here the reading itself is already hard to beat.
- Groups, without claims: the gain is seen in light skin (568 people, -0.21, -0.32 to -0.09) and not in dark skin (49 people, +0.25, -0.13 to +0.65). Too few people to say whether the pulse helps less there; it has to be named in the paper.

## 2027-01-01, 01:10 IST: the repair for question 2 is checked

- **The count** (`71_lines_without_time.py`, `ra-tta-exp2-lines-without-time` v2; v1 had missed the path of the shared code): of the 17,601 lines of the 348 locked people fewer than 10 have no time stamp, on fewer than 10 people; some of them hold a valid cuff reading, none has a pulse recording. Development people: none of
  10,032 lines.
- **The repair:** `72_take_out_lines_without_time.py` writes the table without these lines and hands it to the registered script by its setting `EXP2_TSV`. `61_locked_24_hours.py` and all its libraries are the registered ones, to the letter. `bundle.py` can now put such a text in front of a script (`BEFORE=`); packed without it, every file comes
  out as before.
- **Rule (3) is met:** on the development people (`ra-tta-exp2-question-2-repair-check` v1, commit 4143a9b, `results/question_2_repair_check.txt`) every printed digit of the rehearsal and the fingerprints of schedule and estimates are the same.
- **Technical trial on the 348** (`73_stop_before_the_errors.py`, `ra-tta-exp2-question-2-trial`): the same road up to the stored estimates and their fingerprint, then it stops; no error is calculated or printed. So one update of the registration is enough, and it can name the fingerprint of all estimates before any error exists.

## 2027-01-01, 01:18 IST: every estimate for question 2 is stored, no error exists yet

- **The technical trial went through** (`ra-tta-exp2-question-2-trial` v1, 7 min, commit 5da4435, `results/locked_question_2_trial.txt`): all 348 people have a stream, 342 have at least 8 valid readings in daily life and are judged (338 were expected), median 35 readings, 92.1% with a readable pulse. It stopped on purpose before the first error.
- **Fingerprint of all estimates: `db4202abbdf26fd0b69548022b315d22de31a593810140fdca06a0ada34d2af9`;** of the teaching and judging readings on the schedule: `b10d774a4a4275c2a1e606b16c0d4a532cc44006ff5fc915f30ddf949f845212`. The locked run must give both again.
- The text for the update of the registration is written (`registration-update-1.txt`) and sent to the student. Question 2 runs as soon as the update is submitted.

## 2027-01-01, 01:30 IST: state for the night

- Boston part 1 of 4 runs since 00:46; the next check stands for 03:10, then part 2 follows. Seoul is being read since 00:49.
- Question 2 waits for the update of the registration (the student files it). Everything that needs question 2 (65, 67, 45, 48) waits as well.
- `paper/experiment-2-paper-8-pages.tex`: the paper in the two-column form of the IEEE, 5 pages without the results of questions 1 and 2, so about 3 pages are left for them. `70_paper_figures.py` has the figure for both groups side by side; `74_three_answers.py` applies Holm's correction to the three printed answers.
- The preprint of Hara and others (2026) has now been read in full: funded by the maker of the device, 53 patients, no comparison with a guess from age and body size, data not public. The paper says so.

## 2027-01-01, 03:12 IST: Boston part 1 of 4 and Seoul are read (counts only)

- **Boston, part 1** (`ra-tta-exp2-boston-locked-1` v1, 2 h 14 min, `results/locked_boston_data_1.txt`): 2,152 people asked for, **691 count** with 18,034 cuff readings (median 26 each); 90% of the readings have a usable pulse just before; 37 people have an arterial line at three or more readings. Left out: 1,418 without an hour of
  PPG together with a cuff, 43 with fewer than four readings. At this rate all four parts give about 2,700 people, more than the 2,000 that the plan expected.
- **Seoul** (`ra-tta-exp2-seoul-locked` v1, 1 h 26 min, `results/locked_seoul_data.txt`): 2,351 people, **2,337 count** with 119,039 cuff readings (median 42 each, one about every 2.5 minutes), 98% with a usable pulse just before. The judge waits for the three main answers.
- Boston part 2 was started at 03:12, after part 1 had ended (one part at a time, limit of physionet.org).

## 2027-01-01, 05:45 IST: Boston part 2 of 4 is read (counts only)

- `ra-tta-exp2-boston-locked-2` v1, 2 h 30 min, `results/locked_boston_data_2.txt`: 2,152 people asked for, **672 count** with 17,797 cuff readings (median 26 each), 90% with a usable pulse just before, 35 people with an arterial line at three or more readings. Parts 1 and 2 together: 1,363 people. Part 3 was started at 05:45.

## 2027-01-01, 08:17 IST: Boston part 3 of 4 is read (counts only)

- `ra-tta-exp2-boston-locked-3` v1, 1 h 29 min, `results/locked_boston_data_3.txt`: 2,152 people asked for, **702 count** with 18,704 cuff readings (median 27 each), 91% with a usable pulse just before, 29 people with an arterial line at three or more readings. Parts 1 to 3 together: 2,065 people. Part 4 was started at 08:17.

## 2027-01-01, 09:37 IST: the update of the registration is submitted, question 2 may run

- The student writes at 09:37 IST: "update submitted" (text: `registration-update-1.txt`), and that the guide said yes to opening the closed data on **31 December 2026**. Both conditions of the plan are met.
- **Question 2 runs now, once:** the registered script 61 with `72_take_out_lines_without_time.py` in front of it. It must give again the fingerprint of all estimates, `db4202ab...`, and of the teaching and judging readings, `b10d774a...`, which were written down at 01:18 IST, before any error existed.

## 2027-01-01, 09:40 IST: all Boston patients are read, questions 1 and 2 are running

- Boston part 4 (`ra-tta-exp2-boston-locked-4` v1, 1 h 21 min, `results/locked_boston_data_4.txt`): 2,151 people asked for, **617 count** with 16,351 cuff readings (median 27 each), 89% with a usable pulse just before, 31 people with an arterial line at three or more readings.
- **All four parts: 8,607 never-used people asked for, 2,682 count, 70,886 cuff readings, 132 people with an arterial line.** The first 50 of the drawn order who count teach, 2,632 are judged.
- **Question 2** runs since 09:38 (`ra-tta-exp2-question-2-locked` v3, text compared with the packed file). **Question 1** runs since 09:39 (`ra-tta-exp2-boston-judge-locked` v1). Each once.

## 2027-01-01, 09:51 IST: question 2 is answered: YES, at every level of the interval

`61_locked_24_hours.py` with `72_take_out_lines_without_time.py` in front of it, `ra-tta-exp2-question-2-locked` v3, 12 minutes, [results/locked_question_2.txt](results/locked_question_2.txt). Run once; it will not be run again.

- **Both fingerprints that were written down before any error existed came out again:** all estimates `db4202ab...`, teaching and judging readings `b10d774a...`.
- 348 locked people, **342 judged** (at least 8 valid readings in daily life), 11,158 judged readings, median 35 per person, about four own readings in 24 hours, 92.1% of the moments with a readable pulse.

| rule (systolic, one value per person) | result | asked for | |
|---|---|---|---|
| 1 against the best simple rule, own average and time of day | 10.31 against 11.13 mmHg: -0.82 (98.333% interval -1.08 to -0.56) | below 0 | yes |
| 2 against the last reading kept | 10.31 against 13.43 mmHg: -3.12 (-3.61 to -2.66) | at most -0.5 | yes |
| 3 people more than 2 mmHg worse than with the last reading kept | 4.4%, by chance alone 10.8% | at most 5 points above chance | yes |

- **Close to the development result** (9.96 against 11.03 and 13.51 mmHg, 5.0%). The gain over the best simple rule is a little smaller: 0.82 instead of 1.07 mmHg.
- Diastolic: 7.23 against 7.96 (best simple rule) and 9.81 mmHg (last kept).
- **What the pulse adds: 0.54 mmHg.** The same method without the pulse has 10.85 mmHg.
- Night (0 to 6 h): 11.52 against 12.86 and 20.08 mmHg. With one own reading at the start: 11.57 against 12.62 and 13.67.
- The 90% range holds 91.9% of the readings (half width 23 mmHg). A number would be shown at 67% of the moments; 0.5% of the shown numbers are followed by a reading below 90.
- Without any own reading (supporting, no rule): the error of the person's average in daily life is 10.29 against 10.80 mmHg for the simple guess (-0.51, -0.69 to -0.32). On the development people it was -0.17 (-0.37 to 0.03), in question 3 -0.17 at rest. So the pulse of a stranger says something, but little.
- Groups: the gain over the best simple rule is above 0 for women and men, both age groups, with and without known high blood pressure or medicine. Skin tone is known for 96 people; 20 of them have dark skin (+0.84, -0.11 to +2.01), too few for a statement.
- Supporting runs started at 09:52: the comparison methods (`ra-tta-exp2-rivals-locked`, 65, graphics card) and arm position and steps (`ra-tta-exp2-steps-locked`, 67), both as registered.

## 2027-01-01, 10:08 IST: question 1 is answered: YES, at every level. With this all three main answers are known

`64_judge_boston.py`, `ra-tta-exp2-boston-judge-locked` v1, 25 minutes, [results/locked_question_1.txt](results/locked_question_1.txt). Run once; it will not be run again.

- 2,682 never-used intensive care patients count; the first 50 of the drawn order teach, **2,632 are judged**: 66,861 judged readings, 9.7 own readings per person. Every estimate was stored before the first error (`9515f2c9...`).

| rule (systolic, one value per person) | result | asked for | |
|---|---|---|---|
| 1 against the best simple rule, mean of the last three | 10.20 against 11.19 mmHg: -0.99 (98.333% interval -1.08 to -0.90) | below 0 | yes |
| 2 against the last reading kept | 10.20 against 11.62 mmHg: -1.42 (-1.51 to -1.33) | at most -0.5 | yes |
| 3 people more than 2 mmHg worse than with the last reading kept | 1.7%, by chance alone 5.6% | at most 5 points above chance | yes |

- **With Holm's correction over the three questions: question 1 YES, question 2 YES, question 3 YES** ([results/three_answers.txt](results/three_answers.txt), `74_three_answers.py`). Question 3 is a yes without practical value (0.17 mmHg).
- **What the pulse adds in intensive care: 0.24 mmHg** (0.21 to 0.27), half of what it adds on the forearm. Without an own reading the pulse helps nothing here: the error of the person's average SBP is even higher than with the average of the place (+0.20, +0.12 to +0.28); DBP -0.68.
- **The 50 volunteers of the place matter most:** with the numbers of the surgery patients instead, the error is 10.86 mmHg and 15.7% of the people get worse. With 10 volunteers 10.51, with 25 10.25.
- **The averages hide the harm:** the linear mixed model has 11.04 mmHg, and 17.5% of the people get worse; the own average pulled to the start level 11.30 and 19.4%. One expert instead of 120 has the same average error (10.19), but 3.2% instead of 1.7% get worse.
- The personal weights bring 0.03 mmHg, the 12 keep experts cost 0.03. Both are as good as nothing.
- The 90% range holds 92.0% of the readings (half width 24 mmHg). With one own reading it is 35 mmHg wide to each side, so the device shows no number at all then; on the schedule it shows one at 35% of the moments. **It is no alarm:** 20% of the real falls below 90 came while a number was shown.
- The arterial line as a second judge (128 people, the same stored estimates): method 16.91 mmHg, last reading kept 17.78, the cuff reading of the same moment 15.19.
- Arm position and steps of the locked people of question 2 are read (`ra-tta-exp2-steps-locked` v1, 12 min, [results/locked_steps.txt](results/locked_steps.txt)): there for 94% of the readings of daily life.
- After the three answers the judge of the surgery group was started (`ra-tta-exp2-seoul-judge-locked` v1, 10:09 IST), as registered.

## 2027-01-01, 10:35 IST: when things change, on the locked people of question 2 (for information only)

`48_when_things_change.py` with `EXP2_GIVEN=1`, `ra-tta-exp2-change-locked` v1, 7 minutes, [results/locked_when_things_change.txt](results/locked_when_things_change.txt); networks from `65` (`ra-tta-exp2-rivals-locked` v1, 30 minutes on the graphics card, [results/locked_rivals.txt](results/locked_rivals.txt)).

- **In none of the 16 situations is the error more than 0.5 mmHg above the best simple rule.** Highest: +0.26 mmHg standing with the arm down (-0.11 to +0.63). Best: 12 to 18 hours after the only own reading (-1.80, -2.40 to -1.21), at night (-1.32) and in the early morning (-1.27). The same picture as on the development people.
- **The personal weights help nowhere.** With fixed weights the error is the same or up to 0.2 mmHg lower. What adapts is the calculation with the own readings, not the weights of the experts. This goes into the paper in plain words.
- **Right after exercise the 90% range is wrong:** it holds 72% of the readings after slow cycling and 42% after fast cycling (pressure had risen by 15 and 29 mmHg), and 90 and 95% after 3 and 6 minutes of rest. In all other situations 88 to 97%.
- New in `70_paper_figures.py`: `draw_changes_narrow`, the same figure in the width of one column.

## 2027-01-01, 10:45 IST: the other methods on the locked people of question 2 (for information only)

`45_comparison_again.py` with `EXP2_GIVEN=1`, `ra-tta-exp2-comparison-locked` v1, 14 minutes, [results/locked_comparison.txt](results/locked_comparison.txt). 342 people, the same network and the same own readings for every method. The method has 10.31 mmHg here as in the one locked run.

- **On the worn sensor the other learning methods are nearly as accurate as ours. The gap of the development (0.15 to 0.39 mmHg, every interval above 0) is not confirmed.** Linear mixed model +0.10 mmHg (-0.02 to +0.21), whole network trained on the own readings +0.09 (-0.03 to +0.20), boosting +0.12 (-0.01 to +0.24), last layer fine-tuned +0.19 (+0.07 to +0.31). With one own reading the mixed model is even a little better (-0.12, -0.20 to -0.05), and without any (-0.19, -0.28 to -0.10).
- **Fewer people get worse with our method, but the gap is smaller too:** 4.4% against 5.6 to 7.6% (on the development people 5.0 against 8.1 to 8.6%). In intensive care the same mixed model fails: +0.84 mmHg, and 17.5% instead of 1.7% of the patients get worse.
- **The pulse is worth 0.52 mmHg** (0.43 to 0.62) against no signal. **Against a movement sensor its lead is not certain:** with arm position, movement and steps in place of the pulse the error is 0.09 mmHg higher on the schedule (-0.00 to +0.18), 0.20 higher with one own reading (+0.08 to +0.33) and 0.59 higher without any (+0.43 to +0.75).
- **Without personal weights the method is a little better** (-0.09, -0.17 to -0.02), with one expert instead of 120 as good (-0.08, -0.19 to +0.02), but then 5.0 and 5.8% of the people get worse.
- The update without true readings again brings nothing (+0.06, +0.02 to +0.10).
- Without an own reading, error of the person's average: in daily life -0.48 mmHg against the simple guess (-0.66 to -0.31), at rest -0.09 (-0.16 to -0.02).
- **What this means for the paper:** the three registered answers stand, because they compare with simple rules. The paper must not say that our method is better than every other learning method on the worn sensor. It says that they are close, that the mixed model fails in intensive care, and that the personal weights bring nothing. Nothing in the method is changed after the fact.

## 2027-01-01, 10:58 IST: who was tested (description only, asked for after the answers were known)

- The paper needs a short description of the locked people (TRIPOD+AI asks for it). `76_who_was_tested.py` reads the stored files of the locked runs and prints totals: number of readings, usual pressure, spread inside a person, own readings, and for Aurora-BP age, sex, body size, known high blood pressure and medicine. **It calculates no error and compares nothing**, so it cannot change an answer.
- `75_check_paper_numbers.py` is new: it checks every number of the result sections of the paper against the printed log of its run (57 sentences and table rows so far, all agree).

## 2027-01-01, 11:00 IST: who was tested, and the results in the paper

- `76_who_was_tested.py` (`ra-tta-exp2-who-was-tested` v1, [results/who_was_tested.txt](results/who_was_tested.txt)): question 1: 2,632 patients, usual pressure 119/63 mmHg, 9.7 own readings; question 2: 342 people, 46 years (SD 9), 49% women, 46% with known high blood pressure, usual pressure 127/78 mmHg, 4.4 own readings; question 3: 617 people, 45 years (SD 13), 49% women, 127/77 mmHg; surgery: 2,287 patients, 116/66 mmHg, readings 2 minutes apart.
- **The paper holds all three answers, the supporting results and the deviation.** IEEE form, 8 pages with the references. It replaces the draft of 13 pages, which had no locked results (it stays in the history of git). Open: the surgery group, and the places of the authors.
- One more total is in the paper because reviewers will ask for it: 62% (intensive care) and 60% (worn sensor) of the estimates are within 10 mmHg of the cuff. The common standard for new cuff devices asks for 85% (AAMI/ESH/ISO, read in full, doi 10.1097/HJH.0000000000001634). The last reading kept has 60 and 51%.

## 2027-01-01, 11:45 IST: surgery in Seoul, the last locked group (supporting, no rule)

`64_judge_boston.py` with `EXP2_PLACE=Seoul`, `ra-tta-exp2-seoul-judge-locked` v1, 81 minutes, [results/locked_seoul.txt](results/locked_seoul.txt). Opened once. 2,337 people count, 50 teach, **2,287 are judged** with 114,170 readings and 8.3 own readings each. Every estimate was stored before the first error was calculated (`1d56cb97...`).

- **Here the method is far ahead of the simple rules:** 12.24 mmHg against 16.69 with the last reading kept (-4.45, -4.66 to -4.24) and 18.12 with the mean of the last three (-5.88, -6.14 to -5.64; 98.333% intervals). 2.4% of the people get more than 2 mmHg worse than with the last reading kept, by chance alone 12.2%. DBP 7.31 against 9.25 and 9.48.
- **The pulse is worth 2.49 mmHg here** (2.39 to 2.59), ten times as much as in intensive care, and it helps even without an own reading (15.42 against 17.68 mmHg with the average of the place). **This is the home ground of the network:** it was trained on other patients of the same hospital. It is no proof for a new place.
- **The linear mixed model:** 12.90 mmHg (+0.66), and 12.7% of the people get worse. The own average pulled to the start level: 16.35 and 31.3%.
- **Bad result: one reading at the start misleads the method.** With one own reading the error is 17.41 mmHg, with none 15.42. The first readings lie 25 mmHg above the later ones on average. From the second reading on it gets better, but even with three at the start (15.04) it is hardly better than with none.
- The personal weights bring 0.40 mmHg here, the only place where they bring anything. One expert is a little more accurate (-0.23), but 4.1% instead of 2.4% get worse.
- The 90% range holds 93.4% of the readings (half width 30 mmHg). Because it is so wide, the device would show a number at only 14% of the moments.
- No arterial line in this group (that is how it was chosen).

**Every registered test has now been run once. No locked group is left.**

**One number in the paper made clear:** the worth of the pulse on the worn sensor stood there as 0.54 and as 0.52 mmHg. Both are right, they mean two things: 0.54 when the pulse is only switched off in the finished model (10.85 against 10.31), 0.52 (0.43 to 0.62) when the model is built without a pulse. The second is the fair comparison and the same one as in both hospitals (0.24 and 2.49). The paper now uses it everywhere. `75_check_paper_numbers.py` checks 76 sentences and table rows, all agree.

## 2027-01-01, 14:50 IST: everything is checked once more; plan of an extra comparison in intensive care (EXPLORATORY, not registered)

The student asked for a check of the whole experiment, with a review written by ChatGPT as a starting point, and for the extra comparison at the end. Nothing in the method changes, and no stored estimate is made again.

**Why the extra comparison.** On the worn sensor the model was compared with four other learning methods, in intensive care only with the linear mixed model. Fig. 2b says "not tested" for the other three. Only the values of the
network were saved for the Boston patients, not the pulse windows. Two of the three methods need the windows, so the same recordings are read again (`77_boston_windows.py`). The script asks only for people who already count, and
every time, cuff reading and network value must be the stored one.

**Rules, written down before anything of it has run:**

1. *People and readings:* the 2,632 judged patients of main question 1, the same teaching and judging readings (fingerprint `00b917ed...`), and the stored estimates of the model (`9515f2c9...`). The model does not run again.
2. *Methods, as on the worn sensor (`45_comparison_again.py`, `exp2net.py`), SBP:* (a) gradient boosting that learns the error of the best simple rule and knows the last three own readings and their ages, the averages, the number of
   readings and the network's value now and at the own readings; (b) the last layer of the network fine-tuned on the own readings; (c) the whole network trained on the own readings; (d) the linear mixed model again.
   All four start from the same frozen networks, whose output is scaled to the place (one slope for changes inside people).
3. *Who teaches them:* the 399 development patients of step J together with the 50 volunteers, 449 people. This is more than the model got (50). All settings are chosen on these people by the SBP error on the schedule, with the grids of the
   worn sensor. As a second table each method is taught by the 50 volunteers alone, the same people as the model.
4. *What is calculated:* mean SBP error, one value per person, minus that of the model, with a 95% interval from 10,000 redraws of people; and the share of people who get more than 2 mmHg worse than with the last reading kept.
5. *What may be written:* everything goes into the paper, whatever comes out, marked as exploratory. "More accurate than every other method tested in intensive care" only if all intervals lie above 0. If a method has a lower error, with an
   interval below 0, the paper says that this method was more accurate. The registered answers do not change in any case.

## 2027-01-01, 15:10 IST: all locked results calculated a second time with separate code

`78_check_results.py` (`ra-tta-exp2-check-results` v1, 12 minutes, [results/check_results.txt](results/check_results.txt)). The script shares nothing with the scripts of the locked runs; the model in it was written from the formulas of the paper.

- **No error was found.** All 69,493 moments of question 1, all 11,500 of question 2 and 13,219 of the surgery group (250 random people) give the stored estimate and the stored range again, largest difference 0.000003 mmHg. So the formulas in
  the paper describe exactly what the code does. For question 2 the network's values were made again from the pulse windows, and the 16,035 valid readings of the locked people were read again from the table of the dataset.
- Every printed number of the three answers and of the surgery group comes out again (schedule, errors, simple rules, intervals, people who get worse). An interval by the formula of the normal curve is the same to 0.01 mmHg.
- **How many people would get worse by chance alone?** The review (ChatGPT) says: swapping single readings breaks the link between neighbouring readings. That is true (correlation of neighbouring differences 0.19 in intensive care, 0.39 on
  the worn sensor, 0.49 in surgery). But it makes the registered yardstick too *strict*, not too easy. More than 2 mmHg worse than with the last reading kept:

  | | found (95% interval) | single readings swapped (registered) | blocks between two own readings swapped | whole people swapped |
  |---|---|---|---|---|
  | Question 1, intensive care | 1.7% (1.2 to 2.2) | 5.6% | 10.4% | 15.8% |
  | Question 2, worn sensor | 4.4% (2.7 to 7.1) | 10.8% | 27.1% | 31.9% |
  | Surgery | 2.4% (1.8 to 3.1) | 12.1% | 26.4% | 37.0% |

  The answer "fewer than by chance" holds with each of the three, and at limits of 1, 3 and 5 mmHg too. The registered number stays the main one; the other two go into the paper as an addition after the answers.
- **New, and less flattering:** measured against the *best simple rule*, 2.6% (question 1) and 5.6% (question 2) get more than 2 mmHg worse. In question 2 this is more than swapped single readings give (2.7%), but fewer than swapped
  blocks give (10.1%). On the other side 21.7% and 23.1% get more than 2 mmHg better. The model has the lower error in 71% and 69% of the people, and against the last reading kept in 82% and 84%. This goes into the paper.

## 2027-01-01, 15:20 IST: plan of a second exploratory check: which 50 volunteers taught the place? (not registered)

(The first lines of the script call this entry 15:30. It was committed before the run started at 15:24.)

**Why.** In all three questions 50 people teach the place, and they are one random draw. The registered intervals come from redrawing the *judged* people, so they do not say how much the answers would have moved with other
volunteers. For question 3 this matters, because the gain is small (0.17 mmHg) and the three training runs alone gave 11.57, 11.09 and 11.46 against 11.52 of the simple guess. A reviewer will ask.

**Rules, written down before anything of it has run** (`81_other_volunteers.py`; rows "registered volunteers" must give the known numbers again, otherwise the script is wrong):

1. Twenty other random groups of 50 volunteers, one after the other (numpy, seeds 20270101 to 20270120). Question 1: drawn from the 2,632 judged patients; the first 50 take their places among the judged. Question 3: the same with the 617
   judged people. Question 2: 50 of the 197 development people with a stream; the start level comes from all 197, as before; the same 342 locked people are judged. The networks, the method and the code stay as they are.
2. Printed for every question: the lowest, middle and highest value of the error, of the gain over the opponents, and of the share of people who get worse; and in how many of the 20 draws the rule of the question holds at 98.333%.
   For question 3 also each training run alone.
3. Everything goes into the paper or its supplement, whatever comes out. The registered answers stay the answers. If the rule of a question fails in more than one of the 20 draws, the paper says in its main text and its discussion that the
   answer depends on the volunteers.

## 2027-01-01, 16:35 IST: other volunteers. Questions 1 and 2 hold in all twenty draws, question 3 does not

`81_other_volunteers.py` (`ra-tta-exp2-other-volunteers` v1, 68 minutes, [results/other_volunteers.txt](results/other_volunteers.txt)). The rows "registered" give the known numbers of all three questions again.

| Twenty other groups of 50 volunteers, SBP | Registered | Other groups: lowest, middle, highest | The whole rule holds at 98.333% |
|---|---|---|---|
| Question 1, gain over the best simple rule | 0.99 mmHg | 0.85, 0.95, 1.04 | in 20 of 20 |
| Question 1, people more than 2 mmHg worse than with the last reading kept | 1.7% | 1.6, 2.7, 4.8% (by chance alone 5.4 to 8.3%) | |
| Question 2, gain over the best simple rule | 0.82 mmHg | 0.75, 0.83, 0.89 | in 20 of 20 |
| Question 2, people more than 2 mmHg worse | 4.4% | 2.6, 4.4, 5.0% | |
| **Question 3, gain over the simple guess** | 0.17 mmHg | **-0.42, 0.15, 0.36** | **in 9 of 20** |

- **Questions 1 and 2 do not depend on the volunteers.** With own readings, fifty people are enough.
- **Question 3 does.** In 16 of 20 groups the model is better than the simple guess, in 4 it is not, and once it is 0.42 mmHg worse. In no group is the gain 0.5 mmHg. So the registered yes stays as the registered answer, but it is not a stable finding.
  By the rule written down before, the paper says this in its main text, its discussion and its abstract, and Table III carries a note. The sentence "with so many people this is no chance finding" is taken out.
- The share of people harmed in question 1 was 1.7% with the registered volunteers; the middle of the others is 2.7%. The registered group was a good draw in this respect. It stays below chance in every draw. This goes into the paper as well.

**The pulse windows of the 399 development patients** are read again (`ra-tta-exp2-boston-windows-used` v1, 79 minutes, [results/boston_windows_used.txt](results/boston_windows_used.txt)): all 399 found, 8,440 readings, 22,834 windows, times and pressures
identical, network values the same to 0.00003 mmHg. THE CHECK PASSES. So the same script now reads the windows of the 2,682 locked patients, part 1 of 2 since 16:33 (`ra-tta-exp2-boston-windows-locked-1`).

## 2027-01-01, 16:45 IST: plan of a last exploratory check on question 3: how many volunteers does the case without a cuff need? (not registered)

**Why.** With other groups of 50 volunteers the answer to question 3 comes and goes. Either the pulse of a stranger says nothing reliable about the usual pressure, or 50 people are too few to learn what it says. A reader has to know which of the two it is.
The paper also names a supporting gain of 0.51 mmHg in daily life before any own reading; whether that one is stable is not known either.

**Rules, written down before anything of it has run** (`84_how_many_volunteers.py`):

1. *At rest, two visits:* 50, 100, 200 and 300 of the 667 people teach, twenty random groups for each size (the groups of 50 are those of `81`); all others are judged. Error of the person's average SBP, model against the simple guess, both taught by the same
   volunteers. Everything else as in question 3.
2. *In daily life, before any own reading:* the 342 locked people of question 2; the twenty other groups of 50 development people of `81`, and all 197 together. The simple guess comes from all 197 and does not change.
3. *What may be written:* "fifty volunteers are too few, 200 are enough" only if with 200 volunteers and with 300 the interval of 98.333% lies below 0 in at least 18 of 20 groups. Otherwise the paper says that the gain is not stable with more volunteers either.
   The gain in daily life is called stable only if its interval lies below 0 in at least 18 of 20 groups. No further check on question 3 follows.

## 2027-01-01, 18:57 IST: more volunteers do not make question 3 stable; the gain in daily life is stable

`84_how_many_volunteers.py` (`ra-tta-exp2-how-many-volunteers` v1, 82 minutes, [results/how_many_volunteers.txt](results/how_many_volunteers.txt)). The registered rows give the known numbers again (11.35 against 11.52, and 10.29 against 10.80).

| No own reading, error of the person's average SBP | People judged | Gain over the simple guess in 20 groups: lowest, middle, highest | Above 0 | 98.333% interval on the right side of 0 |
|---|---|---|---|---|
| At rest, 50 volunteers | 617 | -0.42, 0.15, 0.36 mmHg | 16 of 20 | 9 of 20 |
| At rest, 100 volunteers | 567 | 0.04, 0.18, 0.29 mmHg | 20 of 20 | 14 of 20 |
| At rest, 200 volunteers | 467 | 0.08, 0.20, 0.27 mmHg | 20 of 20 | 8 of 20 |
| At rest, 300 volunteers | 367 | 0.01, 0.19, 0.29 mmHg | 20 of 20 | 6 of 20 |
| Daily life, 50 development people | 342 | 0.11, 0.49, 0.74 mmHg | 20 of 20 | 19 of 20 |
| Daily life, all 197 development people | 342 | 0.56 mmHg (0.30 to 0.81) | | |

- **At rest: by the rule written down before, "200 are enough" may not be written** (8 and 6 of 20 groups, at least 18 were asked for). The paper says that the gain is not stable with more volunteers either.
  What else can be seen, and is said beside it: from 100 volunteers on the gain is above 0 in every group, but it does not grow. It stays near 0.2 mmHg. With more teachers fewer people are left to be judged, so the intervals get wider; that is one reason why fewer
  of them miss the zero. Both together mean: the pulse of a stranger says a little about the usual pressure, and this little is too small to be of use. Too few teachers are not the cause.
- **In daily life: stable by the rule** (19 of 20 groups, at least 18 were asked for). The pulse lowers the error of the average SBP before any own reading by about half a mmHg with any group of volunteers.
- No further check on question 3 follows, as written down before.

## 2027-01-01, 18:59 IST: age and sex of the surgery patients can be told after all (description only)

Table II of the paper leaves age, sex, body mass index and known high blood pressure open for both hospital groups, because only the waveform files were used. The reporting rules (TRIPOD+AI) ask for them. For VitalDB they stand in its open clinical table, of which
experiment 1 keeps a copy. `85_surgery_patients.py` reads them for the 2,287 judged patients and for the patients of experiment 1. No error is calculated and nothing is compared. For MIMIC-III they stand only in the restricted clinical tables, which this project does not use; this stays a limitation.

## 2027-01-01, 19:05 IST: pulse windows of the locked patients, part 1; surgery patients described; figure 1 corrected

- `77_boston_windows.py`, part 1 of 2 (`ra-tta-exp2-boston-windows-locked-1` v1, 2.5 hours, [results/boston_windows_locked_1.txt](results/boston_windows_locked_1.txt)): all 1,341 patients found again with 35,277 readings and 89,811 windows; every time, pressure and network value is
  exactly the stored one. THE CHECK PASSES. Part 2 runs since 19:05.
- `85_surgery_patients.py` (`ra-tta-exp2-surgery-patients` v1, [results/surgery_patients.txt](results/surgery_patients.txt)): the 2,287 judged surgery patients were on average 56 years old (SD 14), 58% women, body mass index 23.6 (3.6), 27% with known high blood pressure. The 1,293
  patients who trained the network or decided when to stop: 59 years (15), 42% women, 22.9 (3.4), 36%. Table II of the paper and the checklist in the supplement now say this.
- **An error in Figure 1 of the paper is corrected.** A dashed arrow said that the 50 volunteers teach the rule "number shown". They do not; the limits 90 and 25 mmHg are fixed. They teach the width of the range, and in hospital and for question 3 the start level. The arrows now say so. The text was right.
- The result figures are vector files now, in a font that the journal names for figures (Arial-like), and a little lower. No number in them has changed.

## 2027-01-01, 21:13 IST: trial of the networks for the extra comparison. The first one stood still, the second one went through

- `79_boston_networks.py` was tried on 170 patients (60 development patients, 50 volunteers, 60 judged ones; no result about the judged ones is printed) before the real run.
- **The first trial (`ra-tta-exp2-boston-networks-test`, started 19:08) never got anywhere.** Reason, found on artificial data: torch starts threads of its own when it copies a large table. If the program then divides itself into two processes, one for each graphics
  card, both wait for these threads for ever. The notebook cannot be stopped from here and ends by itself after 12 hours; it costs graphics time, but no result. Repaired: nothing is copied with torch before the two processes are made.
- In the same step: both cards now share every part of the work (before, one card had the 449 teachers and the other the 50), and the work can be divided over several notebooks if it takes too long. On artificial patients the new script gives the same file as the old one with one process,
  and the same numbers to 0.04 mmHg with two or with a divided run (rounding in another order). A second form of the network (one grouped convolution) was tried for speed: the same numbers, but 10% slower on the card, so it was not taken.
- The second trial (`ra-tta-exp2-boston-networks-try` v1, 8.5 minutes, [results/boston_networks_trial.txt](results/boston_networks_trial.txt)) went through. The features give the stored value of the network again to 0.016 mmHg. The real run will take about 1.5 hours.

## 2027-01-01, 21:48 IST: all pulse windows are read again; the networks for the extra comparison run

`77_boston_windows.py`, part 2 of 2 (`ra-tta-exp2-boston-windows-locked-2` v1, 2.7 hours, [results/boston_windows_locked_2.txt](results/boston_windows_locked_2.txt)): the other 1,341 patients found again with 35,609 readings and 91,049 windows, every number exactly the stored one. THE CHECK PASSES.
So all 2,682 patients of main question 1 have their windows again. `79_boston_networks.py` (`ra-tta-exp2-boston-networks` v1, commit 0d2a959) runs since 21:48 on two graphics cards, about 1.5 hours. Then `80_boston_rivals.py` judges.

## 2027-01-01, 23:29 IST: in intensive care every other learning method is less accurate than the model and harms more patients (EXPLORATORY)

`79_boston_networks.py` (`ra-tta-exp2-boston-networks` v1, two graphics cards, 78 minutes, [results/boston_networks.txt](results/boston_networks.txt)) and `80_boston_rivals.py` (`ra-tta-exp2-boston-rivals` v1, 78 seconds,
[results/boston_rivals.txt](results/boston_rivals.txt)). The checks hold: same people and readings (fingerprint `00b917ed...`), stored estimates of the model (`9515f2c9...`) give 10.20 mmHg and 1.7% again, 203,694 windows are all there, and the features give the stored value of the network
again to 0.022 mmHg.

| SBP, 2,632 patients of question 1 | Taught by 449 patients: minus the model (95%) | harmed | Taught by the 50 volunteers alone: minus the model (95%) | harmed |
|---|---|---|---|---|
| **The model (taught by 50)** | 10.20 mmHg | **1.7%** | 10.20 mmHg | **1.7%** |
| Gradient boosting that knows the age of the readings | +0.33 (0.26 to 0.40) | 9.2% | +0.68 (0.61 to 0.75) | 12.0% |
| Last layer fine-tuned on the own readings | +0.48 (0.40 to 0.55) | 14.5% | +0.57 (0.50 to 0.65) | 14.2% |
| Whole network trained on the own readings | +0.52 (0.45 to 0.60) | 14.7% | +0.75 (0.67 to 0.83) | 17.0% |
| Linear mixed model | +0.77 (0.69 to 0.84) | 16.8% | +0.84 (0.76 to 0.92) | 17.3% |
| Own average pulled to the start level | +1.04 (0.95 to 1.12) | 18.8% | +1.10 (1.02 to 1.18) | 19.4% |

"Harmed" = more than 2 mmHg worse than with the last reading kept.

- **By the rule written down at 14:50, all intervals lie above 0, so the paper may say: more accurate than every other method tested in intensive care.** It says so as an exploratory result.
- Boosting came closest. It is the only one of them that knows how old a reading is. All of them take the average of the own readings as their starting point, and in intensive care the pressure drifts.
- Were the grids wide enough? They were those of the worn sensor, fixed before. The best amount of training for the whole network lies inside its grid (449 patients: 11.07 mmHg with 20 steps of the smallest learning rate, 11.24 with 5, 11.29 with 20 steps of the next one). Boosting chose the
  largest number of trees and the fine-tuned methods the smallest number of readings added, so a wider search could gain a little there. The supplement says so. The mixed model here (+0.84, 17.3%) is the one of the registered run (+0.84, 17.5%) with a slightly other choice of its two numbers.
- On the worn sensor nothing changes: there the same methods are within 0.2 mmHg of the model.

## 2027-01-01, 23:39 IST: plan of three small checks that a reader will ask for (not registered)

The paper was read once more as a reviewer reads it. Three things were missing.

- **A. Offset calibration in hospital.** The usual way to calibrate a cuffless device is: last cuff reading plus what the signal has moved since then. On the worn sensor it was one of the registered supporting comparisons (12.07 mmHg, 1.76 worse than the model, 10.2% harmed; so far only in the
  Supplement). In intensive care and in surgery it was never calculated. It needs no training: the stored values of the network and the stored readings are enough.
- **B. Changes inside a person.** Average errors do not say whether the estimate goes up and down with the cuff. So: correlation of estimate and reading over the judged moments of a person (at least ten), averaged over people; model, best simple rule, last reading kept.
- **C. Size and speed.** The paper is about a worn device but does not say how large the model is and how long an estimate takes on one core.

Rules, written down before the run: (1) nothing in the model and in the three answers changes; (2) all numbers are reported, whatever they are: A in the text beside the other methods, B and C at least in the Supplement; (3) "more accurate than every other learning method we tested in intensive care" is
written only if offset calibration also lies above the model with its whole interval; (4) a correlation that is not higher than that of the best simple rule is said as plainly as one that is. A and B are marked exploratory.

## 2027-01-01, 23:55 IST: offset calibration is worse than the model everywhere, and in intensive care worse than no pulse at all (EXPLORATORY in hospital)

`86_offset_and_changes.py` (`ra-tta-exp2-offset-and-changes` v1, [results/offset_and_changes.txt](results/offset_and_changes.txt)) and `87_size_and_speed.py` (`ra-tta-exp2-size-and-speed` v1, [results/size_and_speed.txt](results/size_and_speed.txt)). In the first run parts A and B were complete and
part C stopped, because the notebook with the trained networks was not attached; C got its own script. The printed numbers of the three locked runs were found again before the comparison.

- **A. Offset calibration** (last own reading plus the change of the network's value since then), SBP:

  | | Model | Last reading kept | Offset calibration: minus the model (95%) | minus the last reading kept | harmed |
  |---|---|---|---|---|---|
  | Intensive care, 2,632 | 10.20 | 11.62 | 12.46: +2.26 (2.16 to 2.36) | +0.84 (0.73 to 0.95) | 27.6% |
  | Worn sensor, 342 (registered run) | 10.31 | 13.43 | 12.07: +1.76 (1.47 to 2.05) | | 10.2% |
  | Surgery, 2,287 | 12.24 | 16.69 | 13.94: +1.70 (1.59 to 1.81) | -2.75 (-2.89 to -2.62) | 4.1% |

  By rule 3 the sentence "more accurate than every other method tested in intensive care" stays. New for the paper: in intensive care this common calibration is worse than keeping the last reading. It is in the abstract, the results, Fig. 2, the discussion and the conclusion.
- **B. Changes inside a person** (average correlation of estimate and reading, SBP): intensive care 0.28 (last reading kept 0.26, mean of the last three 0.16, offset calibration 0.29); worn sensor 0.48 (average and time of day 0.40, last reading kept 0.06); surgery 0.51 (0.24, 0.08, 0.45). DBP:
  0.16 (last reading kept 0.17, offset 0.20), 0.53 (0.44), 0.44 (0.22, 0.43). **Less flattering and said plainly:** in intensive care the estimate follows a person's changes only loosely, hardly better than the last reading kept in SBP and slightly worse in DBP, and offset calibration follows them slightly better
  (but with larger errors). The gain in intensive care comes from weighing readings well, not from seeing changes.
- **C. Size and speed:** 668,802 weights in one network, 2.0 million in the three (8 MB); one estimate takes about 0.2 s on one core of a server processor. Not measured on a worn device.

The paper also got more exact words: "learning methods with the same network" where the average pulled to the start level is not meant (it was 0.71 mmHg behind in the development, not 0.15 to 0.39), "a mixture of 120 experts, mostly Gaussian processes" (12 of them only keep the last reading), a shorter Table I, two
references less (adaptive mixtures, LightGBM: the method is a Bayesian average, the boosting is that of scikit-learn). 108 sentences and table rows are checked against the logs by `75_check_paper_numbers.py`.

## Notes on data care

- The log of `ra-tta-exp2-count` v1 (private) shows the first cuff values of three VitalDB patients **already used**, printed to learn the file
  format. VitalDB is open data, but this is against rule 3 of the README. Later scripts print no values of single people.
- No blood pressure of any never-used person has been printed, saved or looked at. Steps E to L use only patients of experiment 1.
