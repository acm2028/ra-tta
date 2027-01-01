# Experiment 2: how long can a wearable trust its last cuff reading?

It began as "when should the device ask for a new cuff reading?". A first look on patients already used showed that the moment hardly matters,
and that the trust in each reading matters a lot (see [log.md](log.md)). **Status (1 January 2027): the rules were registered on 31 December 2026 (osf.io/8yprc, under embargo), each locked group was opened once, and
all three main questions are answered with yes.** The supporting test in surgery is done as well, so no locked group is left. The results are in the paper ([paper/](paper/)).

## The locked tests (1 January 2027)

Systolic, mmHg, one value per person; intervals of 98.333%, the strictest level of Holm's correction over the three questions ([results/three_answers.txt](results/three_answers.txt)).

| Main question, tested once | People judged | Model | Compared with | Difference | Answer |
|---|---|---|---|---|---|
| 1 In hospital, with cuff readings (Boston) | 2,632 | **10.20** | mean of the last three readings, 11.19 | -0.99 (-1.08 to -0.90) | **yes** |
| | | | last reading kept, 11.62 | -1.42 (-1.51 to -1.33) | |
| | | 1.7% worse by more than 2 mmHg | by chance alone 5.6% | | |
| 2 Worn in daily life, with cuff readings (Aurora-BP) | 342 | **10.31** | own average and time of day, 11.13 | -0.82 (-1.08 to -0.56) | **yes** |
| | | | last reading kept, 13.43 | -3.12 (-3.61 to -2.66) | |
| | | 4.4% worse by more than 2 mmHg | by chance alone 10.8% | | |
| 3 Worn, without any own cuff reading (Aurora-BP, error of the person's average) | 617 | **11.35** | guess from five answers and the clock, 11.52 | -0.17 (-0.31 to -0.04) | **yes,** but too small to be useful, and not stable with other volunteers (exploratory) |
| Supporting, no rule: surgery, where pressure moves fast (Seoul) | 2,287 | **12.24** | last reading kept, 16.69 | -4.45 (-4.66 to -4.24) | far ahead, but this is the hospital where the network was trained |
| | | 2.4% worse by more than 2 mmHg | by chance alone 12.2% | | |

**Deviation from the registration:** the first locked run of question 2 stopped for a technical reason before any estimate; lines without a time stamp are now taken out first ([CHANGES.md](CHANGES.md), row "Deviation from the registration", and [registration-update-1.txt](registration-update-1.txt)).

**Added after the answers (exploratory, rules in the diary before each run; no answer changes).** In intensive care, on the same 2,632 patients, every other learning method is 0.33 to 0.84 mmHg behind the model and harms 9 to 17.5% of the
patients instead of 1.7% ([results/boston_rivals.txt](results/boston_rivals.txt)). Offset calibration, the common way to calibrate, is behind the model in all three groups, and in intensive care it is worse than the last reading kept (12.46 against 11.62 mmHg;
[results/offset_and_changes.txt](results/offset_and_changes.txt)). All locked results were calculated a second time with separate code, without a difference ([results/check_results.txt](results/check_results.txt)).

## Development on the worn sensor (30 December 2026, 194 development people, used to choose the method)

194 people, 24 hours, about four own cuff readings each; error of the systolic value in mmHg, one value per person ([results](results/), [log.md](log.md)).

| Method | Error | People more than 2 mmHg worse than with the last reading kept |
|---|---|---|
| last reading kept | 13.5 | |
| own average and time of day (best simple rule) | 11.0 | 7.1% |
| boosting | 10.4 | 8.1% |
| linear mixed model with the signal | 10.1 | 8.2% |
| last layer fine-tuned on own readings | 10.1 | 8.6% |
| whole network taught by the own readings | 10.1 | 8.5% |
| **our method** | **10.0** | **5.0%** |

All methods get the same signal, a network that was trained on with the cuff readings of other people. The gap to the learning methods is small (0.15 to 0.39 mmHg, every interval above zero); the bigger difference is that fewer people get worse. The pulse signal is worth
0.47 mmHg (0.36 to 0.59), more than a step counter. Without any own cuff reading the method knows the usual systolic pressure of a person no better than a guess from age, sex, body size, known high blood pressure, medicine and the time of day. The 90% range holds 91 to 93% of
the readings in every group.

Everything of experiment 2 lives in this folder and on the branch `experiment-2`. Nothing of experiment 1 is changed: not its scripts, not
`configs/fasttrack.yaml`, not `docs/final_test_rules.md`, and none of its Kaggle notebooks is run again.

| What | Where |
|---|---|
| **The plan** (questions, method, people, statistics, stop rules) | [PLAN.md](PLAN.md) |
| **Changes of the plan** since the approval, with reasons | [CHANGES.md](CHANGES.md) |
| **The text of the public registration,** with fingerprints | [REGISTRATION.md](REGISTRATION.md) |
| The same answers as plain text, one block for each field of the form; the update of 1 January 2027 | [registration-answers.txt](registration-answers.txt), [registration-update-1.txt](registration-update-1.txt) |
| The paper and its supplement. The two result figures: `scripts/70_paper_figures.py`; the supplement: `scripts/83_supplement.py` | [paper/](paper/) |
| Diary with dates, decisions and results | [log.md](log.md) |
| The method as code: schedule, start level, experts, range, simple rules, statistics | [scripts/lib/exp2method.py](scripts/lib/exp2method.py) |
| Scripts | `scripts/`, numbered in the order in which they were written |
| Counts and printed tables, totals only | `results/` |
| Artificial data to test the scripts without patients | `tests/` |

## What is reused from experiment 1

| Reused | From | How |
|---|---|---|
| Surgery models, three training runs (`vitaldb_reg_mixup_seed0-2.pt`) | `ra-tta-phase-9`, version 5 | read only, never trained again |
| Streams of 40 development and 240 test A patients | `ra-tta-phase-4a`, `ra-tta-phase-6` | development only: their results are known |
| Segments of the 192 MIMIC development patients | `ra-tta-phase-4a` | development only |
| Patient split `split_c6a9016f.json`, VitalDB case table and track index | `ra-tta-phase-7-data` | decides who counts as never used |
| Signal filters, quality levels, reference BP | `ratta/signal/` | unchanged code for the new recordings |

## Kaggle notebooks (all new, private, CPU)

| Notebook | Script | Input | Time |
|---|---|---|---|
| `ra-tta-exp2-count` | `01_count_unused.py` | `ra-tta-phase-7-data`, VitalDB's web interface | 4 min |
| `ra-tta-exp2-pilot-minutes` | `02_pilot_minutes.py` | `ra-tta-phase-6`, `ra-tta-phase-4a`, `ra-tta-phase-9` | 17 min |
| `ra-tta-exp2-pilot-policies` | `03_pilot_policies.py` | `ra-tta-exp2-pilot-minutes` | 42 min |
| `ra-tta-exp2-pilot-trust` | `04_pilot_trust.py` | the two above, `ra-tta-phase-4a`, `ra-tta-phase-9` | 22 min |
| `ra-tta-exp2-mimic-format` | `05a_look_at_mimic_format.py` | `ra-tta-phase-7-data`, physionet.org | 2 min |
| `ra-tta-exp2-count-mimic` | `05_count_mimic.py` | `ra-tta-phase-7-data`, physionet.org | 24 min |
| `ra-tta-exp2-pilot-adaptive` | `06_pilot_adaptive_trust.py` | `ra-tta-exp2-pilot-minutes`, `ra-tta-phase-4a`, `ra-tta-phase-9` | 32 min |
| `ra-tta-exp2-code` | `lib/make_code_notebook.py` | none; writes `exp2lib.py`, the shared code of all notebooks below | 1 min |
| `ra-tta-exp2-find-datasets`, `-dataset-details`, `-dataset-layout`, `-barcelona-layout`, `-count-barcelona`, `-daily-life-layout` | `07`, `07b`, `07c`, `07d`, `07e`, `10a` | public pages of the datasets | 1 to 40 min |
| `ra-tta-exp2-real-icu` (step E) | `08_real_cuff_icu.py` | code, minutes, `ra-tta-phase-7-data`, `ra-tta-phase-9`, physionet.org | 86 min |
| `ra-tta-exp2-cuff-ages-surgery` (step G) | `10_cuff_ages_in_surgery.py` | `ra-tta-phase-7-data`, VitalDB's web interface | 3 min |
| `ra-tta-exp2-ppg-alone` (step H) | `11_ppg_alone.py` | code, minutes, `ra-tta-phase-4a`, `-6`, `-9` | 41 min |
| `ra-tta-exp2-rethink` (step I) | `12_rethink.py` | code, minutes, `ra-tta-exp2-real-icu` | 20 min |
| `ra-tta-exp2-fresh-icu` (step J, data) | `13_fresh_people.py` | code, `ra-tta-phase-7-data`, `ra-tta-phase-9`, physionet.org | 111 min |
| `ra-tta-exp2-check`, `-check-ppg` (step J) | `12_rethink.py` unchanged, `12b_check_ppg_alone.py` | code, minutes, `ra-tta-exp2-fresh-icu` | 18 and 15 min |
| `ra-tta-exp2-parts` (step K) | `14_parts.py` | code, minutes, `ra-tta-exp2-fresh-icu`, `ra-tta-exp2-real-icu` | 11 min |
| `ra-tta-exp2-last-layer` (step L) | `15_last_layer.py` | code, minutes, `ra-tta-phase-4a`, `-6`, `-9` | 41 min |
| `ra-tta-exp2-no-cuff` (step M) | `16_no_cuff.py` | code, minutes, `ra-tta-exp2-fresh-icu` | 9 min |
| `ra-tta-exp2-small-version` (step N) | `17_small_version.py` | code, minutes, `ra-tta-exp2-real-icu` | 19 min |
| `ra-tta-exp2-chart-numbers` | `18_chart_numbers.py` | `ra-tta-exp2-no-cuff`, `ra-tta-exp2-small-version` | 1 min |
| `ra-tta-exp2-range-and-low` (step O) | `19_range_and_low.py` | code, minutes, `ra-tta-exp2-real-icu`, `ra-tta-exp2-fresh-icu` | 11 min |
| `ra-tta-exp2-range-details` | `20_range_details.py` | `ra-tta-exp2-range-and-low` | 1 min |
| `ra-tta-exp2-real-falls` | `21_real_falls.py` | `ra-tta-exp2-range-and-low` | 1 min |

Step F (`09_age_and_guard.py`) was written but never run: step I answers its questions.

After the approval (from script 30 on):

| Notebook | Script | Input | Time |
|---|---|---|---|
| `ra-tta-exp2-worn-dev` | `30_split_and_dev_data.py`: the split, data of the 200 | code, `ra-tta-aurora-data`, `ra-tta-phase-2-pat`, `ra-tta-phase-9`, the table with the answers from Zenodo | 2 min |
| `ra-tta-exp2-surgery-numbers` | `31_surgery_numbers.py`: starting numbers | code, minutes | 2 min |
| `ra-tta-exp2-first-worn-test` | `32_first_worn_test.py`: does the signal help, is the method better than simple rules? | code, worn-dev | 22 min |
| `ra-tta-exp2-worn-range` | `33_worn_range.py`: 90% range and display | code, worn-dev | 20 min |
| `ra-tta-exp2-parts-and-rivals` | `34_parts_and_rivals.py`: each part taken out, other methods | code, worn-dev | 23 min |
| `ra-tta-exp2-controls` | `35_controls.py`: checks for mistakes | code, worn-dev, first-worn-test | 9 min |
| `ra-tta-exp2-experts-in-icu` | `36_experts_in_icu.py`: are the 120 experts needed? | code, `ra-tta-exp2-real-icu`, `ra-tta-exp2-fresh-icu` | 15 min |
| `ra-tta-exp2-who-gets-worse` | `37_who_gets_worse.py`: people harmed by each method | code, parts-and-rivals | 1 min |
| `ra-tta-exp2-worn-more` | `38_motion_and_windows.py`: pulse windows of the 200, motion sensor (only the visits have a usable one) | `ra-tta-aurora-data`, `ra-tta-phase-2-pat`, worn-dev | 2 min |
| `ra-tta-exp2-worn-steps` (version 2) | `38b_arm_and_steps.py`: arm position, movement and steps of the 200 from the table of the authors, read in pieces that stop before the closed group | worn-dev, Zenodo | 21 min |
| `ra-tta-exp2-no-own-reading` | `39_no_own_reading.py`: does the pulse know the usual level of a person? | code, worn-dev | 1 min |
| `ra-tta-exp2-arm-steps` | `40_arm_and_steps_test.py`: do arm position, movement and steps help beside the pulse? | code, worn-dev, worn-steps | 13 min |
| `ra-tta-exp2-worth-of-signals` | `43_worth_of_the_signals.py`: what each signal is worth, alone and together | code, first-worn-test, arm-steps | 1 min |
| `ra-tta-exp2-networks` (graphics card) | `41_networks_for_the_last_rivals.py`: whole network, personal training, update without true readings | code, worn-dev, worn-more, `ra-tta-phase-9` | 57 min |
| `ra-tta-exp2-last-rivals` | `42_last_rivals_test.py`: judges them | code, worn-dev, networks | 10 min |
| `ra-tta-exp2-networks2-a`, `-b` (graphics card) | `44_networks_all_repeats.py` with `EXP2_REPEATS=0,1` and `2,3`: whole network for all four repeats, and the same networks for the comparison methods | code, worn-dev, worn-more, `ra-tta-phase-9` | 50 min each |
| `ra-tta-exp2-comparison` | `45_comparison_again.py`: judges the comparison with the new signal | code, worn-dev, worn-steps, networks2-a, networks2-b | 32 min |
| `ra-tta-exp2-range-again` | `46_range_again.py`: range and display with the new signal | code, worn-dev, networks2-a, networks2-b | 18 min |
| `ra-tta-exp2-change-final` (graphics card) | `47_networks_for_change_and_final.py`: network values in the study visits; final networks from all 200 | code, worn-dev, worn-more, `ra-tta-phase-9` | 22 min |
| `ra-tta-exp2-when-things-change` | `48_when_things_change.py`: night, lying, standing, exercise, age of the only reading | code, worn-dev, change-final | 12 min |
| `ra-tta-exp2-fast-pulse` | `49_fast_pulse_rule.py`: can a fast pulse hide wrong numbers after exercise? | code, worn-dev, when-things-change | 1 min |
| `ra-tta-exp2-shared-1`, `-2` | `lib/bundle.py --shared`: the shared code as plain text, for scripts that would be too long | none | 1 min |

The final run, rehearsed on people whom we may use (none of these has opened a locked person):

| Notebook | Script | Locked group | Time of the rehearsal |
|---|---|---|---|
| `ra-tta-exp2-rehearsal` | `50_rehearsal.py`: all three main questions with the final code, on development people and used patients | all | 30 min |
| `ra-tta-exp2-frozen` | `51_freeze.py`: the final settings with their fingerprints | | 3 min |
| `ra-tta-exp2-lists` | `52_lists.py`: fingerprints of the drawn lists, names only | Boston, Seoul | 1 min |
| `ra-tta-exp2-who-teaches` | `53_who_teaches_question_3.py`: who teaches the start level of question 3 | none | 7 min |
| `ra-tta-exp2-raw-rehearsal` | `60_rehearse_the_raw_data.py`: from the raw files to the same numbers | Aurora-BP | 7 min |
| `ra-tta-exp2-question-2-rehearsal` | `61_locked_24_hours.py`: main question 2 | Aurora-BP, 348 people | 6 min |
| `ra-tta-exp2-rivals-rehearsal` (graphics card) | `65_locked_24_hours_networks.py`: networks for the comparison methods, for information | the same | 20 min |
| `ra-tta-exp2-comparison-rehearsal`, `ra-tta-exp2-change-rehearsal` | `45_comparison_again.py` and `48_when_things_change.py` with `EXP2_GIVEN=1 EXP2_SMALL=1,1,49`: they judge the comparison methods and the changes on the tested people | the same | 10 and 5 min |
| `ra-tta-exp2-steps-rehearsal` | `67_locked_steps.py`: arm position and steps for that comparison | the same | 12 min |
| `ra-tta-exp2-question-3-rehearsal` | `62_locked_two_visits.py`: main question 3 | Aurora-BP, two visits | 3 min |
| `ra-tta-exp2-boston-rehearsal`, `ra-tta-exp2-boston-judge-rehearsal` | `63_boston_data.py`, `64_judge_boston.py`: main question 1 | Boston | 16 and 7 min |
| `ra-tta-exp2-seoul-rehearsal`, `ra-tta-exp2-seoul-judge-rehearsal` | `66_seoul_data.py`, `64_judge_boston.py` with `EXP2_PLACE=Seoul`: supporting question on fast changes | Seoul | 6 and 2 min |

The locked runs (each once, after the registration and the second yes):

| Notebook | Script | Locked group | Time |
|---|---|---|---|
| `ra-tta-exp2-question-3-locked` v1 | `62_locked_two_visits.py`: main question 3 | Aurora-BP, two visits, 667 people | 13 min |
| `ra-tta-exp2-question-2-locked` v3 (v2 stopped after 15 s, before any estimate) | `72_take_out_lines_without_time.py` in front of `61_locked_24_hours.py`: main question 2 | Aurora-BP, 24 hours, 348 people | 12 min |
| `ra-tta-exp2-lines-without-time`, `ra-tta-exp2-question-2-repair-check`, `ra-tta-exp2-question-2-trial` | `71_lines_without_time.py`, `73_stop_before_the_errors.py`: how many lines, does the repair change anything, does the run get through | counts and fingerprints only, no error was calculated | up to 10 min each |
| `ra-tta-exp2-boston-locked-1` to `-4` | `63_boston_data.py`: the signals of the never-used patients | Boston, 2,682 people count | 7.6 h together |
| `ra-tta-exp2-boston-judge-locked` v1 | `64_judge_boston.py`: main question 1 | the same | 25 min |
| `ra-tta-exp2-seoul-locked`, `ra-tta-exp2-seoul-judge-locked` | `66_seoul_data.py`, `64_judge_boston.py` with `EXP2_PLACE=Seoul`: supporting | Seoul, 2,337 people count | judge 81 min |
| `ra-tta-exp2-rivals-locked` (graphics card), `ra-tta-exp2-steps-locked` | `65_locked_24_hours_networks.py`, `67_locked_steps.py`: comparison methods, arm position and steps | the 348 | 30 and 12 min |
| `ra-tta-exp2-comparison-locked`, `ra-tta-exp2-change-locked` | `45_comparison_again.py`, `48_when_things_change.py`: they judge them | the 348 | 14 and 7 min |

`74_three_answers.py` joins the three main answers by Holm's correction; `70_paper_figures.py` draws the figures of the paper from the printed totals.

After the answers (exploratory, not registered; the rules of each stand in [log.md](log.md) before its run; no answer and no stored estimate is changed by them):

| Notebook | Script | What for | Time |
|---|---|---|---|
| `ra-tta-exp2-check-results` v1 | `78_check_results.py`: all locked results a second time with separate code written from the formulas of the paper; harm by chance counted in three ways | the same people | 12 min |
| `ra-tta-exp2-other-volunteers` v1 | `81_other_volunteers.py`: twenty other random groups of 50 volunteers for each question; questions 1 and 2 hold in all of them, question 3 in 9 | the same people | 68 min |
| `ra-tta-exp2-how-many-volunteers` v1 | `84_how_many_volunteers.py`: question 3 with 50, 100, 200 and 300 volunteers, and the gain in daily life before any own reading with other volunteers; more volunteers do not make question 3 stable, the gain in daily life is stable | the same people | 82 min |
| `ra-tta-exp2-surgery-patients` v1 | `85_surgery_patients.py`: age, sex, body mass index and known high blood pressure of the surgery patients, from the open table of VitalDB | surgery | 1 min |
| `ra-tta-exp2-frozen-numbers` v1 | `82_frozen_numbers.py`: the 14 numbers of every place, the start level and the range in plain units, for the supplement | no people | 1 min |
| `ra-tta-exp2-boston-windows-used`, `-locked-1`, `-locked-2` | `77_boston_windows.py`: the pulse windows of the intensive care patients, read again from PhysioNet; every time, pressure and network value must be the stored one, and is | 399 development patients, 2,682 locked | 1.3, 2.5 and 2.7 h |
| `ra-tta-exp2-boston-networks` v1 (two graphics cards) | `79_boston_networks.py`: what the two comparison methods that change the network need | the same | 78 min |
| `ra-tta-exp2-boston-rivals` v1 | `80_boston_rivals.py`: gradient boosting, fine-tuned last layer, whole network trained, mixed model, on the 2,632 judged patients: all 0.33 to 0.84 mmHg worse than the model, and 9 to 17% of the patients harmed instead of 1.7% | the same | 1 min |
| `ra-tta-exp2-offset-and-changes` v1 | `86_offset_and_changes.py`: offset calibration in intensive care (12.46 mmHg, worse than the last reading kept) and surgery, and the correlation of estimate and reading inside a person | the locked groups, stored estimates | 3 min |
| `ra-tta-exp2-size-and-speed` v1 | `87_size_and_speed.py`: 2.0 million weights in the three networks, about 0.2 s for one estimate on one core | invented values | 1 min |

`83_supplement.py` writes the supplement of the paper from the saved logs, `75_check_paper_numbers.py` checks the numbers of the paper against them.

A notebook cannot read this private repository, so every script travels as one text with the shared method: `python exp2/scripts/lib/bundle.py SCRIPT FOLDER`. The first line of each
log names the commit and the fingerprints of the code.

**Check the code:** `python exp2/tests/test_method.py` (artificial people, 20 seconds), `python exp2/tests/test_raw.py` (pulse windows as in experiment 1, 10 seconds), `python exp2/tests/test_net_library.py FOLDER` (networks, 7 minutes),
`python exp2/tests/test_model_from_formulas.py` (the formulas of the paper against the code, 10 seconds).

## Rules

1. Locked people are opened once, after the registration and a second yes. Development uses the 200 of Aurora-BP and patients of experiment 1.
2. During development the plan may change; every change stands in [CHANGES.md](CHANGES.md). The rule of a test is written down before its run. One run per locked test. Every result is reported.
3. No values of single people in git or in a log. Aurora-BP: private, research only, no joining with other data, totals over at least 10 people.
4. PhysioNet's site: at most 5 connections and 15 requests a second.
