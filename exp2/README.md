# Experiment 2: how long can a wearable trust its last cuff reading?

It began as "when should the device ask for a new cuff reading?". A first look on patients already used showed that the moment hardly matters,
and that the trust in each reading matters a lot (see [log.md](log.md)). **Status: groundwork done; the method passed its check with real cuff
readings on patients already used; without any own cuff reading it may not show a number (step M); its 90% range is repaired and a rule for low pressure is adopted
(step O). Version 3 of the plan waits for approval. Nothing is locked.**

Everything of experiment 2 lives in this folder and on the branch `experiment-2`. Nothing of experiment 1 is changed: not its scripts, not
`configs/fasttrack.yaml`, not `docs/final_test_rules.md`, and none of its Kaggle notebooks is run again.

| What | Where |
|---|---|
| Diary with dates, decisions and results | [log.md](log.md) |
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

These notebooks hold their code themselves. A new notebook can only read this private repository after `GH_TOKEN` has been ticked in it by hand, and the
pilot should not wait for that. Later notebooks use the three-line template again and clone this branch.

## Rules

1. Never-used people are opened only in the group they are assigned to, and locked groups once. Development uses people of experiment 1.
2. Rules are written down before a run that tests them. One run per locked test. Every result is reported.
3. No values of single people in git or in a log. Aurora-BP: private, research only, no joining with other data, totals over at least 10 people.
4. PhysioNet's site: at most 5 connections and 15 requests a second.
