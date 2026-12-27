# RA-TTA

Code for a study of cuffless blood pressure (BP) models that update themselves at test time, without
any cuff reading. The models read ECG and PPG. The question that carries the study now: **who gets
worse when such a model updates itself, and does the average hide it?**

- Results so far, poor ones included: [docs/results.md](docs/results.md)
- Rules of the final test (locked): [docs/final_test_rules.md](docs/final_test_rules.md)
- The full plan (v3.0) and the dated implementation log are kept in the Claude project "Major Project".

## Status, 24 December 2026

| Phase | What | State |
|---|---|---|
| 1 | Data inspection, patient mapping, split, raw VitalDB, reference BP | done, checkpoint 1 passed |
| 2, 3 | Pulse arrival time (PAT) per minute; does it follow SBP? | done, checkpoint 3 passed |
| 4 | Training data, streams, frozen models (3 seeds) | done; surgery model usable, ICU model not |
| 5 | Label-free updates and the patients they harm | done, checkpoint 5 passed for the ICU model on surgery patients |
| 6 | Can PAT find harmful updates? | done, **no** |
| S1b | Opposite direction: surgery model on ICU patients | done, mixed result |
| Remedy | Hospital-level updates; one cuff reading | done, neither removes the harm |
| Rehearsal | The final test's code on development patients, with a second architecture | done; one cuff reading as a check avoids most of the harm |
| Final test | 240 surgery test patients and 1,300 ICU patients kept apart | **done: all five questions confirmed in test A, all four in test B** |
| Test C | Auricle: awake people, ear and finger PPG, external check | done: the main check shows almost no harm (1 of 56), so it is not in line with A and B |
| Test D | Aurora-BP: 524 people wearing the sensors for a day, forearm PPG, real cuff readings | done: 38% harmed, the average gets worse for DBP, one cuff reading as a check avoids the harm; three of four questions in line |

No model or PAT result had been computed on the 240 test patients when the rules were locked.

## How it runs

The code lives here and Kaggle only runs it. Every notebook since phase 4b has three lines
([template](notebooks/thin_template.ipynb)): it clones `main` and calls one stage of
[`launch/run.py`](launch/run.py). The commit used is written to `ratta_work/code_commit.txt`.
A stage links the attached outputs it needs, runs its scripts and raises on failure, so Kaggle marks a
broken run as failed. It refuses inputs that hold two different versions of the same file.

| Kaggle notebook | Stage | Attach the output of | Accelerator |
|---|---|---|---|
| `notebook-pulsedb` | [phase 1 notebook](notebooks/phase1_kaggle.ipynb) | PulseDB supplementary subsets (Kaggle dataset) | none |
| `ra-tta-phase-2-pat` | [phase 2 notebook](notebooks/phase2_kaggle.ipynb) | phase 1 | none |
| `ra-tta-phase-3-pat` | [phase 3 notebook](notebooks/phase3_kaggle.ipynb) | phase 1 | none |
| `ra-tta-phase-4a` | [phase 4a notebook](notebooks/phase4a_data_kaggle.ipynb) | phase 1, PulseDB subsets | none |
| `ra-tta-phase-4b-training` | `phase4b` | 4a | T4 |
| `ra-tta-phase-5` | `phase5` | 4a, 4b | T4 |
| `ra-tta-phase-6` | `phase6` | 3, 4a, 5 | T4 |
| `ra-tta-phase-7-data` | `phase7data` | 1, 4a | none |
| `ra-tta-phase-7` | `seeds` | 4a, 4b | T4 |
| `ra-tta-phase-9` (version 2) | `opposite` | 4a, 5 | T4 |
| `ra-tta-phase-9` (version 3) | `harmed` | 4a, `ra-tta-phase-7` | T4 |
| `ra-tta-phase-9` (version 4) | `remedy` | 4a, `ra-tta-phase-7` | T4 |
| `ra-tta-phase-9` (version 5) | `rehearsal` | 4a, `ra-tta-phase-7` | T4 |
| `ra-tta-phase-6` (later version) | `final_a`, once | `ra-tta-phase-7-data`, `ra-tta-phase-9` | T4 |
| `ra-tta-phase-5` (later version) | `final_b`, once | 4a, `ra-tta-phase-9` | T4 |
| `ra-tta-auricle-data` | downloads Auricle 1.0.1 from PhysioNet, no secret | none | none |
| `ra-tta-phase-2-pat` (later version) | `auricle` | `ra-tta-auricle-data` | none |
| `ra-tta-phase-3-pat` (later version) | `final_c`, once | `ra-tta-phase-2-pat`, `ra-tta-phase-9` | T4 |
| `ra-tta-phase-4b-training` (later version) | `wearable_prep`: the smaller update for test D, on hospital development patients | `ra-tta-phase-4a`, `ra-tta-phase-9` | T4 |
| `ra-tta-aurora-data` (private) | downloads the oscillometric part of Aurora-BP from Zenodo; data use agreement accepted by the supervisor | - | CPU |
| `ra-tta-phase-2-pat` (later version, private) | `aurora`: test D's recordings as model input | `ra-tta-aurora-data` | CPU |
| `ra-tta-phase-4b-training` (later version, private) | `final_d_extra`: test D with the ECG, two extra versions, once | `ra-tta-phase-2-pat`, `ra-tta-phase-4a`, `ra-tta-phase-9` | T4 |
| `ra-tta-phase-7` (later version, private) | `paper`: numbers for the paper from the saved outputs, no test repeated | outputs of tests A, B, D and their data | CPU |
| `ra-tta-phase-3-pat` (later version, private) | `final_d`: test D, main analysis, once | `ra-tta-phase-2-pat`, `ra-tta-phase-4a`, `ra-tta-phase-9` | T4 |

The last notebooks keep their first names, so "phase 7" and "phase 9" there do not mean the plan's phases.

**Set up once.** Create a fine-grained GitHub token for this repository only, with *Contents: Read-only*.
In Kaggle, add it under *Add-ons → Secrets* as `GH_TOKEN` and tick it for each notebook. Never paste it
into a cell. Internet must be on. The repository is cloned to `/tmp/ra-tta`, outside the saved output.

**Locally:** `pip install -r requirements.txt`, then `python -m pytest -q tests`. The tests use synthetic
signals and need no data. Signals, models and results of single patients never go into git.

## Layout

```
configs/fasttrack.yaml          every tunable value and every rule fixed before a run; change values here, not in code
launch/run.py                   what each Kaggle notebook does
notebooks/                      the longer notebooks of phases 1 to 4a, and the three-line template

ratta/config.py                 config loader (environment overrides such as RATTA_WORK_DIR)
ratta/io/pulsedb.py             reader for the PulseDB subset files; finds fields and channels
ratta/io/pulsedb_segments.py    PulseDB v2 files per patient -> 300 evenly spaced valid segments
ratta/io/remote_zip.py          single files out of a split zip on the web (range requests, CRC checked)
ratta/io/auricle.py             Auricle records (WFDB format 32)
ratta/io/vitaldb_raw.py         VitalDB clinical table, track index, 500 Hz case download
ratta/data/mapping.py           PulseDB id -> VitalDB patient, checked against demographics
ratta/data/split.py             patient-level split, versioned with a sha1, zero overlap asserted
ratta/data/vitaldb_train.py     PulseDB-VitalDB training patients as one array
ratta/signal/                   filters, arterial beats, R-peaks, pulse fiducials, PAT, signal quality
ratta/model.py                  residual 1D-CNN and inception network, residual adapter, linear head, evidential head, decoder
ratta/tta.py                    SSA (stages A and B), reconstruction, update schedules, hospital-level update
ratta/metrics.py                per-patient error, split into level (offset) and tracking
ratta/witness.py                PAT and pulse-shape witnesses, agreement with SBP changes
ratta/verify.py                 label-free scores of an update, AUROC with a patient-level bootstrap
```

| Script | Phase | What it does |
|---|---|---|
| `01_inspect_pulsedb` | 1 | fields, counts, channel roles, label check |
| `02_build_split` | 1 | checks the id mapping, builds the split; stops below 95% agreement or on any overlap |
| `03_fetch_raw_vitaldb` | 1 | ECG, PPG and arterial pressure at 500 Hz, infusion rates for analysis only |
| `04_make_targets` | 1 | SBP and DBP per beat and per 10-second window, reasons for rejection, timing check |
| `05_checkpoint1` | 1 | go or no-go |
| `06_extract_pat` | 2 | signal quality, PAT per minute, timing flags, choice of the pulse landmark |
| `07_checkpoint3` | 3 | does each witness follow SBP changes? |
| `08_build_mimic` | 4 | MIMIC patients streamed from the official PulseDB archive, extends the split |
| `09_build_streams` | 4 | raw VitalDB cases as model-ready streams |
| `10_train_frozen` | 4 | trains and scores one model (`--source`, `--setting`, `--seed`) |
| `11_build_vitaldb` | 4 | builds the VitalDB training array on a CPU |
| `12_select_setting` | 4 | chooses the training setting by a fixed rule |
| `13_extend_test` | data | 300 raw VitalDB test cases; nobody changes group |
| `14_unconditional_tta` | 5 | updates on development streams, harm per patient, checkpoint 5 |
| `15_verify_updates` | 6 | PAT against model-internal checks on every update |
| `16_cross_source` | 6 | is the ICU model weak because of the hospital or our processing? |
| `17_opposite_direction` | S1b | surgery model on ICU development patients |
| `18_seed_summary` | seeds | all training seeds side by side; one setting per method |
| `19_who_is_harmed` | seeds | exploratory: harm against distance from the source's average BP |
| `20_remedy` | remedy | hospital-level updates and one cuff reading |
| `22_build_auricle` | test C | Auricle sessions (awake people, ear and finger PPG) as streams; no model |
| `23_wearable_test` | test D | short recordings with one cuff reading each: chooses the smaller update, rehearses, and runs test D once its rules are locked |
| `24_build_aurora` | test D | Aurora-BP recordings as model input; no model, prints totals only |
| `25_paper_statistics` | paper | recomputes the main results from the saved per-patient errors, compares them with the reported ones, and prints grouped numbers for tables and figures |
| `21_final_test` | final | the final test, and its rehearsal on development patients with the same code |

## Rules the code keeps

- Patients, never segments, are split. The split file carries a sha1 and every load checks for overlap.
- PulseDB's VitalDB part and raw VitalDB are the same database, so patients are matched before splitting.
- BP labels are never seen by an update. Settings and thresholds come from development patients only.
- Each rule (thresholds, what counts as harm, what counts as success) is written to the config and the
  log before the run that tests it.
- Raw VitalDB needs `vitaldb>=1.7.2`: older track downloads can be shifted by a constant per case, which
  would bias PAT.
- BP targets are medians of beat values; PulseDB's supplied labels are means. The difference is reported.
- MIMIC data are not used for PAT, because PulseDB reports ECG-PPG misalignment of up to 500 ms there.

## Data

PulseDB (MIMIC-III and VitalDB parts) and raw VitalDB are downloaded by the scripts from their public
sources. SSA (Adachi et al., ICLR 2025) is written from the paper; none of the authors' code is used.
Auricle 1.0.1 (Christofferson et al. 2026, PhysioNet, doi 10.13026/pmet-th75, ODC-BY 1.0) is used for test C.
Aurora-BP is not part of this repository; its agreement does not allow passing the data on.

## Paper

Draft in IEEE journal format: `paper/RA_TTA_paper.pdf`, source `paper/RA_TTA_paper.tex` (27 December 2026). Red text has to be filled in by the authors.
