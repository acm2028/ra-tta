# RA-TTA (fast-track) — code

Implementation of the RA-TTA research plan v3.0 (fast-track scope, section 0).
This first drop covers **week 1: phase 1 and checkpoint 1** — data inspection,
patient-ID mapping, the versioned patient-level split, raw VitalDB download and
BP target generation (plan sections 6.1–6.3, 8).

## Layout

```
configs/fasttrack.yaml   every tunable value (plan starting values) — change values here, not in code
ratta/config.py          config loader (env overrides RATTA_WORK_DIR, RATTA_PULSEDB_VITALDB_DIR, ...)
ratta/io/pulsedb.py      lazy h5py reader for PulseDB MATLAB v7.3 subset files; field and channel detection
ratta/io/vitaldb_raw.py  VitalDB clinical table, track index, case download -> npz (500 Hz)
ratta/data/mapping.py    PulseDB id -> VitalDB caseid -> patient, verified against demographics
ratta/data/split.py      patient-level split, versioned JSON with sha1, zero-overlap assertion
ratta/signal/filters.py  window-local zero-phase filtering, 500 -> 125 Hz anti-aliased resampling
ratta/signal/abp.py      arterial beats, beat SBP/DBP, 10-s window medians, rejection rules (6.3)
ratta/signal/ecg.py      NeuroKit2 R-peaks, ECG -> arterial lag, alignment check
ratta/signal/pulse.py    pulse fiducials (foot, steepest upstroke, peak, RT, PW50), PPG template quality
ratta/signal/pat.py      record lag, one-to-one beat matching, oximeter frame period, PAT step flags
scripts/01..05_*.py      phase 1 pipeline (see below)
ratta/witness.py         witness variants 1-3, concordance with SBP changes
scripts/06_extract_pat.py       phase 2: PAT per minute, fiducial choice (development patients)
notebooks/phase1_kaggle.ipynb   runs the whole of phase 1 on Kaggle
scripts/07_checkpoint3.py       phase 3 and checkpoint 3 (development patients)
ratta/io/remote_zip.py          single files out of a split zip on the web (range requests, CRC checked)
ratta/io/pulsedb_segments.py    PulseDB v2 per-patient files -> 300 evenly spaced valid segments
ratta/signal/quality.py         signal-quality level of one window (used by phase 2 and the streams)
ratta/model.py                  residual 1D-CNN, adapter, linear head, NIG head, reconstruction decoder
ratta/metrics.py                per-subject MAE, offset, tracking; relative MAE against the median
scripts/08_build_mimic.py       phase 4: all usable MIMIC patients, extends the split
scripts/09_build_streams.py     phase 4: raw VitalDB cases as model-ready streams
scripts/10_train_frozen.py      phase 4: train and score one frozen model (--setting from the config)
scripts/11_build_vitaldb.py     phase 4: PulseDB-VitalDB training patients as one array (CPU)
scripts/12_select_setting.py    phase 4: compare the training settings and choose one per model
scripts/13_extend_test.py       phase 7 data: 300 raw VitalDB test cases, nobody changes group
scripts/14_unconditional_tta.py phase 5: label-free adaptation on development streams, harm per patient, checkpoint 5
scripts/15_verify_updates.py    phase 6: PAT against model-internal checks on every update (AUROC), and what kind of harm adaptation does
scripts/16_cross_source.py      phase 6 diagnostic: is the ICU model weak on VitalDB because of the source or our processing?
scripts/17_opposite_direction.py  S1b: the surgery model adapts to ICU development patients, harm per patient and by BP level
scripts/18_seed_summary.py      the same experiments over all training seeds, and one setting per method for the test run
scripts/19_who_is_harmed.py     exploratory: harm against a patient's distance from the source's average BP
scripts/20_remedy.py            can the harm be avoided: hospital-level updates, one cuff reading
ratta/tta.py                    SSA (stages A and B), reconstruction adaptation, buffers and update schedule
ratta/verify.py                 label-free scores for an update, AUROC with a patient-level bootstrap
notebooks/phase2_kaggle.ipynb   runs phase 2; needs the phase 1 notebook output as input
launch/run.py                   what each Kaggle notebook does; the notebooks only clone the repo and call main('<stage>')
notebooks/thin_template.ipynb   that three-line notebook
notebooks/phase4a_data_kaggle.ipynb, phase4b_train_kaggle.ipynb   phase 4 (data on CPU, training on GPU)
notebooks/phase3_kaggle.ipynb   PAT extraction + checkpoint 3; needs the phase 1 notebook output as input
tests/                   synthetic-signal tests (no data or network needed): python -m pytest -q tests
```

## Running on Kaggle

The code lives in this repo; Kaggle only runs it. The notebook's first cell clones
`main` at run time, so every run uses the latest pushed code, and the commit used is
written to `ratta_work/code_commit.txt`.

1. **One-time token.** GitHub → *Settings → Developer settings → Fine-grained tokens* →
   new token for `acm2028/ra-tta` only, permission *Contents: Read-only*.
   On Kaggle: *Add-ons → Secrets* → add it as `GH_TOKEN`. Never paste it into a cell.
2. New notebook → *File → Import notebook* → *GitHub* tab (or upload
   `notebooks/phase1_kaggle.ipynb`). Optionally *File → Link to GitHub* to save the
   notebook back here.
3. Settings: **Accelerator None** (phase 1 needs no GPU), **Internet On**, and tick
   `GH_TOKEN` under *Add-ons → Secrets* for this notebook.
4. Add input: *PulseDB Supplementary Subsets*
   (`weinanwangrutgers/pulsedb-balanced-training-and-testing`, 19 GB, attached, not downloaded).
5. Run all; then *Save Version → Save & Run All* and make the output a dataset (`ratta-work-phase1`).

The repo is cloned to `/tmp/ra-tta`, outside `/kaggle/working`, so neither the code nor
the token is saved with the outputs. Without a `GH_TOKEN` secret the notebook falls
back to a private Kaggle dataset holding this code (`ratta-code`).

## Pipeline (phase 1)

| Script | Plan | What it does | Stops when |
|---|---|---|---|
| 01_inspect_pulsedb | 6.3 "inspect before fixing assumptions" | fields, segment/subject counts, channel roles from data, label sanity check, time-order fields | — |
| 02_build_split | 6.1 steps 1–5 | verifies id mapping by age/sex/height/weight; PulseDB-VitalDB train → train, CalFree → test; picks 50 dev + 100 test raw cases without BP information, one case per patient; saves `splits/split_<sha>.json` | mapping agreement < 95% or any patient in two groups |
| 03_fetch_raw_vitaldb | 6, 5.1 | ECG_II, PLETH, ART at 500 Hz + Orchestra infusion rates (1 Hz, analysis only) from the timeline-correct `.vital` files; resumable | — |
| 04_make_targets | 6.3 | beat SBP/DBP, window medians (≥ 5 valid beats), rejection reasons, ECG→arterial lag check per case | — |
| 05_checkpoint1 | 8 | GO / NO-GO per checkpoint-1 condition, with the plan's fallback | — |
| 06_extract_pat | 5.1, 5.2, 5.8 (phase 2) | signal quality levels, delay-aware PAT per minute, step and gap flags, PPG vs arterial timing at the same fiducial, fiducial choice | ECG quality fails on > 5% of a case's windows |

Design notes:
- `vitaldb>=1.7.2` is required: it reads the versioned `.vital` file where all tracks
  share one clock. The library notes that the older per-track CSV API could be offset
  by a per-case constant, which would bias PAT.
- Raw VitalDB dev patients are always new patients; raw test patients are never
  training or dev patients. Case selection uses duration and track presence only.
- Targets use medians of beat values (plan 6.3); PulseDB labels are means of beat
  values (Wang et al. 2023). The difference is reported, not hidden.
- Windows without a reliable target keep a `reject` reason; they stay usable for
  label-free adaptation but are excluded from training and scoring.

## Open items (need a decision or data before week 2)

1. **PulseDB-MIMIC files.** Kaggle hosts only the VitalDB supplementary subsets.
   The fast-track needs ~660 MIMIC-III subjects × 300 segments, which come from
   PulseDB's per-subject Segment files (Box / Google Drive / OneDrive). Next: a
   builder that fetches only the needed subjects' files, samples 300 segments
   each and deletes the file. Until then the split holds VitalDB patients only;
   `02_build_split.py --mimic-subjects ids.txt` adds MIMIC later.
2. **PulseDB time order.** If the inspection finds no time/segment-order field,
   PulseDB is used for training and static tests and all streams come from raw
   VitalDB (checkpoint-1 fallback). S1a test streams would then be raw VitalDB
   test patients.
3. **Clinical event times** (anestart, opstart…) are seconds from case start; the
   npz stores `t0_s` from the file start. Their equality is checked in phase 2
   before infusion/induction periods are used to label S2 change periods.
