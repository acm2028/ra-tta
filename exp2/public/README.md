# One model with or without a cuff: code and printed results

Code, list of changes and all printed results of the paper

> *Adaptive Machine Learning for Non-Stationary Wearable Blood Pressure Monitoring: One Model With or Without a Cuff*
> [authors; journal; year; to be filled in by the authors]

Registration of the three questions, before the locked people were opened: Open Science Framework, osf.io/8yprc (31 December 2026, update of 1 January 2027).

The model estimates blood pressure from a pulse signal (PPG), five answers, the clock, and no, one or many cuff readings of the person. It was developed on people with a worn sensor and on intensive care patients, frozen, registered, and then tested once on people
who had been kept apart. This folder holds the code of every step, also of the steps that led nowhere, and the printed log of every run.

## What is here

| Folder | What |
|---|---|
| `scripts/` | one script for each step, numbered in the order in which they were written. 01 to 21: first pilots. 30 to 53: development on the worn sensor, freeze. 60 to 67: the locked tests. 70 to 87: figures, checks, additions after the answers |
| `scripts/lib/` | the shared code. `exp2method.py`: schedule of the readings, start level, 14 numbers, experts, range, simple rules, statistics. `exp2final.py`: the frozen model. `exp2net.py`: the network on the forearm and the comparison methods that change it. `exp2raw.py`: reading the raw files of Aurora-BP. `exp2report.py`: printed tables. `exp2lib.py`: the network and helpers from our first study |
| `tests/` | artificial people, to try the code without any patient |
| `results/` | the printed log of every run. The first line of a log names the version of the code and the fingerprints (first letters of the sha256) of every file that took part |
| `CHANGES.md` | every change of the plan during the development, with its date, its reason and what we had already seen |
| `RULES.md` | the rules of the checks that were added after the answers, each written down before its run |

## Where the numbers of the paper come from

| In the paper | Script | Log |
|---|---|---|
| Table II, the people | `76_who_was_tested.py`, `85_surgery_patients.py` | `who_was_tested.txt`, `surgery_patients.txt` |
| Table III, question 1 | `63_boston_data.py`, `64_judge_boston.py` | `locked_question_1.txt` |
| Table III, question 2 | `72_take_out_lines_without_time.py` in front of `61_locked_24_hours.py` | `locked_question_2.txt` |
| Table III, question 3 | `62_locked_two_visits.py` | `locked_question_3.txt` |
| Holm's correction over the three | `74_three_answers.py` | `three_answers.txt` |
| Development results | `45_comparison_again.py`, `53_who_teaches_question_3.py`, `64_judge_boston.py` on used patients | `worn_comparison_again.txt`, `who_teaches_question_3.txt`, `final_run_boston_rehearsal.txt` |
| Fig. 2a, other methods on the worn sensor | `65_locked_24_hours_networks.py`, `67_locked_steps.py`, `45_comparison_again.py` | `locked_comparison.txt` |
| Fig. 2b, other methods in intensive care | `64_judge_boston.py`; with a star: `77_boston_windows.py`, `79_boston_networks.py`, `80_boston_rivals.py`, `86_offset_and_changes.py` | `locked_question_1.txt`, `boston_rivals.txt`, `offset_and_changes.txt` |
| Fig. 3, when things change | `48_when_things_change.py` | `locked_when_things_change.txt` |
| Surgery | `66_seoul_data.py`, `64_judge_boston.py` | `locked_seoul.txt` |
| Second calculation with separate code; chance counted in three ways | `78_check_results.py` | `check_results.txt` |
| Other volunteers, more volunteers | `81_other_volunteers.py`, `84_how_many_volunteers.py` | `other_volunteers.txt`, `how_many_volunteers.txt` |
| Offset calibration in hospital; correlation inside a person | `86_offset_and_changes.py` | `offset_and_changes.txt` |
| Size and speed | `87_size_and_speed.py` | `size_and_speed.txt` |
| The supplement | `83_supplement.py` writes every table from the logs | |

## Data

No data of people are in this folder.

- **MIMIC-III Waveform Database Matched Subset** (intensive care, Boston): open, physionet.org/content/mimic3wdb-matched. Please stay below 5 connections and 15 requests a second.
- **VitalDB** (surgery, Seoul): open, vitaldb.net. The network was trained on its part of PulseDB.
- **Aurora-BP** (worn sensor): Zenodo, after agreeing to its data use agreement. It may not be passed on. This is also true for networks that learned from it, so they are not here. The logs hold totals over at least 10 people only.

## How it was run

Every script ran as a private notebook on Kaggle and looks for its input below `/kaggle/input`. To run it elsewhere, set `EXP2_IN` to the folder with the input and `EXP2_LIB` to the folder that holds `exp2lib.py`. `scripts/lib/bundle.py` puts a script and its shared
code into one file. Python 3.11 or later with numpy, scipy, pandas, scikit-learn and PyTorch. The locked runs refuse to start without the address of the registration and the date of the second yes.

Try the code without data:

```
python tests/test_method.py                # artificial people, 20 seconds
python tests/test_model_from_formulas.py   # the formulas of the paper against the code, 10 seconds
```

Three more tests compare this code with that of our first study. They need its package and are not in this folder. So are the scripts that only looked for datasets, our diary and our letters to owners of data.

The code was written with Claude (Anthropic) under the authors' direction. [License: to be chosen by the authors]
