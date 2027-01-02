"""Experiment 2: every number of the result sections of the paper against the printed log of the run that it comes from.

    python exp2/scripts/75_check_paper_numbers.py [PAPER.tex]

Each entry: words of the paper (LaTeX taken away) | log in exp2/results | words that must stand in this log. The script fails if a sentence is not in the paper or its number not in the log."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper" / "experiment-2-paper.tex"
Q1, Q2, Q3, CO, CH, DE, BR, WT, WH, SE, CK, FN, OV, MV, SP, RV, OF, SZ = "locked_question_1.txt", "locked_question_2.txt", "locked_question_3.txt", "locked_comparison.txt", "locked_when_things_change.txt", "worn_comparison_again.txt", "final_run_boston_rehearsal.txt", "who_teaches_question_3.txt", "who_was_tested.txt", "locked_seoul.txt", "check_results.txt", "frozen_numbers.txt", "other_volunteers.txt", "how_many_volunteers.txt", "surgery_patients.txt", "boston_rivals.txt", "offset_and_changes.txt", "size_and_speed.txt"
CLAIMS = [
    # table of the three answers
    ("the mean of the last three readings & 10.20 & 11.19 & -0.99 (-1.08 to -0.90)", Q1, "against 'mean of the last three': 10.20 against 11.19 mmHg", "98.333% interval -0.99 (-1.08 to -0.90)"),
    ("(b) last reading kept & 10.20 & 11.62 & -1.42 (-1.51 to -1.33)", Q1, "against the last reading kept: 10.20 against 11.62 mmHg", "98.333% interval -1.42 (-1.51 to -1.33)"),
    ("& 1.7% & 5.6% &", Q1, "(SBP): 1.7%, by chance alone 5.6%"),
    ("own average and time of day & 10.31 & 11.13 & -0.82 (-1.08 to -0.56)", Q2, "10.31 against 11.13 mmHg", "98.333% interval -0.82 (-1.08 to -0.56)"),
    ("(b) last reading kept & 10.31 & 13.43 & -3.12 (-3.61 to -2.66)", Q2, "10.31 against 13.43 mmHg", "98.333% interval -3.12 (-3.61 to -2.66)"),
    ("& 4.4% & 10.8% &", Q2, "(SBP): 4.4%, by chance alone 10.8%"),
    ("the simple guess & 11.35 & 11.52 & -0.17 (-0.31 to -0.04)", Q3, "SBP 11.35 against 11.52 mmHg", "98.333% interval -0.17 (-0.31 to -0.04)"),
    # what each own reading buys: model, best simple rule, last reading kept, half width
    ("0 & 18.41 & 18.36", Q1, "| no own reading | 2590 | 18.41 | - | - | - | 18.36", "| no own reading | 2590 | 87.6%, 34 | 89.9%, 37 |"),
    ("1 & 14.55 & 17.39 & 17.39 & 35", Q1, "| 1 at the start | 2590 | 14.55 | 17.39", "| 1 at the start | 2590 | 86.2%, 27 | 93.2%, 35 |"),
    ("2 & 13.54 & 15.60 & 16.02 & 30", Q1, "| 2 at the start | 2590 | 13.54 | 16.02 (+2.48 (+2.22 to +2.74)) | 15.60", "| 2 at the start | 2590 | 88.3%, 27 | 91.3%, 30 |"),
    ("3 & 13.01 & 14.72 & 15.51 & 27", Q1, "| 3 at the start | 2590 | 13.01 | 15.51 (+2.50 (+2.24 to +2.75)) | 14.72", "| 3 at the start | 2590 | 88.7%, 26 | 89.7%, 27 |"),
    ("5 & 12.19 & 13.70 & 14.60 & 28", Q1, "| 5 at the start | 2590 | 12.19 | 14.60 (+2.41 (+2.17 to +2.65)) | 13.70", "| 5 at the start | 2590 | 89.0%, 25 | 92.2%, 28 |"),
    ("schedule & 10.20 & 11.19 & 11.62 & 24", Q1, "| schedule | 2632 | 10.20 | 11.62 (+1.42 (+1.35 to +1.49)) | 11.19", "| schedule | 2632 | 87.2%, 20 | 92.0%, 24 |"),
    ("&& 13.60 & 14.42", Q2, "| no own reading | 342 | 13.60 | - | - | - | - | 14.42", "| no own reading | 342 | 86.1%, 25 | 89.5%, 27 |"),
    ("&& 11.57 & 12.62 & 13.67 & 25", Q2, "| 1 at the start | 342 | 11.57 | 13.67", "| 12.62 (+1.05 (+0.62 to +1.47)) |", "| 1 at the start | 342 | 88.9%, 23 | 91.3%, 25 |"),
    ("&& 11.29 & 12.26 & 15.83 & 24", Q2, "| 2 at the start | 342 | 11.29 | 15.83", "| 12.26 (+0.98 (+0.66 to +1.29)) |", "| 2 at the start | 342 | 89.1%, 23 | 91.3%, 24 |"),
    ("&& 10.85 & 11.73 & 14.90 & 23", Q2, "| 3 at the start | 342 | 10.85 | 14.90", "| 11.73 (+0.88 (+0.61 to +1.15)) |", "| 3 at the start | 342 | 89.6%, 23 | 90.6%, 23 |"),
    ("&& 10.59 & 11.30 & 14.69 & 23", Q2, "| 5 at the start | 342 | 10.59 | 14.69", "| 11.30 (+0.71 (+0.44 to +0.96)) |", "| 5 at the start | 342 | 90.3%, 22 | 91.0%, 23 |"),
    ("&& 10.31 & 11.13 & 13.43 & 23", Q2, "| schedule | 342 | 10.31 | 13.43", "| schedule | 342 | 88.8%, 21 | 91.9%, 23 |"),
    # question 1
    ("In 2,632 patients with 66,861 judged readings, and with 9.7 own readings on average", Q1, "MAIN QUESTION 1, 2632 people, 66861 judged readings, 9.7 own readings per person"),
    ("For DBP the three errors were 7.83, 8.51 and 9.13 mmHg", Q1, "| schedule | 2632 | 7.83 | 9.13 (+1.30 (+1.23 to +1.36)) | 8.51"),
    ("The pulse added 0.24 mmHg (95% interval 0.21 to 0.27)", Q1, "| without the pulse signal | 10.44 (+0.24 (+0.21 to +0.27))"),
    ("In 128 intensive care patients with an arterial line, the cuff was 15.19 mmHg away from the line at the very moment of its reading. The estimate of the model, made before that reading, was 16.91 mmHg away, the mean of the last three readings 17.39 and the last reading kept 17.78", Q1, "128 people with a line", "| the method | 16.91 |", "| last reading kept | 17.78", "| mean of the last three | 17.39", "| the cuff reading of the same moment | 15.19"),
    ("a fresh cuff reading was only 1.7 mmHg better than the model", Q1, "| the cuff reading of the same moment | 15.19 (-1.72 (-2.84 to -0.53))"),
    # question 2
    ("In 342 people with 11,158 judged readings and 4.4 own readings on average", Q2, "342 people judged on the schedule, 11158 readings"),
    ("For DBP the model had 7.23 mmHg, the best simple rule 7.96 and the last reading kept 9.81", Q2, "| schedule | 342 | 7.23 | 9.81", "| 7.96 (+0.73 (+0.58 to +0.88)) |"),
    ("the SBP errors were 11.52, 12.86 and 20.08 mmHg", Q2, "| night, 0 to 6 h | 296 | 11.52 | 20.08 (+8.56 (+7.17 to +9.94)) | 12.86"),
    # question 3
    ("For DBP it was 7.99 against 8.39 mmHg (-0.39, 95% interval -0.53 to -0.26)", Q3, "DBP 7.99 against 8.39 (-0.39 (-0.53 to -0.26))"),
    ("lowered the error of the average SBP in daily life from 10.80 to 10.29 mmHg (-0.51, 95% interval -0.69 to -0.32)", Q2, "SBP, 342 people: method 10.29, simple guess 10.80: -0.51 (-0.69 to -0.32)"),
    ("(15.90 against 15.70 mmHg)", Q1, "SBP, 2590 people: method 15.90, simple guess 15.70"),
    # supporting results
    ("their error was 0.09 to 0.12 mmHg higher, with intervals that include zero, and 0.19 higher with the fine-tuned last layer (0.07 to 0.31)", CO, "| whole network taught by the own readings | 10.40 (+0.09 (-0.03 to +0.20))", "| linear mixed model with the signal | 10.41 (+0.10 (-0.02 to +0.21))",
     "| boosting that knows the age of the reading | 10.43 (+0.12 (-0.01 to +0.24))", "| last layer fine-tuned on own readings | 10.50 (+0.19 (+0.07 to +0.31))"),
    ("With one own reading or none the mixed model was even slightly better (-0.12 and -0.19 mmHg)", CO, "| linear mixed model with the signal | 10.41 (+0.10 (-0.02 to +0.21)) | 11.45 (-0.12 (-0.20 to -0.05))", "13.40 (-0.19 (-0.28 to -0.10)) | 6.4%"),
    ("was worse than the model everywhere: by 1.76 mmHg on the worn sensor (1.47 to 2.05)", CO, "| whole network, last offset | 12.07 (+1.76 (+1.47 to +2.05))", "| 10.2% | +5.85 points"),
    ("by 2.26 in intensive care (2.16 to 2.36) and by 1.70 in surgery (1.59 to 1.81). In intensive care it was worse even than the last reading alone (12.46 against 11.62 mmHg) and harmed 27.6% of the patients", OF,
     "| offset calibration | 12.46 | +2.26 (+2.16 to +2.36)", "| 27.6% | +0.84 (+0.73 to +0.95) |", "| offset calibration | 13.94 | +1.70 (+1.59 to +1.81)"),
    ("offset calibration was 2.26 and 1.76 worse", OF, "| offset calibration | 12.46 | +2.26"),
    ("the mean correlation was 0.28 in intensive care, 0.48 on the worn sensor and 0.51 in surgery. The simple rule with the highest value reached 0.26, 0.40 and 0.24", OF, "the model 0.28 (above 0 in 82%); last reading kept 0.26,", "the model 0.48 (above 0 in 93%); last reading kept 0.06,",
     "own average and time of day 0.40,", "the model 0.51 (above 0 in 96%); last reading kept 0.24,"),
    ("The three networks have 2.0 million weights together, and one estimate takes about 0.2s on one core of a server processor", SZ, "2,006,406 weights", "filter and check 5.7 ms, three networks 10.4 ms", "calculated at once from the start: 126 ms"),
    ("These methods harmed 5.6 to 7.6% of the people, the model 4.4%", CO, "| 7.6% | +3.22 points", "| 6.4% | +2.05 points", "| 5.8% | +1.46 points (-0.29 to +3.22) |", "| 5.6% | +1.17 points (+0.00 to +2.63) |"),
    ("In intensive care all of them fell behind: the mixed model by 0.84 mmHg, and in the exploratory test boosting by 0.33 (0.26 to 0.40), the fine-tuned last layer by 0.48 (0.40 to 0.55) and the whole network by 0.52 (0.45 to 0.60)", RV,
     "| boosting that knows the age of the reading | 10.52 (+0.33 (+0.26 to +0.40))", "| last layer fine-tuned on own readings | 10.67 (+0.48 (+0.40 to +0.55))", "| whole network taught by the own readings | 10.72 (+0.52 (+0.45 to +0.60))"),
    ("They harmed 9.2 to 17.5% of the patients, the model 1.7%", RV, "| 9.2% |", "| 14.5% |", "| 14.7% |", "| the method | 10.20 | - | 1.7% |"),
    ("Taught by the 50 volunteers alone, these three fell behind by 0.57 to 0.75 mmHg", RV, "| last layer fine-tuned on own readings | 10.77 (+0.57", "| whole network taught by the own readings | 10.95 (+0.75", "| boosting that knows the age of the reading | 10.88 (+0.68"),
    ("They were taught by 449 patients (the 50 volunteers and 399 development patients)", RV, "399 development patients, 50 volunteers, 2632 judged patients"),
    ("all four learning methods with the same network had a lower average error than the best simple rule (10.52 to 11.04 against 11.19 mmHg), yet they harmed 9.2 to 17.5% of the patients", RV, "| 10.52 (", "| 10.67 (", "| 10.72 (", "| 9.2% |"),
    ("the mixed model by 0.84 mmHg", Q1, "| linear mixed model with the signal | 11.04 (+0.84 (+0.77 to +0.92))", "| 17.5% |"),
    ("Built without the pulse, the model lost 0.52 mmHg on the worn sensor (0.43 to 0.62)", CO, "| the method without any signal | 10.83 (+0.52 (+0.43 to +0.62))"),
    ("(+0.09 mmHg, -0.00 to 0.18), less so with one own reading (+0.20, 0.08 to 0.33)", CO, "| the method with a step counter instead of the pulse | 10.39 (+0.09 (-0.00 to +0.18)) | 11.78 (+0.20 (+0.08 to +0.33))"),
    ("with fixed weights the error was 0.09 mmHg lower on the worn sensor and 0.03 mmHg higher in intensive care", CO, "| without personal weights | 10.22 (-0.09 (-0.17 to -0.02))"),
    ("0.03 mmHg higher in intensive care", Q1, "| without personal weights | 10.23 (+0.03 (+0.02 to +0.05))"),
    ("harmed more people (5.8% on the worn sensor, 3.2% in intensive care)", CO, "| one expert, one trust for everybody | 10.23 (-0.08 (-0.19 to +0.02))", "| 5.8% | +1.46 points (+0.29 to +2.92) |"),
    ("3.2% in intensive care)", Q1, "| one expert, one trust for everybody | 10.19 (-0.00 (-0.02 to +0.01)) | 7.80 (-0.04 (-0.05 to -0.02)) | 3.2% |"),
    ("Without them the error in intensive care was 10.86 mmHg and 15.7% of the patients were harmed; 10 volunteers gave 10.51, 25 gave 10.25", Q1, "(numbers of the surgery patients) | 10.86", "| 15.7% |", "| 10 volunteers instead of 50 | 10.51", "| 25 volunteers instead of 50 | 10.25"),
    ("An update without true readings did not help (+0.06, 0.02 to 0.10)", CO, "| the method with a network updated without true readings | 10.37 (+0.06 (+0.02 to +0.10))"),
    ("In none of 16 situations was the model more than 0.3 mmHg worse than the best simple rule", CH, "highest row +0.26 mmHg"),
    ("Right after exercise it held only 72 and 42%", CH, "| +0.12 (-0.10 to +0.34) | 72% |", "| +1.06 (+0.79 to +1.33) | 42% |"),
    ("at 67% of the moments on the worn sensor", Q2, "| schedule | and at most 25 to each side | 67% | 0.5% of 7365 | 15% of 264 | 19% of 209 |"),
    ("at 35% in intensive care", Q1, "| schedule | and at most 25 to each side | 35% | 1.3% of 23484 | 5% of 5809 | 20% of 1545 |"),
    ("62% of the SBP estimates in intensive care", Q1, "| schedule | the method | SBP | +0.9, 14.0 | 36% / 62% / 78% | 5.4 |", "| schedule | last reading kept | SBP | +0.6, 16.2 | 36% / 60% / 75% | 4.9 |"),
    ("60% on the worn sensor were within 10 mmHg of the cuff (mean difference 0.9 and -0.4 mmHg, SD 14.0 and 13.3 mmHg)", Q2, "| schedule | the method | SBP | -0.4, 13.3 | 33% / 60% / 77% | 5.7 |"),
    ("(10.52 to 11.04 against 11.19 mmHg)", Q1, "| linear mixed model with the signal | 11.04", "10.20 against 11.19 mmHg"),
    # question 3, with one own reading at rest
    ("the error of the later resting readings fell from 12.65 mmHg (simple guess) to 6.92 mmHg", Q3, "| SBP | 617 | 6.92 | 6.90 (-0.02 (-0.12 to +0.09))", "| 12.65 (+5.73 (+5.13 to +6.34)) |"),
    ("(6.90, and 8.18 against 8.22 mmHg a day later)", Q3, "| SBP | 614 | 8.22 | 8.18 (-0.04 (-0.24 to +0.16))"),
    # development
    ("the model had a mean SBP error of 9.96 mmHg. The best simple rule had 11.03 and the last reading kept 13.51", DE, "| the method | 9.96 |", "| last reading kept | 13.51", "| own average and time of day | 11.03"),
    ("Learning methods with the same network were 0.15 to 0.39 mmHg worse and harmed more people, 8.1 to 8.6% against 5.0%", DE, "| 10.11 (+0.15 (+0.01 to +0.29))", "| 10.36 (+0.39 (+0.23 to +0.56))", "| 8.1% |", "| 8.6% |", "| 8.2% |", "| 8.5% |", "| 5.0% |"),
    ("In 349 intensive care patients the error was 10.73 mmHg against 12.09 for the best simple rule", BR, "10.73 against 12.09 mmHg"),
    ("no better than the simple guess (-0.06 mmHg, 95% interval -0.18 to 0.05, at rest)", WT, "| A: the 50 teach everything | -0.06 (-0.18 to +0.05)"),
    # surgery (supporting)
    ("In 2,287 patients with 8.3 own readings on average the model had an SBP error of 12.24 mmHg, the last reading kept 16.69 and the mean of the last three 18.12", SE, "SUPPORTING GROUP, 2287 people, 114170 judged readings, 8.3 own readings per person",
     "12.24 against 18.12 mmHg", "12.24 against 16.69 mmHg"),
    ("It harmed 2.4% of them (12.2% by chance), the linear mixed model 12.7%", SE, "(SBP): 2.4%, by chance alone 12.2%", "| linear mixed model with the signal | 12.90 (+0.66 (+0.55 to +0.78)) | 7.57 (+0.26 (+0.20 to +0.31)) | 12.7% |"),
    ("Here the pulse was worth 2.49 mmHg (2.39 to 2.59)", SE, "| without the pulse signal | 14.73 (+2.49 (+2.39 to +2.59))"),
    ("(15.42 against 17.68 mmHg with the average of the place)", SE, "| no own reading | 2278 | 15.42 | - | - | - | 17.68"),
    ("These readings lay 25 mmHg above the later ones on average", SE, "| 1 at the start | last reading kept | SBP | +25.2, 30.2 |"),
    ("(17.41 against 15.42 mmHg)", SE, "| 1 at the start | 2278 | 17.41 | 32.10"),
    ("they helped by 0.40 mmHg in surgery, by 0.03 in intensive care and not on the worn sensor", SE, "| without personal weights | 12.63 (+0.40 (+0.35 to +0.44))"),
    ("by 0.03 in intensive care and not on the worn sensor", Q1, "| without personal weights | 10.23 (+0.03 (+0.02 to +0.05))"),
    ("by 0.03 in intensive care and not on the worn sensor", CO, "| without personal weights | 10.22 (-0.09 (-0.17 to -0.02))"),
    ("and 0.24 mmHg in intensive care (0.21 to 0.27)", Q1, "| without the pulse signal | 10.44 (+0.24 (+0.21 to +0.27))"),
    ("Learning methods with our network were 0.33 to 0.84 mmHg worse in intensive care and within 0.2 in wearers", RV, "(+0.33 (+0.26 to +0.40))"),
    ("The pulse was worth 0.24 and 0.52 mmHg", CO, "| the method without any signal | 10.83 (+0.52 (+0.43 to +0.62))"),
    ("The pulse adds 0.24 and 0.52 mmHg", CO, "| the method without any signal | 10.83 (+0.52 (+0.43 to +0.62))"),
    # people
    ("People & 2,632 & 342 & 617 & 2,287", WH, "  people: 2632\n", "  people: 342\n", "  people: 617\n", "  people: 2287\n"),
    ("Age (years) & -- & 46 (9) & 45 (13) & 56 (14)", WH, "  age, mean (SD): 46 (9)\n  women: 49%\n  body mass index, mean (SD): 30.5 (7.2)\n  known high blood pressure: 46%\n  medicine for the heart or blood pressure: 39%"),
    ("56 (14) \\\\ Women & -- & 49% & 49% & 58% \\\\ Body mass index & -- & 30.5 (7.2) & 28.6 (6.7) & 23.6 (3.6) \\\\ Known high BP & -- & 46% & 35% & 27% \\\\", SP, "Judged: 2287 people\n  age, mean (SD): 56 (14), known for 2287\n  women: 58%\n  body mass index, mean (SD): 23.6 (3.6), known for 2287\n  known high blood pressure: 27%"),
    ("Women & -- & 49% & 49% & 58% \\\\ Body mass index & -- & 30.5 (7.2) & 28.6 (6.7) & 23.6 (3.6) \\\\ Known high BP & -- & 46% & 35% & 27% \\\\ Medicine (heart, BP) & -- & 39% & 24% & --", WH,
     "  age, mean (SD): 45 (13)\n  women: 49%\n  body mass index, mean (SD): 28.6 (6.7)\n  known high blood pressure: 35%\n  medicine for the heart or blood pressure: 24%"),
    ("Usual SBP (mmHg) & 119 (19) & 127 (15) & 127 (18) & 116 (15) \\\\ Usual DBP (mmHg) & 63 (12) & 78 (10) & 77 (12) & 66 (9) \\\\ SD of SBP in a person & 12.2 & 13.4 & 6.0 & 17.0", WH,
     "  usual SBP, mean (SD): 119 (19)\n  usual DBP, mean (SD): 63 (12)\n  SD of SBP inside a person, mean: 12.2\n  own readings, mean: 9.7", "  usual SBP, mean (SD): 127 (15)\n  usual DBP, mean (SD): 78 (10)\n  SD of SBP inside a person, mean: 13.4\n  own readings, mean: 4.4",
     "  usual SBP, mean (SD): 127 (18)\n  usual DBP, mean (SD): 77 (12)\n  SD of SBP inside a person, mean: 6.0\n  own readings, mean: 0", "  usual SBP, mean (SD): 116 (15)\n  usual DBP, mean (SD): 66 (9)\n  SD of SBP inside a person, mean: 17.0\n  own readings, mean: 8.3"),
    ("Judged readings, median & 26 & 35 & 18 & 41 \\\\ Own readings, mean & 9.7 & 4.4 & 0 & 8.3", WH, "  judged readings: 66861\n  per person, median: 26", "  judged readings: 11158\n  per person, median: 35", "  judged readings: 9422\n  per person, median: 18", "  judged readings: 114170\n  per person, median: 41"),
    ("(49 of 617 in question 3)", Q3, "| skin tone 4 to 7 (dark) | 49 |"),
    # the abstract
    ("the mean error was 10.20 mmHg, 0.99 below the best simple rule (98.33% interval 0.90 to 1.08)", Q1, "98.333% interval -0.99 (-1.08 to -0.90)"),
    ("it was 10.31, 0.82 lower (0.56 to 1.08)", Q2, "98.333% interval -0.82 (-1.08 to -0.56)"),
    ("Only 1.7 and 4.4% fared clearly worse than with their last reading", Q1, "(SBP): 1.7%, by chance alone 5.6%"),
    ("the pulse gained only 0.17 mmHg (0.04 to 0.31)", Q3, "98.333% interval -0.17 (-0.31 to -0.04)"),
    # training runs, parts, postures, falls
    ("one of the three alone was not better than the guess (11.57, 11.09 and 11.46 mmHg)", Q3, "run 1 11.57; run 2 11.09; run 3 11.46 mmHg"),
    ("So did the model without the keep experts (5.6 and 2.3%)", CO, "| without the 12 keep experts | 10.25 (-0.06 (-0.16 to +0.03))", "| 5.6% | +1.17 points (+0.29 to +2.34) |"),
    ("(5.6 and 2.3%)", Q1, "| without the 12 keep experts | 10.16 (-0.03 (-0.04 to -0.02)) | 7.79 (-0.04 (-0.05 to -0.03)) | 2.3% |"),
    ("the pulse even made the estimate slightly worse (by 0.24 mmHg, 0.05 to 0.44)", CH, "| standing, arm down | 337, 337 | +2.8 | 8.2 | 8.0 (own average and time of day) | +0.26 (-0.11 to +0.63) | 8.0 | -0.00 (-0.04 to +0.03) | -0.24 (-0.44 to -0.05) |"),
    ("in surgery even a little better (by 0.23 mmHg)", SE, "| one expert, one trust for everybody | 12.01 (-0.23 (-0.27 to -0.19))", "| 4.1% |"),
    ("the value of the network moves by only 0.18 (daily life), 0.21 (intensive care) and 0.36 mmHg (surgery", FN, "| g_D | 0.38 | 0.21 | 0.18 | 0.01 | 0.36 |"),
    ("between two people by 0.07 or in the wrong direction", FN, "| g_A | 0.14 | -0.25 | 0.07 | 0.07 | -0.31 |"),
    # the second calculation and the three ways to count chance
    ("It gave every stored estimate again (largest difference 3\\cdot10^{-6} mmHg)", CK, "2632 of 2632 people, 69493 moments calculated again", "342 of 342 people, 11500 moments calculated again from the formulas of the paper; largest difference from the stored estimate 2.9e-06 mmHg"),
    ("Whole blocks swapped give 10.4% by chance in intensive care and 27.1% on the worn sensor, whole people 15.8 and 31.9%", CK, "if single readings change places 5.6%, blocks between two own readings 10.4%, whole people 15.8%", "if single readings change places 10.8%, blocks between two own readings 27.1%, whole people 31.9%"),
    ("2.6 and 5.6% of the people were more than 2 mmHg worse and 21.7 and 23.1% more than 2 mmHg better", CK, "worse than with the mean of the last three: 2.6% (2.1 to 3.3)", "more than 2 mmHg better 21.7%; any gain 71.2%", "worse than with the own average and time of day: 5.6% (3.6 to 8.5)", "more than 2 mmHg better 23.1%; any gain 69.3%"),
    ("Chance alone would give 2.7 to 10.1% in place of the 5.6%", CK, "if single readings change places 2.7%, blocks between two own readings 10.1%"),
    ("The model had the lower error in 71 and 69%", CK, "lower error in 71% of the people", "lower error in 69% of the people"),
    # other groups of volunteers
    ("with twenty other groups of volunteers the rule held in 9 (exploratory). The rules of questions 1 and 2 held in all twenty", OV, "the rule holds in 9 of 20 other draws", "+1.47, middle +1.38 mmHg\n    people more than 2 mmHg worse: registered 1.7; other draws 1.6 to 4.8, middle 2.7%\n    all three rules hold in 20 of 20 other draws",
     "people more than 2 mmHg worse: registered 4.4; other draws 2.6 to 5.0, middle 4.4%\n    all three rules hold in 20 of 20 other draws"),
    ("With twenty other groups of 50 the rule held in only 9, and the gain lay between -0.42 and 0.36 mmHg", OV, "gain over the simple guess: registered +0.17; other draws -0.42 to +0.36, middle +0.15 mmHg"),
    ("With 100, 200 and 300 of them the gain was above zero in every group, but never more than 0.29 mmHg, and the rule held in 14, 8 and 6 of twenty groups", MV, "100 volunteers: gain over the simple guess +0.04 to +0.29, middle +0.18 mmHg; above 0 in 20 of 20 groups, interval below 0 in 14,",
     "200 volunteers: gain over the simple guess +0.08 to +0.27, middle +0.20 mmHg; above 0 in 20 of 20 groups, interval below 0 in 8,", "300 volunteers: gain over the simple guess +0.01 to +0.29, middle +0.19 mmHg; above 0 in 20 of 20 groups, interval below 0 in 6,"),
    ("This gain was stable: 0.11 to 0.74 mmHg with the other groups, and above zero at 98.33% in 19 of twenty", MV, "50 volunteers: gain over the simple guess +0.11 to +0.74, middle +0.49 mmHg; above 0 in 20 of 20 groups, interval below 0 in 19,"),
    ("also with 300 volunteers (0.2 mmHg)", MV, "300 volunteers: gain over the simple guess +0.01 to +0.29, middle +0.19 mmHg"),
    ("The gain over the best simple rule was 0.85 to 1.04 mmHg in intensive care and 0.75 to 0.89 mmHg on the worn sensor", OV, "gain over the best simple rule: registered +0.99; other draws +0.85 to +1.04", "gain over the best simple rule: registered +0.82; other draws +0.75 to +0.89"),
    ("Between 1.6 and 4.8% of the patients were harmed (middle 2.7%) and 2.6 to 5.0% of the wearers", OV, "other draws 1.6 to 4.8, middle 2.7%", "other draws 2.6 to 5.0, middle 4.4%"),
]


def plain(t):
    """LaTeX -> plain words: no commands, no dollar signs, single blanks."""
    for a, b in ((r"\mmHg{}", " mmHg"), (r"\%", "%"), ("$", ""), ("~", " "), (r"\,", ""), (r"\quad", ""), ("{+}", "+")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t)


if __name__ == "__main__":
    paper, wrong = plain(PAPER.read_text(encoding="utf-8")), 0
    for words, log, *sources in CLAIMS:
        text = (HERE / "results" / log).read_text(encoding="utf-8")
        if words not in paper:
            wrong += 1; print("NOT IN THE PAPER:", words)
        for s in sources:
            if s not in text:
                wrong += 1; print(f"NOT IN {log}: {s}   <- {words}")
    print(f"{len(CLAIMS)} sentences and table rows checked against their logs: {'all agree' if not wrong else f'{wrong} do not agree'}")
    sys.exit(bool(wrong))
