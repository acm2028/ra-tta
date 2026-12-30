# Changes of the plan since its approval on 30 December 2026

**During development the plan may change whenever a problem shows up. For the one final test on locked people it is fixed.** Why, and how others do it: [PLAN.md](PLAN.md), end of section 12.

| When | What may change | What is written down |
|---|---|---|
| **Development,** until the freeze: only the 200 people of Aurora-BP and patients who are already used | everything that a problem calls for | one row below: date, change, reason, and what we had already seen |
| **After the freeze,** before a locked group is opened | only what cannot wait: an error, missing data, a new dataset | a dated amendment in the public registration, before anybody looks |
| **After a locked group is opened** | nothing in the main result. A real error in the code is repaired, and both results are shown. New ideas are marked "exploratory" | all of it, in the paper |

**Fixed from the start:** who is locked, and that every version we try stays in [log.md](log.md), also the bad ones. The rule of a test is written down before the test.

## List of changes

| No. | Date | Change | Reason | What we had already seen |
|---|---|---|---|---|
| 1 | 30 Dec 2026 | **First own reading in Aurora-BP.** If "sitting, arm in the lap" is missing, "sitting, arm up" is taken, then "sitting, arm down", then the first valid reading of daily life | The plan had no rule for a missing first reading. With "arm up" only the arm with the sensor is held up; the cuff arm still lies in the lap | Nothing of the 200. Only totals of experiment 1 |
| 2 | 30 Dec 2026 | **The start level also knows whether a reading was taken at the study visit.** The rule "own average and time of day" gets the same term | The first own reading comes from the visit, all others from daily life. A constant difference between the two would be taken for the person's own level | Nothing of the 200 |
| 3 | 30 Dec 2026 | **The same formula (answers and time of day) is also taken away from the signal** before the experts see it | Otherwise the signal gets credit for what the questions and the clock already say, or is disturbed by it | Nothing of the 200 |
| 4 | 30 Dec 2026 | **A fourth version of the signal:** new last layer with the pulse rate as one more feature | It costs nothing and uses the same closed formula. The plan had three: network as it is, new last layer, pulse rate alone | Nothing of the 200 |
| 5 | 30 Dec 2026 | **The motion sensor is tried as an extra signal:** how the forearm lies and how much it moves, in the 15 seconds of each reading. As carried out: arm angle, movement and steps from the table of the authors, because the daily-life files hold the motion sensor only with its average taken out | The pulse alone is worth only 0.34 mmHg. Posture and movement change blood pressure, and every watch has a motion sensor. The plan named only PPG, pulse rate and time of day | The results of 30 December on the 200 (first test, parts, rivals) |
| 6 | 30 Dec 2026 | **Without an own reading, the usual level of a person may also come from the pulse:** the average of the network's value and of the pulse rate so far becomes one more answer of the start level | Without an own reading the method was no better than the simple guess. The new last layer knows the changes inside a person, the network as it is a little about the level (-0.20 mmHg, -0.45 to +0.05) | The same results |
| 7 | 30 Dec 2026 | **One more comparison method: a step counter.** The same method with arm position, movement and steps instead of the pulse | On the development people it is as good as the pulse (10.11 against 10.09 mmHg). The paper must say so, and a reader will ask whether the pulse sensor is needed at all | The result of change 5 |
| 8 | 30 Dec 2026 | **The whole network learns from the worn training people,** not only a new last layer. It starts at the closed formula and has the same aim. For the worn sensor only; in hospital the network stays as it is | It was trained as the start of a comparison method and gave the better signal: 9.96 against 10.12 mmHg (-0.16, -0.24 to -0.08), and without an own reading -0.31 (-0.43 to -0.19). The rule for this was written down before the run | The results of changes 5 and 6 and all earlier ones |
| 9 | 30 Dec 2026 | **The six people of the public sample are not judged in the two-visit group.** If they are in the full table, they are taken out before the 50 volunteers are drawn; about 616 instead of 622 people are left to judge | Their files on GitHub were used to try the reading code, and two of their cuff readings were printed while the format was looked at. Everybody who is judged there must be a person whom nobody has opened | Counts of the sample, and two readings of one person |

## Decisions that the plan had left open, made by their rules

| Date | Decision | Result | Rule and numbers |
|---|---|---|---|
| 30 Dec 2026 | Version of the signal on the forearm | **new last layer with the pulse rate** | lowest error on the schedule (10.10 mmHg; without the pulse rate the same, pulse rate alone 10.25, network as it is 10.40, no signal 10.44); [results/first_worn_test.txt](results/first_worn_test.txt) |
| 30 Dec 2026 | Limit on the width of the range | **25 mmHg to each side** | the smallest of 25, 30 and 35 that leaves a number in at least half of the moments (80%); [results/worn_range.txt](results/worn_range.txt) |
| 30 Dec 2026 | Are the 120 experts needed? | **yes, they stay** | on the worn sensor one expert is as accurate (10.08 against 10.09 mmHg). In intensive care too, but there 14.6 and 14.8% instead of 8.2 and 9.2% of the people get worse than with the last reading kept; allowed were 2 points more; [results/experts_in_icu.txt](results/experts_in_icu.txt) |
| 30 Dec 2026 | Without an own reading: does the pulse say something about the usual level? (change 6) | **no, the start level stays without the pulse** | the best way lowers the error of the person's average at rest by 0.17 mmHg, but the interval reaches from -0.49 to +0.15; [results/worn_no_own_reading.txt](results/worn_no_own_reading.txt) |
| 30 Dec 2026 | Arm position, movement and steps as an extra signal? (change 5) | **no, just missed** | 9.99 against 10.09 mmHg (-0.10, -0.18 to -0.02); the limit was a gain of 0.1, and the gain is a hair smaller; [results/worn_arm_and_steps.txt](results/worn_arm_and_steps.txt) |
| 30 Dec 2026 | The whole network as signal in place of the closed last layer? (change 8) | **yes** | 9.96 against 10.12 mmHg (-0.16, -0.24 to -0.08); the limit was a gain of 0.1; [results/worn_last_rivals.txt](results/worn_last_rivals.txt) |
| 30 Dec 2026 | Does the method stay, now that every comparison method has the new signal? | **yes** | 9.96 mmHg; the nearest is the whole network taught by the own readings with 10.11 (+0.15, 0.01 to 0.29). More than 2 mmHg worse than with the last reading kept: 5.0% of the people against 8.1 to 8.6% with the learning rivals; [results/worn_comparison_again.txt](results/worn_comparison_again.txt) |
| 30 Dec 2026 | Does the network follow the pulse between cuff readings (update without true readings)? | **no, it stays fixed** | +0.03 mmHg (0.00 to 0.06); the limit was a gain of 0.1; same file |
| 30 Dec 2026 | Without an own reading, with the new signal: better than the simple guess? | **no** | the person's average in daily life -0.17 mmHg (-0.37 to +0.03), at rest -0.09 (-0.20 to +0.02); the device still shows a range and asks for one reading; same file |
| 30 Dec 2026 | Range and display with the new signal | **they hold; the limit stays at 25 mmHg** | 91.1 to 92.5% inside in every group, a number in 72% of the moments, 0.4% of the shown numbers followed by a reading below 90; [results/worn_range_again.txt](results/worn_range_again.txt) |
